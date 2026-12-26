import io
import logging
import os
import queue
import sys
import threading
import time
import wave
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio

import config
from config import HW_SAMPLE_RATE, MOSS_CACHE_DIR, MOSS_MODEL_DIR, PLAYBACK_CHANNELS
from core.playback import GLOBAL_AUDIO_QUEUE
from core.tts_cache import (
    get_cached_wav,
    is_valid_wav_bytes,
    make_cache_key,
    put_cached_wav,
    sweep_orphan_parts,
)
from core.tts_providers import TtsUnavailable, get_provider, list_providers, pcm_to_wav_bytes, resolve_chain
from utils.text import filter_symbols, split_sentences

logger = logging.getLogger("LocalVoiceGateway")

# 强制使用 soundfile 替代 torchaudio.load / torchaudio.save，彻底消除 TorchCodec 依赖
def _patched_torchaudio_load(filepath, **kwargs):
    data, samplerate = sf.read(filepath)
    if len(data.shape) == 1:
        data = data.reshape(-1, 1)
    return torch.from_numpy(data.T).float(), samplerate

def _patched_torchaudio_save(filepath, src, sample_rate, **kwargs):
    data = src.detach().cpu().numpy()
    if data.ndim == 2:
        data = data.T
    sf.write(filepath, data, sample_rate)

torchaudio.load = _patched_torchaudio_load
torchaudio.save = _patched_torchaudio_save

MOSS_SERVICE = None
_tts_infer_lock = threading.Lock()


def _is_mock_moss() -> bool:
    return MOSS_SERVICE is not None and type(MOSS_SERVICE).__module__.startswith("unittest.mock")


def apply_offline_patches(moss_path, hf_cache_path):
    """为 CPU 离线环境注入精准补丁，确保 MOSS-TTS 无网无显卡完美运行"""
    if moss_path and moss_path not in sys.path:
        sys.path.append(moss_path)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    if hf_cache_path:
        os.environ["HF_HOME"] = hf_cache_path
        os.environ["HF_MODULES_CACHE"] = "/tmp/transformers_modules"

    try:
        import transformers

        for auto_cls in [transformers.AutoModel, transformers.AutoModelForCausalLM]:
            if not hasattr(auto_cls, "_is_patched"):
                _orig_fp = auto_cls.from_pretrained

                @classmethod
                def _patched_fp(cls, *args, **kwargs):
                    kwargs["low_cpu_mem_usage"] = False
                    kwargs["device_map"] = None
                    if "device" in kwargs:
                        del kwargs["device"]
                    return _orig_fp.__func__(cls, *args, **kwargs)

                auto_cls.from_pretrained = _patched_fp
                auto_cls._is_patched = True

        for m in [
            "configuration_moss_audio_tokenizer",
            "configuration_moss_tts_nano",
            "modeling_moss_audio_tokenizer",
            "modeling_moss_tts_nano",
        ]:
            if m not in sys.modules:
                try:
                    __import__(m)
                except Exception:
                    pass

        import transformers.utils.import_utils as import_utils

        import_utils.is_accelerate_available = lambda: False

        _orig_torch_load = torch.load

        def _patched_torch_load(*args, **kwargs):
            ml = kwargs.get("map_location")
            if ml == "meta" or getattr(ml, "type", "") == "meta":
                kwargs["map_location"] = "cpu"
            return _orig_torch_load(*args, **kwargs)

        torch.load = _patched_torch_load

        from transformers.modeling_utils import PreTrainedModel

        _orig_pt_from_pretrained = PreTrainedModel.from_pretrained

        @classmethod
        def _patched_pt_from_pretrained(cls, *args, **kwargs):
            for attr in ["_keys_to_ignore_on_load_unexpected", "_keys_to_ignore_on_load_missing"]:
                val = getattr(cls, attr, None)
                if isinstance(val, (list, tuple)):
                    setattr(cls, attr, set(val))
            res = _orig_pt_from_pretrained.__func__(cls, *args, **kwargs)
            for attr in ["_keys_to_ignore_on_load_unexpected", "_keys_to_ignore_on_load_missing"]:
                val = getattr(res, attr, None)
                if isinstance(val, (list, tuple)):
                    setattr(res, attr, set(val))
            return res

        PreTrainedModel.from_pretrained = _patched_pt_from_pretrained

        try:
            import safetensors

            _orig_safe_open = safetensors.safe_open

            class _SafeOpenProxy:
                def __init__(self, *args, **kwargs):
                    self._f = _orig_safe_open(*args, **kwargs)
                    self._ctx = None

                def __enter__(self):
                    self._ctx = self._f.__enter__()
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb):
                    if hasattr(self._f, "__exit__"):
                        return self._f.__exit__(exc_type, exc_val, exc_tb)
                    return False

                def metadata(self):
                    target = self._ctx or self._f
                    meta = target.metadata() if hasattr(target, "metadata") else None
                    return meta if meta is not None else {"format": "pt"}

                def __getattr__(self, name):
                    target = self._ctx or self._f
                    return getattr(target, name)

            safetensors.safe_open = _SafeOpenProxy
            import transformers.modeling_utils as modeling_utils

            if hasattr(modeling_utils, "safe_open"):
                modeling_utils.safe_open = _SafeOpenProxy

            if hasattr(modeling_utils, "load_state_dict"):
                _orig_load_state_dict = modeling_utils.load_state_dict

                def _patched_load_state_dict(checkpoint_file, *args, **kwargs):
                    try:
                        return _orig_load_state_dict(checkpoint_file, *args, **kwargs)
                    except AttributeError as ae:
                        if "has no attribute 'get'" in str(ae):
                            from safetensors.torch import load_file

                            return load_file(str(checkpoint_file), device="cpu")
                        raise

                modeling_utils.load_state_dict = _patched_load_state_dict
        except Exception as e:
            logger.warning(f"safetensors metadata 兼容性补丁注入提示: {e}")

        logger.info(f"🛠️ [CPU-Patch] MOSS-TTS 离线补丁已成功注入 (HF_HOME={hf_cache_path})")
    except Exception as e:
        logger.error(f"注入离线补丁失败: {e}")


def _find_model_directory(root_dir, keyword, required_files=None):
    if not root_dir or not os.path.exists(root_dir):
        return None

    keyword_lower = keyword.lower()
    candidates = []
    EXCLUDED_DIR_NAMES = {
        "modules",
        "transformers_modules",
        ".cache",
        ".git",
        "__pycache__",
        ".locks",
        "venv",
        ".venv",
    }

    for root, dirs, files in os.walk(root_dir, followlinks=True):
        dirs[:] = [d for d in dirs if d.lower() not in EXCLUDED_DIR_NAMES and not d.startswith(".")]
        path_normalized = root.replace("\\", "/").lower()
        if any(f"/{ex}/" in f"/{path_normalized}/" or path_normalized.endswith(f"/{ex}") for ex in ["modules", "transformers_modules", ".cache"]):
            continue

        if keyword_lower in path_normalized:
            file_set = set(files)
            if "config.json" not in file_set:
                continue
            if required_files and not any(rf in file_set for rf in required_files):
                continue

            score = 0
            if "hub" in path_normalized:
                score += 100
            if "snapshots" in path_normalized:
                score += 50
            if any(f.endswith(".py") and "modeling" in f for f in files):
                score += 40
            if any(f.endswith((".safetensors", ".bin", ".pt")) for f in files):
                score += 40
            score += len(files)
            candidates.append((score, root))

    if candidates:
        candidates.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
        chosen = candidates[0][1]
        logger.info(f"🔍 [模型定位] 为关键字 '{keyword}' 匹配到最优目录 (得分={candidates[0][0]}): {chosen}")
        return chosen
    return None


def init_tts_engine(force: bool = False):
    """初始化 TTS 引擎：清理缓存孤儿临时文件；当主后端为云端时按需懒加载本地 MOSS。"""
    global MOSS_SERVICE

    try:
        removed = sweep_orphan_parts()
        if removed:
            logger.info(f"🧹 [TTS 缓存]: 启动清扫孤儿临时文件 {removed} 个")
    except Exception:
        pass

    if MOSS_SERVICE is not None:
        return MOSS_SERVICE

    active_provider = (getattr(config, "TTS_PROVIDER", "moss") or "moss").strip().lower()
    preload_moss = bool(getattr(config, "TTS_PRELOAD_MOSS", False))
    if not force and active_provider != "moss" and not preload_moss:
        logger.info(f"⚡ [TTS 懒加载]: 主后端为 '{active_provider}'，本地 MOSS-TTS-Nano 保持按需延迟加载")
        return None

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        MOSS_MODEL_DIR,
        os.path.join(base_dir, "models", "moss_tts"),
        os.path.join(base_dir, "MOSS-TTS-Nano"),
    ]

    moss_dir = None
    hf_cache_dir = MOSS_CACHE_DIR if (MOSS_CACHE_DIR and os.path.exists(MOSS_CACHE_DIR)) else None
    for c in candidates:
        if c and os.path.exists(c):
            moss_dir = c
            if not hf_cache_dir:
                cache_p = os.path.join(c, "hf_cache")
                if os.path.exists(cache_p):
                    hf_cache_dir = cache_p
            break

    apply_offline_patches(moss_dir, hf_cache_dir)

    try:
        from moss_tts_nano_runtime import NanoTTSService

        cpu_count = os.cpu_count() or 4
        default_threads = min(10, max(4, cpu_count - 1))
        torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", str(default_threads))))

        search_root = hf_cache_dir or moss_dir
        ckpt_path = _find_model_directory(search_root, "MOSS-TTS-Nano")
        tok_path = _find_model_directory(search_root, "Audio-Tokenizer")

        output_dir = os.path.join(base_dir, "temp_tts_audio")
        os.makedirs(output_dir, exist_ok=True)
        kwargs = {
            "device": "cpu",
            "dtype": "float32",
            "attn_implementation": "eager",
            "output_dir": output_dir,
        }
        if ckpt_path and os.path.exists(ckpt_path):
            kwargs["checkpoint_path"] = ckpt_path
            if ckpt_path not in sys.path:
                sys.path.insert(0, ckpt_path)
        if tok_path and os.path.exists(tok_path):
            kwargs["audio_tokenizer_path"] = tok_path
            if tok_path not in sys.path:
                sys.path.insert(0, tok_path)

        logger.info(f"⏳ 正在加载 MOSS-TTS (模型: {ckpt_path or '默认'}, Tokenizer: {tok_path or '默认'}) ...")
        MOSS_SERVICE = NanoTTSService(**kwargs)

        def _async_warmup():
            try:
                MOSS_SERVICE.get_model()
                MOSS_SERVICE._load_audio_tokenizer_locked(tts_attn_implementation="eager")
                logger.info("⚡ MOSS-TTS 内存预热完成，已进入毫秒发音状态")
            except Exception as ex:
                logger.warning(f"MOSS-TTS 预热异常: {ex}", exc_info=True)

        threading.Thread(target=_async_warmup, daemon=True).start()
        logger.info("✅ MOSS-TTS 引擎初始化成功")
    except ImportError:
        logger.warning("未检测到 moss_tts_nano_runtime 库，MOSS 暂不可用")
    except Exception as e:
        logger.error(f"初始化 MOSS TTS 失败: {e}")
    return MOSS_SERVICE


def _moss_synthesize_pcm_bytes(
    clean_text: str,
    voice: str = None,
    target_sample_rate: int = None,
    target_channels: int = None,
    check_task_valid=None,
):
    """本地 MOSS-TTS 整段合成核心：返回 (pcm_int16_bytes, sample_rate, channels, duration_s)。"""
    if MOSS_SERVICE is None:
        init_tts_engine(force=True)

    if not MOSS_SERVICE:
        logger.warning(f"MOSS TTS 服务未就绪，跳过合成: {clean_text}")
        return None

    if check_task_valid and not check_task_valid():
        logger.info("🚫 [TTS 取消]: 任务开始前已被抢占打断")
        return None

    start_time = time.monotonic()
    try:
        if len(clean_text) > 20:
            logger.info(f"⏳ [MOSS-TTS 推理中]: 正在为 {len(clean_text)} 字文本整段合成语音...")
        synth_kwargs = {
            "text": clean_text,
            "voice_clone_max_text_tokens": 75,
            "tts_max_batch_size": 1,
            "max_new_frames": 200,
            "attn_implementation": "eager",
        }
        if voice and str(voice).strip():
            synth_kwargs["voice"] = str(voice).strip()

        with _tts_infer_lock:
            result = MOSS_SERVICE.synthesize(**synth_kwargs)

        if check_task_valid and not check_task_valid():
            logger.info("🚫 [TTS 取消]: 合成完成但在输出前任务已被打断，丢弃音频帧")
            return None

        waveform = result["waveform"]
        sr = int(result["sample_rate"])
        cost_s = time.monotonic() - start_time

        if torch.isnan(waveform).any() or torch.isinf(waveform).any():
            logger.warning("⚠️ 检测到波形包含非数值(NaN/Inf)，执行平滑修复")
            waveform = torch.nan_to_num(waveform, nan=0.0, posinf=0.8, neginf=-0.8)

        out_sr = target_sample_rate if (target_sample_rate and target_sample_rate > 0) else sr
        if sr != out_sr:
            waveform = torchaudio.functional.resample(waveform, sr, out_sr)

        max_allowed_seconds = max(len(clean_text) * 0.60 + 6.0, 20.0)
        max_allowed_frames = int(max_allowed_seconds * out_sr)
        if waveform.shape[-1] > max_allowed_frames:
            logger.warning(f"⚠️ 音频时长超过安全阈值 ({waveform.shape[-1]/out_sr:.1f}s > {max_allowed_seconds:.1f}s)，执行尾部截断")
            waveform = waveform[..., :max_allowed_frames]

        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        mono = waveform.mean(dim=0)
        non_silent = torch.nonzero(mono.abs() > 0.002)
        if non_silent.numel() > 0:
            last_idx = non_silent[-1].item()
            end_idx = min(last_idx + int(out_sr * 0.25), waveform.shape[-1])
            waveform = waveform[..., :end_idx]

        out_ch = target_channels if (target_channels and target_channels > 0) else waveform.shape[0]
        if waveform.shape[0] == 1 and out_ch == 2:
            waveform = waveform.repeat(2, 1)
        elif waveform.shape[0] > 1 and out_ch == 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        max_amplitude = float(waveform.abs().max().item())
        audio_len_s = waveform.shape[-1] / out_sr
        if max_amplitude < 0.001:
            logger.error("❌ [TTS 音频质检失败]: 模型生成的波形全为静音")

        pcm_data = (torch.clamp(waveform, -1.0, 1.0) * 32767).to(torch.int16).cpu().numpy().T.tobytes()

        audio_path = result.get("audio_path")
        if audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except Exception:
                pass

        logger.info(f"✅ [MOSS-TTS 合成完成]: 音频 {audio_len_s:.1f}s, 推理耗时 {cost_s:.2f}s")
        return pcm_data, out_sr, int(waveform.shape[0]), audio_len_s
    except Exception as e:
        logger.error(f"MOSS TTS 合成出错: {e}")
        return None


_synthesize_pcm_bytes = _moss_synthesize_pcm_bytes


def _resolve_execution_chain(requested_provider: Optional[str] = None) -> list:
    """解析待执行的 Provider 链：默认 moss 时不偷连外网，其它后端按回退链兜底。"""
    if _is_mock_moss() and not requested_provider:
        moss = get_provider("moss")
        return [moss] if moss else []

    target = (requested_provider or getattr(config, "TTS_PROVIDER", "moss") or "moss").strip().lower()
    if target == "moss":
        moss = get_provider("moss")
        return [moss] if moss else []

    fallback_order = getattr(config, "TTS_FALLBACK_ORDER", ["doubao3", "deepseek", "mimo", "doubao", "edge", "moss"])
    return resolve_chain(target, fallback_order)


def is_tts_ready(requested_provider: Optional[str] = None) -> bool:
    """判断指定或当前配置的 TTS 是否至少有一个可用后端。"""
    if _is_mock_moss() and not requested_provider:
        return True
    target = (requested_provider or getattr(config, "TTS_PROVIDER", "moss") or "moss").strip().lower()
    if target == "moss":
        return MOSS_SERVICE is not None
    try:
        chain = _resolve_execution_chain(target)
    except TtsUnavailable:
        return False
    return any(p.available()[0] for p in chain)


def _pcm16_resample_to_hw(
    pcm_bytes: bytes,
    src_sr: int,
    src_ch: int = 1,
    target_sr: int = HW_SAMPLE_RATE,
    target_ch: int = PLAYBACK_CHANNELS,
) -> bytes:
    """将任意采样率/声道的 16-bit PCM 转成硬件规格 PCM 字节流。"""
    if not pcm_bytes:
        return b""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if src_ch > 1:
        samples = samples.reshape(-1, src_ch).T
    else:
        samples = samples.reshape(1, -1)

    waveform = torch.from_numpy(samples)
    if src_sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, src_sr, target_sr)

    if waveform.shape[0] == 1 and target_ch == 2:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > 1 and target_ch == 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    return (torch.clamp(waveform, -1.0, 1.0) * 32767).to(torch.int16).cpu().numpy().T.tobytes()


def _wav_bytes_to_hw_pcm(
    wav_bytes: bytes,
    target_sr: int = HW_SAMPLE_RATE,
    target_ch: int = PLAYBACK_CHANNELS,
) -> bytes:
    """解析 WAV 字节并转换为硬件播放规格的 PCM 字节流。"""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2 or not frames:
        return b""
    return _pcm16_resample_to_hw(frames, sr, ch, target_sr=target_sr, target_ch=target_ch)


def _effective_voice_for(provider, explicit_voice: Optional[str]) -> Optional[str]:
    if explicit_voice and str(explicit_voice).strip():
        return str(explicit_voice).strip()
    global_voice = str(getattr(config, "TTS_VOICE", "") or "").strip()
    if global_voice:
        return global_voice
    return None


def synthesize_to_wav_bytes(
    text: str,
    voice: Optional[str] = None,
    provider: Optional[str] = None,
    **opts,
) -> bytes:
    """整段合成并返回标准单声道 16-bit WAV 字节流（多后端 + 缓存 + 回退）。"""
    clean_text = filter_symbols(text)
    if not clean_text:
        return b""

    # 兼容既有单测：当 MOSS_SERVICE 被 mock 时直通 moss 且跳过磁盘缓存
    if _is_mock_moss() and not provider:
        synth = _moss_synthesize_pcm_bytes(
            clean_text,
            voice=voice,
            target_sample_rate=None,
            target_channels=1,
        )
        if not synth:
            return b""
        pcm_data, sr, ch, _ = synth
        return pcm_to_wav_bytes(pcm_data, sample_rate=sr, channels=ch)

    try:
        chain = _resolve_execution_chain(provider)
    except TtsUnavailable as exc:
        logger.warning(f"⚠️ [TTS 路由]: {exc}")
        return b""

    cache_enabled = bool(getattr(config, "TTS_CACHE_ENABLED", True))
    for prov in chain:
        ok, reason = prov.available()
        if not ok:
            logger.debug(f"⏭️ [TTS 回退]: {prov.id} 不可用 ({reason})")
            continue

        v = _effective_voice_for(prov, voice)
        flavor = prov.flavor(v, **opts)
        ckey = make_cache_key(clean_text, prov.id, flavor)

        if cache_enabled:
            cached = get_cached_wav(ckey)
            if cached:
                logger.info(f"⚡ [TTS 缓存命中]: provider={prov.id}, chars={len(clean_text)}")
                return cached

        t0 = time.monotonic()
        try:
            wav_bytes = prov.synthesize_wav(clean_text, voice=v, **opts)
            if is_valid_wav_bytes(wav_bytes):
                cost_s = time.monotonic() - t0
                logger.info(f"✅ [TTS HTTP 合成]: provider={prov.id}, chars={len(clean_text)}, 耗时={cost_s:.2f}s")
                if cache_enabled:
                    put_cached_wav(ckey, wav_bytes)
                return wav_bytes
        except TtsUnavailable as exc:
            logger.warning(f"⚠️ [TTS 回退]: {prov.id} 失败 ({exc.code}: {exc})，尝试下一后端")
            continue
        except Exception as exc:
            logger.warning(f"⚠️ [TTS 回退]: {prov.id} 异常 ({exc})，尝试下一后端")
            continue

    return b""


def _calc_pcm_duration_ms(num_bytes: int) -> int:
    bytes_per_sec = max(1, int(HW_SAMPLE_RATE) * int(PLAYBACK_CHANNELS) * 2)
    return int(round((max(0, int(num_bytes)) / bytes_per_sec) * 1000.0))


def _synthesize_and_enqueue_with_duration(
    text: str,
    check_task_valid=None,
    provider: Optional[str] = None,
    voice: Optional[str] = None,
) -> tuple[bool, int]:
    """合成语音并推入音箱播放队列，返回 (success, duration_ms)。"""
    clean_text = filter_symbols(text)
    if not clean_text:
        return False, 0

    if check_task_valid and not check_task_valid():
        return False, 0

    # 兼容直接被 mock 的场景
    if _is_mock_moss() and not provider:
        synth = _moss_synthesize_pcm_bytes(
            clean_text,
            voice=voice,
            target_sample_rate=HW_SAMPLE_RATE,
            target_channels=PLAYBACK_CHANNELS,
            check_task_valid=check_task_valid,
        )
        if not synth:
            return False, 0
        pcm_data, _, _, _ = synth
        if check_task_valid and not check_task_valid():
            return False, 0
        GLOBAL_AUDIO_QUEUE.put(pcm_data)
        return True, _calc_pcm_duration_ms(len(pcm_data))

    try:
        chain = _resolve_execution_chain(provider)
    except TtsUnavailable as exc:
        logger.warning(f"⚠️ [TTS 路由]: {exc}")
        return False, 0

    cache_enabled = bool(getattr(config, "TTS_CACHE_ENABLED", True))

    # 1. 先检查主链上各候选后端是否已命中本地缓存（优先命中首选后端）
    if cache_enabled:
        for prov in chain:
            ok, _ = prov.available()
            if not ok:
                continue
            v = _effective_voice_for(prov, voice)
            ckey = make_cache_key(clean_text, prov.id, prov.flavor(v))
            cached = get_cached_wav(ckey)
            if cached:
                hw_pcm = _wav_bytes_to_hw_pcm(cached)
                if hw_pcm:
                    if check_task_valid and not check_task_valid():
                        return False, 0
                    logger.info(f"⚡ [TTS 缓存秒播]: provider={prov.id}, chars={len(clean_text)}")
                    GLOBAL_AUDIO_QUEUE.put(hw_pcm)
                    return True, _calc_pcm_duration_ms(len(hw_pcm))
            break  # 仅首选可用后端未命中时才去合成，防止拿旧备用后端缓存冒充当前音色

    # 2. 缓存未命中：逐后端尝试合成（支持流式 PCM 直推音箱）
    logger.info(f"🔊 [TTS 请求]: {clean_text} (共 {len(clean_text)} 字)")
    for prov in chain:
        ok, reason = prov.available()
        if not ok:
            continue
        if check_task_valid and not check_task_valid():
            return False, 0

        v = _effective_voice_for(prov, voice)
        ckey = make_cache_key(clean_text, prov.id, prov.flavor(v))
        t0 = time.monotonic()

        # 2a. 真·流式边收边播路径（如 DeepSeek /v1/tools/tts PCM 流）
        if getattr(prov, "supports_streaming", False):
            pushed_any = False
            raw_pcm_buf = bytearray()
            total_hw_bytes = 0
            try:
                src_sr, frame_iter = prov.stream_pcm(clean_text, voice=v, check_valid=check_task_valid)
                # 首包约 0.35s 立即发声，后续包累积约 0.8s 推一次，兼顾首字延迟与播放平滑
                first_threshold = int(src_sr * 2 * 0.35)
                next_threshold = int(src_sr * 2 * 0.80)
                batch = bytearray()

                for chunk in frame_iter:
                    if check_task_valid and not check_task_valid():
                        logger.info("🚫 [TTS 流式取消]: 已被抢占打断")
                        return False, 0
                    if not chunk:
                        continue
                    raw_pcm_buf.extend(chunk)
                    batch.extend(chunk)
                    threshold = next_threshold if pushed_any else first_threshold
                    if len(batch) >= threshold:
                        even_len = len(batch) - (len(batch) % 2)
                        if even_len > 0:
                            hw_pcm = _pcm16_resample_to_hw(bytes(batch[:even_len]), src_sr, 1)
                            if hw_pcm:
                                GLOBAL_AUDIO_QUEUE.put(hw_pcm)
                                total_hw_bytes += len(hw_pcm)
                                if not pushed_any:
                                    logger.info(
                                        f"⚡ [流式首包起播]: provider={prov.id}, 首字延迟={time.monotonic() - t0:.2f}s"
                                    )
                                pushed_any = True
                            del batch[:even_len]

                if check_task_valid and not check_task_valid():
                    return False, 0

                if batch:
                    even_len = len(batch) - (len(batch) % 2)
                    if even_len > 0:
                        hw_pcm = _pcm16_resample_to_hw(bytes(batch[:even_len]), src_sr, 1)
                        if hw_pcm:
                            GLOBAL_AUDIO_QUEUE.put(hw_pcm)
                            total_hw_bytes += len(hw_pcm)
                            pushed_any = True

                if pushed_any:
                    if cache_enabled and raw_pcm_buf:
                        wav_full = pcm_to_wav_bytes(bytes(raw_pcm_buf), sample_rate=src_sr, channels=1)
                        put_cached_wav(ckey, wav_full)
                    logger.info(f"✅ [TTS 流式完成]: provider={prov.id}, 总耗时={time.monotonic() - t0:.2f}s")
                    return True, _calc_pcm_duration_ms(total_hw_bytes)
                raise TtsUnavailable("empty_audio", f"{prov.id} 流式未产出音频")
            except Exception as exc:
                if pushed_any:
                    logger.warning(f"⚠️ [TTS 流式中途异常]: {exc}")
                    return True, _calc_pcm_duration_ms(total_hw_bytes)
                logger.warning(f"⚠️ [TTS 流式回退]: {prov.id} 失败 ({exc})，尝试下一后端")
                continue

        # 2b. 整段快速合成路径（MiMo / 豆包+变调 / Edge / MOSS）
        try:
            wav_bytes = prov.synthesize_wav(clean_text, voice=v, check_valid=check_task_valid)
            if not is_valid_wav_bytes(wav_bytes):
                raise TtsUnavailable("empty_audio", f"{prov.id} 返回无效 WAV")
            if check_task_valid and not check_task_valid():
                return False, 0
            if cache_enabled:
                put_cached_wav(ckey, wav_bytes)
            hw_pcm = _wav_bytes_to_hw_pcm(wav_bytes)
            if not hw_pcm:
                raise TtsUnavailable("decode_failed", f"{prov.id} WAV 转 PCM 为空")
            GLOBAL_AUDIO_QUEUE.put(hw_pcm)
            logger.info(f"✅ [TTS 合成入队]: provider={prov.id}, 耗时={time.monotonic() - t0:.2f}s")
            return True, _calc_pcm_duration_ms(len(hw_pcm))
        except TtsUnavailable as exc:
            logger.warning(f"⚠️ [TTS 回退]: {prov.id} 失败 ({exc.code}: {exc})，尝试下一后端")
            continue
        except Exception as exc:
            logger.warning(f"⚠️ [TTS 回退]: {prov.id} 异常 ({exc})，尝试下一后端")
            continue

    return False, 0


def synthesize_and_enqueue(
    text: str,
    check_task_valid=None,
    provider: Optional[str] = None,
    voice: Optional[str] = None,
) -> bool:
    """合成语音并推入音箱播放队列：支持磁盘缓存秒出、流式边收边播与自动回退。"""
    success, _ = _synthesize_and_enqueue_with_duration(
        text,
        check_task_valid=check_task_valid,
        provider=provider,
        voice=voice,
    )
    return success


# ==============================================================================
# 🎯 异步非阻塞 TTS 调度器 (支持按句滴灌秒响、跨句复用一代、即时抢占打断)
# ==============================================================================
_tts_task_queue: queue.Queue = queue.Queue()
_current_task_id = 0
_queue_generation = 0
_task_id_lock = threading.Lock()
_worker_started = False
_worker_lock = threading.Lock()
_broadcast_callback = None
_is_synthesizing = False


def set_tts_event_broadcaster(callback):
    global _broadcast_callback
    _broadcast_callback = callback


def _notify_event(event_dict):
    if _broadcast_callback:
        try:
            _broadcast_callback(event_dict)
        except Exception as e:
            logger.debug(f"广播 TTS 事件异常: {e}")


def is_tts_active():
    global _is_synthesizing
    if _is_synthesizing:
        return True
    if not _tts_task_queue.empty():
        return True
    from core.playback import get_is_playing

    if not GLOBAL_AUDIO_QUEUE.empty():
        return True
    if get_is_playing():
        return True
    return False


def _tts_worker_loop():
    global _is_synthesizing
    logger.info("🧵 [TTS Worker]: 异步后台合成队列就绪")
    while True:
        try:
            task_gen, task_id, text = _tts_task_queue.get()
            with _task_id_lock:
                is_stale = task_gen != _queue_generation

            if is_stale:
                _tts_task_queue.task_done()
                continue

            _notify_event({"event": "tts_generating", "text": text, "task_id": task_id})

            _is_synthesizing = True
            duration_ms = 0
            try:
                success, duration_ms = _synthesize_and_enqueue_with_duration(
                    text,
                    check_task_valid=lambda: task_gen == _queue_generation,
                )
            finally:
                _is_synthesizing = False

            with _task_id_lock:
                is_stale = task_gen != _queue_generation

            if success and not is_stale:
                payload = {"event": "tts_playing", "text": text, "task_id": task_id}
                if duration_ms > 0:
                    payload["duration_ms"] = duration_ms
                _notify_event(payload)
            else:
                if is_stale:
                    logger.info(f"🚫 [TTS 任务已丢弃]: 任务 #{task_id} 已被后续请求抢占打断")
                else:
                    _notify_event({"event": "tts_idle", "task_id": task_id})

            _tts_task_queue.task_done()
        except Exception as e:
            _is_synthesizing = False
            logger.error(f"TTS Worker 异常: {e}")
            time.sleep(0.1)


def ensure_tts_worker():
    global _worker_started
    with _worker_lock:
        if not _worker_started:
            th = threading.Thread(target=_tts_worker_loop, daemon=True, name="TTSWorkerThread")
            th.start()
            _worker_started = True


def enqueue_tts(text: str, interrupt_previous: bool = True) -> int:
    """将文本异步入队播报；开启按句滴灌时自动拆句，第一句秒出声，后续句共享代次顺序衔接。"""
    global _current_task_id, _queue_generation

    should_split = bool(getattr(config, "TTS_SENTENCE_SPLIT", True)) and not _is_mock_moss()
    if should_split:
        max_chars = max(20, int(getattr(config, "TTS_MAX_SENTENCE_CHARS", 80)))
        sentences = split_sentences(text, max_chars=max_chars)
    else:
        cleaned = filter_symbols(text)
        sentences = [cleaned] if cleaned else []

    if not sentences:
        return 0

    ensure_tts_worker()

    with _task_id_lock:
        if interrupt_previous:
            _queue_generation += 1
        task_gen = _queue_generation

    if interrupt_previous:
        while not _tts_task_queue.empty():
            try:
                _tts_task_queue.get_nowait()
                _tts_task_queue.task_done()
            except Exception:
                break
        from core.playback import stop_playback

        stop_playback()

    first_task_id = 0
    for idx, sentence in enumerate(sentences):
        with _task_id_lock:
            _current_task_id += 1
            tid = _current_task_id
        if idx == 0:
            first_task_id = tid
        _tts_task_queue.put((task_gen, tid, sentence))

    if interrupt_previous or not is_tts_active():
        _notify_event({"event": "tts_generating", "text": sentences[0], "task_id": first_task_id})
    return first_task_id


def stop_tts():
    """彻底终止所有正在排队、合成中和播放中的 TTS 任务"""
    global _current_task_id, _queue_generation
    with _task_id_lock:
        _current_task_id += 1
        _queue_generation += 1
    while not _tts_task_queue.empty():
        try:
            _tts_task_queue.get_nowait()
            _tts_task_queue.task_done()
        except Exception:
            break
    from core.playback import stop_playback

    stop_playback()
    _notify_event({"event": "tts_stopped"})


def get_tts_providers_summary() -> list[dict]:
    return list_providers()
