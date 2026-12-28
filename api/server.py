import os
import re
import json
import asyncio
import logging
import tempfile
from typing import List, Set, Optional
from fastapi import FastAPI, Body, File, Form, UploadFile, WebSocket, WebSocketDisconnect
import asyncio
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.middleware.cors import CORSMiddleware
import config
from core.playback import play_ding, stop_playback, set_playback_callback
import core.tts as tts_core
from core.tts import (
    enqueue_tts,
    get_tts_providers_summary,
    is_tts_ready,
    set_tts_event_broadcaster,
    stop_tts,
    synthesize_and_enqueue,
)
from core.tts_cache import cache_stats, clear_cache
from core.stt import LOCAL_STT_ENGINE, init_stt_engine, transcribe_audio
from core.speaker_verifier import SPEAKER_VERIFIER
from core.wakeword import WAKEWORD_DETECTOR
from core.enrollment import VOICEPRINT_MANAGER
from core.vad import get_active_input_device_info
from core.audio_device import AudioDeviceManager

logger = logging.getLogger("LocalVoiceGateway")

# 运行时持久化配置路径 (优先使用 models/config/ 专用目录，便于 Docker 目录级持久化挂载)
CONFIG_DIR = os.path.join(config.BASE_DIR, "models", "config")
RUNTIME_CONFIG_FILE = os.path.join(CONFIG_DIR, "runtime_config.json")
LEGACY_CONFIG_FILE = os.path.join(config.BASE_DIR, "models", "runtime_config.json")

def save_runtime_config():
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        # 严禁将任何 API Key / Token 写入 runtime_config.json
        data = {
            "trigger_mode": config.TRIGGER_MODE,
            "auto_speak": config.AUTO_SPEAK,
            "wake_word_model": config.WAKE_WORD_MODEL,
            "wake_word_threshold": float(getattr(config, "WAKE_WORD_THRESHOLD", 0.5)),
            "voiceprint_threshold": float(getattr(config, "VOICEPRINT_THRESHOLD", 0.5)),
            "tts_provider": getattr(config, "TTS_PROVIDER", "moss"),
            "tts_voice": getattr(config, "TTS_VOICE", ""),
            "tts_rate": getattr(config, "TTS_RATE", 0),
            "tts_pitch": getattr(config, "TTS_PITCH", 0),
            "tts_doubao_pitch": getattr(config, "TTS_DOUBAO_PITCH", 0),
            "tts_mimo_model": getattr(config, "TTS_MIMO_MODEL", "mimo-v2.5-tts"),
            "tts_mimo_style": getattr(config, "TTS_MIMO_STYLE", ""),
            "tts_sentence_split": getattr(config, "TTS_SENTENCE_SPLIT", True),
            "tts_cache_enabled": getattr(config, "TTS_CACHE_ENABLED", True),
        }
        with open(RUNTIME_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"保存运行时配置失败: {e}")

def load_runtime_config():
    target_file = RUNTIME_CONFIG_FILE
    if not os.path.exists(target_file) and os.path.exists(LEGACY_CONFIG_FILE):
        target_file = LEGACY_CONFIG_FILE

    if os.path.exists(target_file):
        try:
            with open(target_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "trigger_mode" in data:
                config.TRIGGER_MODE = data["trigger_mode"]
            if "auto_speak" in data:
                config.AUTO_SPEAK = data["auto_speak"]
            if "wake_word_model" in data:
                config.WAKE_WORD_MODEL = data["wake_word_model"]
            if "wake_word_threshold" in data and data["wake_word_threshold"] is not None:
                config.WAKE_WORD_THRESHOLD = float(data["wake_word_threshold"])
                WAKEWORD_DETECTOR.threshold = config.WAKE_WORD_THRESHOLD
            if "voiceprint_threshold" in data and data["voiceprint_threshold"] is not None:
                config.VOICEPRINT_THRESHOLD = float(data["voiceprint_threshold"])
                SPEAKER_VERIFIER.threshold = config.VOICEPRINT_THRESHOLD
            if "tts_provider" in data and str(data["tts_provider"]).strip():
                config.TTS_PROVIDER = str(data["tts_provider"]).strip().lower()
            if "tts_voice" in data:
                config.TTS_VOICE = str(data["tts_voice"] or "").strip()
            if "tts_rate" in data:
                config.TTS_RATE = int(data["tts_rate"])
            if "tts_pitch" in data:
                config.TTS_PITCH = int(data["tts_pitch"])
            if "tts_doubao_pitch" in data:
                config.TTS_DOUBAO_PITCH = int(data["tts_doubao_pitch"])
            if "tts_mimo_model" in data and data["tts_mimo_model"]:
                config.TTS_MIMO_MODEL = str(data["tts_mimo_model"]).strip()
            if "tts_mimo_style" in data:
                config.TTS_MIMO_STYLE = str(data["tts_mimo_style"] or "").strip()
            if "tts_sentence_split" in data:
                config.TTS_SENTENCE_SPLIT = bool(data["tts_sentence_split"])
            if "tts_cache_enabled" in data:
                config.TTS_CACHE_ENABLED = bool(data["tts_cache_enabled"])
            logger.info(f"💾 已从本地存储恢复运行时配置 ({os.path.basename(target_file)}): mode={config.TRIGGER_MODE}, auto_speak={config.AUTO_SPEAK}, tts={getattr(config, 'TTS_PROVIDER', 'moss')}")
            # 如果从旧路径读取成功，自动迁移保存至新目录
            if target_file == LEGACY_CONFIG_FILE:
                save_runtime_config()
        except Exception as e:
            logger.warning(f"读取运行时配置失败: {e}")

load_runtime_config()

app = FastAPI(title="Local Voice Gateway", version="1.0.0")

cors_origins = [o.strip() for o in getattr(config, "CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins if cors_origins else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 活跃 WebSocket 客户端集合，用于广播事件
connected_clients: Set[WebSocket] = set()
client_labels: dict[WebSocket, str] = {}
_main_async_loop: Optional[asyncio.AbstractEventLoop] = None


def _identify_ws_client(websocket: WebSocket) -> str:
    raw = (websocket.query_params.get("client") or "").strip()
    if raw:
        return raw[:40]
    origin = (websocket.headers.get("origin") or "").lower()
    ua = (websocket.headers.get("user-agent") or "").lower()
    if "dsh-app" in origin or "deepseek" in ua:
        return "dsh-desktop"
    if "electron" in ua:
        return "electron-client"
    if "node" in ua or "undici" in ua:
        return "node-client"
    if websocket.client:
        return f"{websocket.client.host}:{websocket.client.port}"
    return "unknown"

@app.on_event("startup")
async def _on_fastapi_startup():
    global _main_async_loop
    _main_async_loop = asyncio.get_running_loop()
    if os.name == "nt":
        def _win_exception_handler(loop, context):
            exc = context.get("exception")
            if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
                return
            loop.default_exception_handler(context)
        _main_async_loop.set_exception_handler(_win_exception_handler)

async def broadcast_event(event_data: dict):
    """向所有连接的外部 Agent 或 Web UI 客户端广播事件"""
    if not connected_clients:
        return
    disconnected = set()
    for ws in list(connected_clients):
        try:
            await ws.send_json(event_data)
        except Exception:
            disconnected.add(ws)
    for ws in disconnected:
        if ws in connected_clients:
            connected_clients.remove(ws)
        client_labels.pop(ws, None)

def sync_broadcast_event(event_data: dict):
    """从普通同步后台线程向全局 WebSocket 客户端安全广播事件"""
    global _main_async_loop
    if _main_async_loop is not None and _main_async_loop.is_running() and connected_clients:
        try:
            asyncio.run_coroutine_threadsafe(broadcast_event(event_data), _main_async_loop)
        except Exception as e:
            logger.debug(f"同步广播事件调度异常: {e}")

# 将同步广播接入 TTS 与扬声器状态机
set_tts_event_broadcaster(sync_broadcast_event)

def _on_playback_state_changed(is_playing: bool):
    if not is_playing:
        sync_broadcast_event({"event": "tts_idle"})
    else:
        sync_broadcast_event({"event": "playback_started"})

set_playback_callback(_on_playback_state_changed)

@app.get("/v1/system/status")
async def get_status():
    has_profiles = bool(SPEAKER_VERIFIER.centroids)
    effective_mode = "wake_word" if (config.TRIGGER_MODE == "voiceprint_passive" and not has_profiles) else config.TRIGGER_MODE
    providers_info = get_tts_providers_summary()
    return {
        "status": "running",
        "trigger_mode": config.TRIGGER_MODE,
        "effective_trigger_mode": effective_mode,
        "audio_duplex_mode": config.AUDIO_DUPLEX_MODE,
        "auto_speak": config.AUTO_SPEAK,
        "wake_word_model": config.WAKE_WORD_MODEL,
        "voiceprint_threshold": config.VOICEPRINT_THRESHOLD,
        "tts_ready": is_tts_ready(),
        "tts_provider": getattr(config, "TTS_PROVIDER", "moss"),
        "tts_voice": getattr(config, "TTS_VOICE", ""),
        "tts_available_providers": [p["id"] for p in providers_info if p["available"]],
        "tts_cache_enabled": bool(getattr(config, "TTS_CACHE_ENABLED", True)),
        "stt_ready": bool(LOCAL_STT_ENGINE.is_initialized),
        "stt_device": LOCAL_STT_ENGINE.device,
        "registered_speakers": list(SPEAKER_VERIFIER.centroids.keys()),
        "ws_clients": list(client_labels.values()),
        "input_device": get_active_input_device_info(),
        "mic_config": {
            "input_gain": float(getattr(config, "MIC_INPUT_GAIN", 1.0)),
            "agc_enabled": bool(getattr(config, "MIC_AGC_ENABLED", True)),
            "agc_target_rms": float(getattr(config, "MIC_AGC_TARGET_RMS", 2800.0)),
            "agc_max_gain": float(getattr(config, "MIC_AGC_MAX_GAIN", 8.0)),
            "agc_noise_gate_rms": float(getattr(config, "MIC_AGC_NOISE_GATE_RMS", 60.0)),
        },
    }


@app.get("/v1/system/audio_devices")
async def get_audio_devices():
    """查询当前锁定的输入设备及系统可用录音设备列表"""
    capture_devices = await asyncio.to_thread(AudioDeviceManager.get_capture_devices)
    return {
        "status": "ok",
        "active_input": get_active_input_device_info(),
        "capture_devices": capture_devices,
    }

@app.post("/v1/system/mode")
async def set_trigger_mode(mode: str = Body(..., embed=True)):
    """
    动态切换触发模式:
    - wake_word (仅关键词唤醒，防打游戏误触)
    - voiceprint_passive (纯声纹被动常开)
    - hybrid (关键词激活 + 声纹识别)
    """
    valid_modes = ["wake_word", "voiceprint_passive", "hybrid"]
    if mode not in valid_modes:
        return JSONResponse(status_code=400, content={"error": f"无效模式，允许的值为: {valid_modes}"})
    
    config.TRIGGER_MODE = mode
    save_runtime_config()
    logger.info(f"🔄 触发模式已动态切换为: {mode}")
    await broadcast_event({"event": "mode_changed", "new_mode": mode})
    return {"status": "ok", "current_mode": mode}

@app.get("/v1/system/wakeword")
async def get_wakeword_info():
    """获取可用唤醒词列表及当前配置"""
    return {
        "current_model": config.WAKE_WORD_MODEL,
        "threshold": config.WAKE_WORD_THRESHOLD,
        "available_models": WAKEWORD_DETECTOR.get_available_models()
    }

@app.post("/v1/system/wakeword")
async def set_wakeword(model: str = Body(..., embed=True), threshold: float = Body(None, embed=True)):
    """动态热切换唤醒词模型（无需重启进程）"""
    if threshold is not None:
        config.WAKE_WORD_THRESHOLD = float(threshold)
        WAKEWORD_DETECTOR.threshold = float(threshold)
    config.WAKE_WORD_MODEL = model
    success = await asyncio.to_thread(WAKEWORD_DETECTOR.reload_models, model)
    save_runtime_config()
    logger.info(f"🔄 唤醒词已动态热重载为: {model} (成功={success})")
    await broadcast_event({"event": "wakeword_changed", "model": model, "threshold": config.WAKE_WORD_THRESHOLD})
    return {"status": "ok" if success else "failed", "current_model": model, "threshold": config.WAKE_WORD_THRESHOLD}

@app.post("/v1/system/autospeak")
async def set_autospeak(enabled: bool = Body(..., embed=True)):
    """动态开启/关闭大模型回复自动朗读 (闭嘴开关联动)"""
    config.AUTO_SPEAK = bool(enabled)
    save_runtime_config()
    logger.info(f"🔄 自动朗读回复已设为: {config.AUTO_SPEAK}")
    await broadcast_event({"event": "autospeak_changed", "enabled": config.AUTO_SPEAK})
    return {"status": "ok", "auto_speak": config.AUTO_SPEAK}

@app.post("/v1/audio/ding")
async def trigger_ding():
    """主动播放一次低延迟 ding 提示音"""
    play_ding()
    return {"status": "ok"}

@app.post("/v1/audio/speak")
async def speak_text(
    text: str = Body(..., embed=True),
    interrupt: bool = Body(True, embed=True),
):
    """让本地音箱主动合成并播报一段文本 (interrupt=True 抢占打断旧播报；interrupt=False 顺序排队无损衔接)"""
    clean = text.strip()
    if not clean:
        return JSONResponse(status_code=400, content={"error": "播报文本不能为空"})

    task_id = enqueue_tts(clean, interrupt_previous=bool(interrupt))
    return {"status": "queued", "task_id": task_id, "interrupt": bool(interrupt)}

@app.post("/v1/audio/stop")
async def stop_audio():
    """立即打断当前合成与播报并清空任务队列 (闭嘴开关)"""
    stop_tts()
    return {"status": "ok"}


MAX_SPEECH_TEXT_CHARS = 1200


async def _synthesize_speech_response(payload: dict):
    """整段单次合成并返回 WAV 音频字节，不做分句切分。"""
    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})

    raw_text = payload.get("input")
    if raw_text is None or (isinstance(raw_text, str) and not raw_text.strip()):
        raw_text = payload.get("text")
    clean_text = str(raw_text or "").strip()
    if not clean_text:
        return JSONResponse(status_code=400, content={"error": "input/text 不能为空"})
    if len(clean_text) > MAX_SPEECH_TEXT_CHARS:
        return JSONResponse(
            status_code=400,
            content={"error": f"文本长度超过 {MAX_SPEECH_TEXT_CHARS} 字符上限"},
        )

    raw_voice = payload.get("voice")
    clean_voice = str(raw_voice).strip() if isinstance(raw_voice, str) and raw_voice.strip() else None

    raw_provider = payload.get("provider")
    clean_provider = str(raw_provider).strip().lower() if isinstance(raw_provider, str) and raw_provider.strip() else None

    if not is_tts_ready(clean_provider):
        target_p = (clean_provider or getattr(config, "TTS_PROVIDER", "moss") or "moss").strip().lower()
        if target_p == "moss":
            try:
                await asyncio.to_thread(tts_core.init_tts_engine, True)
            except Exception:
                pass
    if not is_tts_ready(clean_provider):
        return JSONResponse(status_code=503, content={"error": "TTS 引擎不可用或尚未就绪"})

    try:
        wav_bytes = await asyncio.to_thread(
            tts_core.synthesize_to_wav_bytes,
            clean_text,
            clean_voice,
            clean_provider,
        )
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": str(exc)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"TTS 合成失败: {exc}"})

    if not wav_bytes or len(wav_bytes) < 44:
        return JSONResponse(status_code=500, content={"error": "TTS 合成失败或输出无效空音频"})

    return Response(content=wav_bytes, media_type="audio/wav")


@app.get("/v1/tts/providers")
async def get_tts_providers():
    """列出所有已注册的 TTS 后端、当前可用状态与音色目录"""
    return {
        "status": "ok",
        "current_provider": getattr(config, "TTS_PROVIDER", "moss"),
        "current_voice": getattr(config, "TTS_VOICE", ""),
        "cache": cache_stats(),
        "providers": get_tts_providers_summary(),
    }


@app.post("/v1/tts/config")
async def update_tts_config(payload: dict = Body(default={})):
    """动态切换 TTS 后端/音色/语速/升调/分句开关（持久化非敏感字段，严禁保存 API Key）"""
    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})

    if "provider" in payload and payload["provider"] is not None:
        prov = str(payload["provider"]).strip().lower()
        valid_ids = {"auto"} | {p["id"] for p in get_tts_providers_summary()}
        if prov not in valid_ids:
            return JSONResponse(status_code=400, content={"error": f"未知的 TTS 后端: {prov}"})
        config.TTS_PROVIDER = prov

    if "voice" in payload:
        config.TTS_VOICE = str(payload["voice"] or "").strip()
    if "rate" in payload and payload["rate"] is not None:
        config.TTS_RATE = max(-50, min(100, int(payload["rate"])))
    if "pitch" in payload and payload["pitch"] is not None:
        config.TTS_PITCH = max(-50, min(50, int(payload["pitch"])))
    if "doubao_pitch" in payload and payload["doubao_pitch"] is not None:
        config.TTS_DOUBAO_PITCH = max(0, min(30, int(payload["doubao_pitch"])))
    if "mimo_model" in payload and payload["mimo_model"]:
        config.TTS_MIMO_MODEL = str(payload["mimo_model"]).strip()
    if "mimo_style" in payload:
        config.TTS_MIMO_STYLE = str(payload["mimo_style"] or "").strip()
    if "sentence_split" in payload:
        config.TTS_SENTENCE_SPLIT = bool(payload["sentence_split"])
    if "cache_enabled" in payload:
        config.TTS_CACHE_ENABLED = bool(payload["cache_enabled"])

    save_runtime_config()
    await broadcast_event({
        "event": "tts_config_changed",
        "provider": config.TTS_PROVIDER,
        "voice": config.TTS_VOICE,
    })
    return {
        "status": "ok",
        "tts_provider": config.TTS_PROVIDER,
        "tts_voice": config.TTS_VOICE,
        "tts_rate": config.TTS_RATE,
        "tts_pitch": config.TTS_PITCH,
        "tts_doubao_pitch": config.TTS_DOUBAO_PITCH,
        "tts_sentence_split": config.TTS_SENTENCE_SPLIT,
        "tts_cache_enabled": config.TTS_CACHE_ENABLED,
    }


@app.post("/v1/tts/cache/clear")
async def clear_tts_cache_endpoint():
    """清空本地 TTS 磁盘缓存"""
    removed = await asyncio.to_thread(clear_cache)
    return {"status": "ok", "removed": removed}


@app.post("/v1/audio/speech")
async def audio_speech(payload: dict = Body(default={})):
    """OpenAI 兼容 HTTP TTS 接口：单次整段合成并返回 audio/wav 音频流。"""
    return await _synthesize_speech_response(payload)


@app.post("/v1/audio/tts")
async def audio_tts(payload: dict = Body(default={})):
    """HTTP TTS 接口别名：单次整段合成并返回 audio/wav 音频流。"""
    return await _synthesize_speech_response(payload)


_MIME_EXT_MAP = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/aac": ".aac",
    "audio/ogg": ".ogg",
    "audio/webm": ".webm",
    "audio/flac": ".flac",
}


def _resolve_audio_suffix(filename: Optional[str], content_type: Optional[str]) -> str:
    raw_ext = os.path.splitext(filename or "")[1].lower()
    if re.fullmatch(r"\.[a-z0-9]{1,8}", raw_ext):
        return raw_ext
    ctype = (content_type or "").split(";", 1)[0].strip().lower()
    return _MIME_EXT_MAP.get(ctype, ".wav")


async def _handle_stt_upload(
    upload: Optional[UploadFile],
    language: Optional[str],
    use_itn: bool,
    response_format: Optional[str],
):
    if upload is None:
        return JSONResponse(
            status_code=400,
            content={"error": "请通过 multipart 表单字段 'file' 或 'audio' 上传音频文件"},
        )

    max_bytes = max(1, int(getattr(config, "STT_MAX_AUDIO_MB", 25))) * 1024 * 1024
    suffix = _resolve_audio_suffix(upload.filename, upload.content_type)
    tmp_path = None
    total_read = 0

    try:
        with tempfile.NamedTemporaryFile(prefix="lvg_stt_", suffix=suffix, delete=False) as tf:
            tmp_path = tf.name
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"error": f"音频文件超过上限 ({max_bytes // (1024 * 1024)} MB)"},
                    )
                tf.write(chunk)

        if total_read == 0:
            return JSONResponse(status_code=400, content={"error": "上传的音频文件为空"})

        if not LOCAL_STT_ENGINE.is_initialized:
            await asyncio.to_thread(init_stt_engine)
        if not LOCAL_STT_ENGINE.is_initialized:
            return JSONResponse(
                status_code=503,
                content={"error": "STT 引擎未就绪，请检查 SenseVoiceSmall 模型目录与 funasr 依赖"},
            )

        lang_opt = (language or "auto").strip() or "auto"
        res = await transcribe_audio(tmp_path, language=lang_opt, use_itn=use_itn)
        text = res.get("text", "")

        fmt = (response_format or "json").strip().lower()
        if fmt == "text":
            return PlainTextResponse(text)
        return {
            "text": text,
            "language": res.get("lang"),
            "emotion": res.get("emotion"),
            "event": res.get("event"),
            "is_speech": bool(res.get("is_speech", False)),
        }
    finally:
        try:
            await upload.close()
        except Exception:
            pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/v1/audio/transcriptions")
@app.post("/v1/audio/stt")
@app.post("/v1/audio/transcribe")
async def transcribe_audio_endpoint(
    file: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    language: Optional[str] = Form(None),
    use_itn: bool = Form(True),
    response_format: Optional[str] = Form("json"),
    model: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
):
    """
    本地离线 STT 语音转文字接口 (FunASR SenseVoiceSmall):
    - 兼容 OpenAI `/v1/audio/transcriptions` (表单字段 `file`)
    - 兼容网关风格 `/v1/audio/stt` 与 `/v1/audio/transcribe` (支持字段 `file` 或 `audio`)
    """
    del model, prompt
    upload = file if file is not None else audio
    return await _handle_stt_upload(upload, language, use_itn, response_format)

# ==============================================================================
# 👤 声纹识别与多步引导录入 API (B1, B2, B3, B4)
# ==============================================================================

@app.get("/v1/voiceprint/profiles")
async def get_voiceprint_profiles():
    """B2: 获取声纹库中已录入的所有说话人信息"""
    profiles = await asyncio.to_thread(VOICEPRINT_MANAGER.list_profiles)
    return {"status": "ok", "profiles": profiles}

@app.delete("/v1/voiceprint/{name}")
async def delete_voiceprint_profile(name: str):
    """B3: 删除指定说话人的声纹库并热重载 (丢入线程池，避免重新计算质心阻塞事件循环)"""
    deleted = await asyncio.to_thread(VOICEPRINT_MANAGER.delete_profile, name)
    if not deleted:
        return JSONResponse(status_code=404, content={"error": f"说话人 '{name}' 不存在"})
    await broadcast_event({"event": "voice_profile_deleted", "speaker": name})
    return {"status": "ok", "deleted": name}

@app.post("/v1/voiceprint/enroll/start")
async def enroll_start(name: str = Body(..., embed=True), steps: int = Body(5, embed=True)):
    """B1 & B4: 开启多步短语引导录入会话，通知主循环挂起麦克风占用"""
    try:
        session_info = await asyncio.to_thread(VOICEPRINT_MANAGER.start_session, name, steps)
        await broadcast_event({"event": "enroll_started", "session": session_info})
        return {"status": "ok", "session": session_info}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

@app.post("/v1/voiceprint/enroll/record_step")
async def enroll_record_step(session_id: str = Body(..., embed=True)):
    """B1: 执行单步麦克风录制，提取声纹并推进引导步骤 (异步线程池执行，不卡死其他API)"""
    try:
        step_res = await asyncio.to_thread(VOICEPRINT_MANAGER.record_step, session_id)
        await broadcast_event({"event": "enroll_step_recorded", "step_result": step_res})
        return {"status": "ok" if step_res.get("success") else "failed", **step_res}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

@app.post("/v1/voiceprint/enroll/finish")
async def enroll_finish(session_id: str = Body(..., embed=True)):
    """B1: 完成录入，离群检验与剔除，正式存盘入库并热重载声纹库 (异步线程池执行)"""
    try:
        finish_res = await asyncio.to_thread(VOICEPRINT_MANAGER.finish_session, session_id)
        await broadcast_event({"event": "enroll_finished", "result": finish_res})
        return {"status": "ok", **finish_res}
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

@app.post("/v1/voiceprint/enroll/abort")
async def enroll_abort(session_id: str = Body(..., embed=True)):
    """中止录入并释放声卡"""
    VOICEPRINT_MANAGER.abort_session(session_id)
    await broadcast_event({"event": "enroll_aborted", "session_id": session_id})
    return {"status": "ok"}

@app.websocket("/v1/events")
async def websocket_events(websocket: WebSocket):
    """事件流 WebSocket：供外部 Agent (如 DSH 插件) 实时订阅唤醒与识别事件"""
    await websocket.accept()
    label = _identify_ws_client(websocket)
    connected_clients.add(websocket)
    client_labels[websocket] = label
    logger.info(
        f"🔌 外部客户端已连接事件流 [{label}] ({len(connected_clients)} 个客户端在线: {', '.join(client_labels.values())})"
    )
    try:
        while True:
            # 保持长连接并接收客户端控制消息
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_text("pong")
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        connected_clients.discard(websocket)
        client_labels.pop(websocket, None)
        logger.info(f"🔌 外部客户端已断开事件流 [{label}] (剩余 {len(connected_clients)} 个在线)")
