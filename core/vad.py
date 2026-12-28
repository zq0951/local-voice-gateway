import subprocess
import time
import wave
import logging
import os
import shutil
import config
from config import (
    SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH, CHUNK_SIZE, 
    ENERGY_THRESHOLD, MIN_ENERGY_THRESHOLD, VAD_MULTIPLIER, 
    SILENCE_TIMEOUT, MAX_RECORD_SECONDS, PRE_SPEECH_BUFFER, 
    CHUNK_DURATION_MS
)
from utils.audio import calc_rms
from core.audio_device import AudioDeviceManager
from core.audio_processor import MicAudioProcessor, SileroVADStream
from core.playback import get_is_playing

logger = logging.getLogger("LocalVoiceGateway")

_global_noise_floor = 0.0
_global_calibrated_threshold = 0.0
_active_input_device = {"index": None, "name": "default", "host_api": "", "keyword": ""}
_last_logged_input_device = None
is_enrolling_event = __import__('threading').Event()


def get_active_input_device_info() -> dict:
    """返回当前生效的输入设备信息副本。"""
    return dict(_active_input_device)


def set_active_input_device_info(index, name: str, host_api: str, keyword: str = "", log_change: bool = True):
    """更新并按需记录当前生效的输入设备信息。"""
    global _active_input_device, _last_logged_input_device
    _active_input_device = {
        "index": index,
        "name": str(name or "default"),
        "host_api": str(host_api or ""),
        "keyword": str(keyword or ""),
    }
    marker = (index, _active_input_device["name"], _active_input_device["host_api"])
    if log_change and marker != _last_logged_input_device:
        _last_logged_input_device = marker
        idx_str = f"#{index}" if index is not None else "default"
        kw_str = f", keyword='{keyword}'" if keyword else ""
        logger.info(
            f"🎙️ [输入设备锁定]: {idx_str} {_active_input_device['name']} ({_active_input_device['host_api']}{kw_str})"
        )


class PyAudioStreamReader:
    """跨平台麦克风流读取器 (统一包装为与 subprocess.Popen 兼容的对象)"""
    def __init__(self, sample_rate, channels, chunk_size):
        import pyaudio
        self.p = pyaudio.PyAudio()
        keyword = str(getattr(config, "CAPTURE_DEVICE_KEYWORD", "") or "").strip()
        dev_idx, dev_name, host_api = AudioDeviceManager.resolve_pyaudio_input_device(
            self.p, keyword=keyword, sample_rate=sample_rate, channels=channels
        )
        open_kwargs = {
            "format": pyaudio.paInt16,
            "channels": channels,
            "rate": sample_rate,
            "input": True,
            "frames_per_buffer": chunk_size,
        }
        if dev_idx is not None:
            open_kwargs["input_device_index"] = dev_idx
        try:
            self.stream = self.p.open(**open_kwargs)
        except Exception as e:
            if dev_idx is None:
                raise
            logger.warning(f"⚠️ 打开指定输入设备 #{dev_idx} '{dev_name}' 失败 ({e})，自动回退系统默认设备重试")
            open_kwargs.pop("input_device_index", None)
            dev_idx = None
            try:
                d_info = self.p.get_default_input_device_info()
                dev_name = str(d_info.get("name", "default"))
                host_api = str(self.p.get_host_api_info_by_index(int(d_info.get("hostApi", 0))).get("name", "unknown"))
            except Exception:
                dev_name = "default"
                host_api = "unknown"
            self.stream = self.p.open(**open_kwargs)

        set_active_input_device_info(dev_idx, dev_name, host_api, keyword=keyword, log_change=True)
        self.processor = MicAudioProcessor(sample_rate=sample_rate)
        self.closed = False

    class _StdoutWrapper:
        def __init__(self, parent):
            self.parent = parent

        def read(self, n):
            if self.parent.closed:
                return b''
            try:
                frames = max(1, n // (2 * CHANNELS))
                raw = self.parent.stream.read(frames, exception_on_overflow=False)
                if raw:
                    raw = self.parent.processor.process_pcm(raw)
                return raw
            except Exception as e:
                logger.debug(f"PyAudio 读取音频流异常: {e}")
                return b''

    @property
    def stdout(self):
        return self._StdoutWrapper(self)

    def terminate(self):
        self.close()

    def kill(self):
        self.close()

    def wait(self, timeout=None):
        self.close()

    def poll(self):
        return 0 if self.closed else None

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            try:
                self.p.terminate()
            except Exception:
                pass

def cleanup_arecord():
    """安全回收遗留的 arecord 麦克风录音进程"""
    if os.name == 'nt' or not shutil.which("pkill"):
        return
    try:
        subprocess.run(["pkill", "-9", "-f", "arecord -q -f S16_LE"], 
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        logger.debug(f"pkill arecord 清理异常: {e}")

def create_microphone_stream():
    """创建一个连续读取麦克风 16kHz PCM 的流对象 (优先 ALSA arecord，Windows/非 ALSA 环境自动回退至 PyAudio)"""
    cleanup_arecord()
    if os.name != 'nt' and shutil.which("arecord"):
        proc = subprocess.Popen(
            ["arecord", "-q", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", str(CHANNELS), "-t", "raw"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        return proc
    else:
        return PyAudioStreamReader(SAMPLE_RATE, CHANNELS, CHUNK_SIZE)

def check_tts_active():
    try:
        from core.tts import is_tts_active
        return is_tts_active()
    except Exception:
        from core.playback import get_is_playing
        return get_is_playing()

def record_audio_until_silence(output_filename="temp_recorded.wav", allow_enrolling=False, listen_timeout=None):
    """
    使用自适应动态阈值 VAD 录音直到静音
    listen_timeout: 尚未开始说话前的最大等待时长(秒)，超时返回 None
    返回: (output_path, trigger_rms)
    """
    if config.AUDIO_DUPLEX_MODE == "half" and check_tts_active():
        while check_tts_active():
            time.sleep(0.05)
        time.sleep(0.2)

    cleanup_arecord()
    
    proc = create_microphone_stream()
    
    frames = []
    pre_buffer = []
    is_speaking = False
    trigger_rms = 0
    silence_start = None
    record_start = None
    wait_start = None
    bytes_per_chunk = CHUNK_SIZE * SAMPLE_WIDTH
    energy_threshold = float(getattr(config, "ENERGY_THRESHOLD", ENERGY_THRESHOLD))
    min_energy_threshold = float(getattr(config, "MIN_ENERGY_THRESHOLD", MIN_ENERGY_THRESHOLD))
    vad_multiplier = float(getattr(config, "VAD_MULTIPLIER", VAD_MULTIPLIER))
    silence_timeout = float(getattr(config, "SILENCE_TIMEOUT", SILENCE_TIMEOUT))
    max_record_seconds = float(getattr(config, "MAX_RECORD_SECONDS", MAX_RECORD_SECONDS))
    pre_speech_buffer = int(getattr(config, "PRE_SPEECH_BUFFER", PRE_SPEECH_BUFFER))
    vad_stream = SileroVADStream(sample_rate=SAMPLE_RATE)

    global _global_noise_floor, _global_calibrated_threshold

    noise_floor = _global_noise_floor
    alpha = 0.05
    calibrated_threshold = _global_calibrated_threshold if _global_calibrated_threshold > 0 else energy_threshold

    try:
        while True:
            if not allow_enrolling and is_enrolling_event.is_set():
                logger.info("⏸️ [麦克风互斥]: 正在录入声纹，主循环让出声卡")
                break

            now = time.time()
            if not is_speaking:
                if listen_timeout is not None:
                    if wait_start is None:
                        wait_start = now
                    elif now - wait_start > listen_timeout:
                        break

                if config.AUDIO_DUPLEX_MODE == "half" and check_tts_active():
                    break
            else:
                if config.AUDIO_DUPLEX_MODE == "half" and check_tts_active():
                    # 已在说话中途若被扬声器抢断则截断保存
                    break

            data = proc.stdout.read(bytes_per_chunk)
            if not data or len(data) < bytes_per_chunk:
                break
            rms = calc_rms(data, SAMPLE_WIDTH)
            vad_prob = vad_stream.process_pcm(data)
            playing = get_is_playing()

            if vad_prob is not None:
                base_prob_th = float(getattr(config, "SILERO_VAD_THRESHOLD", 0.45))
                prob_th = min(0.85, base_prob_th + 0.25) if playing else base_prob_th
                min_rms = max(120.0, min_energy_threshold * 0.4)

                if not is_speaking:
                    pre_buffer.append(data)
                    if len(pre_buffer) > pre_speech_buffer:
                        pre_buffer.pop(0)

                    if vad_prob >= prob_th and rms >= min_rms:
                        if config.AUDIO_DUPLEX_MODE == "half" and playing:
                            continue

                        is_speaking = True
                        trigger_rms = rms
                        record_start = time.time()
                        silence_start = None
                        frames.extend(pre_buffer)
                        pre_buffer = []
                        logger.info(f"🎤 [Silero-VAD] 检测到人声 (prob={vad_prob:.2f}>={prob_th:.2f}, RMS={int(rms)})，开始录制!")
                else:
                    frames.append(data)
                    if vad_prob < (prob_th * 0.65):
                        if silence_start is None:
                            silence_start = time.time()
                        elif time.time() - silence_start > silence_timeout:
                            logger.info(f"🛑 [Silero-VAD] 静默持续 {silence_timeout}s，录音结束 (共 {len(frames)} 帧)")
                            break
                    else:
                        silence_start = None

                    if time.time() - record_start > max_record_seconds:
                        logger.info(f"⏰ [Silero-VAD] 达到最大录音时长 {max_record_seconds}s，强制截断")
                        break
            else:
                current_multiplier = vad_multiplier * 2.5 if playing else vad_multiplier

                if not is_speaking:
                    if noise_floor == 0:
                        noise_floor = rms
                    else:
                        noise_floor = (1 - alpha) * noise_floor + alpha * rms

                    calibrated_threshold = max(min_energy_threshold, noise_floor * current_multiplier)

                    pre_buffer.append(data)
                    if len(pre_buffer) > pre_speech_buffer:
                        pre_buffer.pop(0)

                    if rms > calibrated_threshold and rms > min_energy_threshold:
                        if config.AUDIO_DUPLEX_MODE == "half" and playing:
                            continue

                        is_speaking = True
                        trigger_rms = rms
                        record_start = time.time()
                        silence_start = None
                        frames.extend(pre_buffer)
                        pre_buffer = []
                        logger.info(f"🎤 [VAD] 检测到人声 (RMS={int(rms)} > 阈值={int(calibrated_threshold)})，开始录制!")
                else:
                    frames.append(data)
                    if rms < (calibrated_threshold * 0.8):
                        if silence_start is None:
                            silence_start = time.time()
                        elif time.time() - silence_start > silence_timeout:
                            logger.info(f"🛑 [VAD] 静默持续 {silence_timeout}s，录音结束 (共 {len(frames)} 帧)")
                            break
                    else:
                        silence_start = None

                    if time.time() - record_start > max_record_seconds:
                        logger.info(f"⏰ [VAD] 达到最大录音时长 {max_record_seconds}s，强制截断")
                        break
    finally:
        _global_noise_floor = noise_floor
        _global_calibrated_threshold = calibrated_threshold
        
        was_running = proc.poll() is None
        if was_running:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass

    if not frames:
        return None, 0

    with wave.open(output_filename, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b''.join(frames))

    duration = len(frames) * CHUNK_DURATION_MS / 1000
    logger.info(f"✅ 录音完成并保存: {output_filename} ({duration:.1f}s), 触发 RMS: {int(trigger_rms)}")
    return output_filename, trigger_rms
