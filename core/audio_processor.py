import logging
import os
import threading
from typing import Optional

import numpy as np

import config

logger = logging.getLogger("LocalVoiceGateway")

_SILERO_WINDOW_SAMPLES = 512
_SOFT_LIMIT_KNEE = 24000.0
_SOFT_LIMIT_HEADROOM = 7500.0


class MicAudioProcessor:
    """
    麦克风输入实时预处理管线（按流独立实例化，保持跨帧状态）:
    1. ~85Hz 滑动均值高通 + 去直流，过滤风扇/机箱低频嗡嗡底噪（纯向量化，零震荡）。
    2. 软限幅 AGC（受 config.MIC_AGC_ENABLED 控制）:
       - MIC_INPUT_GAIN 作为初始/基准增益，总增益严格限制在 [MIC_AGC_MIN_GAIN, MIC_AGC_MAX_GAIN]；
       - 远场小声平滑抬升，近场大声快速回落 + tanh 软限幅防削波；
       - 纯静音底噪（< noise_gate_rms）不抬高增益并缓慢回落基准值，防拉爆环境噪声。
    """

    def __init__(self, sample_rate: Optional[int] = None, hp_window: int = 188):
        self.sample_rate = int(sample_rate or getattr(config, "SAMPLE_RATE", 16000))
        self.hp_window = max(2, int(hp_window))
        self._hp_tail = np.zeros(self.hp_window - 1, dtype=np.float32)

        min_g = float(getattr(config, "MIC_AGC_MIN_GAIN", 1.0))
        max_g = max(min_g, float(getattr(config, "MIC_AGC_MAX_GAIN", 8.0)))
        base_g = float(getattr(config, "MIC_INPUT_GAIN", 1.0))
        self.gain = float(min(max_g, max(min_g, base_g)))

    def _highpass(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        w = self.hp_window
        padded = np.concatenate((self._hp_tail, x))
        # 更新跨帧历史尾部，供下一帧衔接
        if padded.size >= w - 1:
            self._hp_tail = padded[-(w - 1):].copy()
        else:
            self._hp_tail = np.pad(padded, (w - 1 - padded.size, 0)).astype(np.float32, copy=False)

        csum = np.empty(padded.size + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(padded, dtype=np.float64, out=csum[1:])
        moving_avg = ((csum[w:] - csum[:-w]) / float(w)).astype(np.float32)
        return x - moving_avg

    @staticmethod
    def _soft_limit(y: np.ndarray) -> np.ndarray:
        ay = np.abs(y)
        mask = ay > _SOFT_LIMIT_KNEE
        if np.any(mask):
            excess = (ay[mask] - _SOFT_LIMIT_KNEE) / _SOFT_LIMIT_HEADROOM
            compressed = _SOFT_LIMIT_KNEE + _SOFT_LIMIT_HEADROOM * np.tanh(excess)
            out = y.copy()
            out[mask] = np.sign(y[mask]) * compressed
            return np.clip(out, -32768.0, 32767.0)
        return np.clip(y, -32768.0, 32767.0)

    def process_pcm(self, raw: bytes) -> bytes:
        if not raw:
            return raw
        if len(raw) % 2 != 0:
            raw = raw[:-1]
        if not raw:
            return b""

        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        agc_enabled = bool(getattr(config, "MIC_AGC_ENABLED", True))

        if not agc_enabled:
            gain = float(getattr(config, "MIC_INPUT_GAIN", 1.0))
            if abs(gain - 1.0) <= 1e-3:
                return raw
            return np.clip(arr * gain, -32768.0, 32767.0).astype(np.int16).tobytes()

        x = self._highpass(arr)
        raw_rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0

        min_g = float(getattr(config, "MIC_AGC_MIN_GAIN", 1.0))
        max_g = max(min_g, float(getattr(config, "MIC_AGC_MAX_GAIN", 8.0)))
        target_rms = float(getattr(config, "MIC_AGC_TARGET_RMS", 2800.0))
        noise_gate = float(getattr(config, "MIC_AGC_NOISE_GATE_RMS", 60.0))
        base_gain = float(min(min(max_g, 3.0), max(min_g, float(getattr(config, "MIC_INPUT_GAIN", 1.0)))))

        if raw_rms >= noise_gate:
            desired = min(max_g, max(min_g, target_rms / max(raw_rms, 1.0)))
            alpha = 0.35 if desired < self.gain else 0.08
            self.gain += alpha * (desired - self.gain)
        else:
            self.gain += 0.02 * (base_gain - self.gain)

        self.gain = float(min(max_g, max(min_g, self.gain)))
        y = self._soft_limit(x * self.gain)
        return y.astype(np.int16).tobytes()


class SileroVAD:
    """线程安全的 silero_vad.onnx 共享推理会话管理器（延迟加载，失败自动降级）。"""

    _lock = threading.Lock()
    _session = None
    _loaded_path: Optional[str] = None
    _failed_path: Optional[str] = None

    @classmethod
    def get_session(cls):
        if not bool(getattr(config, "SILERO_VAD_ENABLED", True)):
            return None
        model_path = str(
            getattr(
                config,
                "SILERO_VAD_MODEL_PATH",
                os.path.join(config.BASE_DIR, "models", "wakeword", "silero_vad.onnx"),
            )
        )
        if cls._session is not None and cls._loaded_path == model_path:
            return cls._session
        if cls._failed_path == model_path:
            return None

        with cls._lock:
            if cls._session is not None and cls._loaded_path == model_path:
                return cls._session
            if cls._failed_path == model_path:
                return None

            if not os.path.exists(model_path):
                logger.warning(f"⚠️ 未找到 Silero VAD 模型 ({model_path})，将自动回退至能量 VAD")
                cls._failed_path = model_path
                return None

            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 1
                sess_opts.inter_op_num_threads = 1
                session = ort.InferenceSession(
                    model_path,
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                cls._session = session
                cls._loaded_path = model_path
                logger.info(f"✅ Silero VAD 模型加载完成: {model_path}")
                return cls._session
            except Exception as exc:
                logger.warning(f"⚠️ 加载 Silero VAD 模型失败 ({exc})，将自动回退至能量 VAD")
                cls._failed_path = model_path
                return None


class SileroVADStream:
    """单条录音流独立的 Silero VAD 滑窗与隐藏状态实例。"""

    def __init__(self, sample_rate: Optional[int] = None):
        self.sample_rate = int(sample_rate or getattr(config, "SAMPLE_RATE", 16000))
        self._sr_arr = np.array(self.sample_rate, dtype=np.int64)
        self.h = np.zeros((2, 1, 64), dtype=np.float32)
        self.c = np.zeros((2, 1, 64), dtype=np.float32)
        self.buf = np.empty(0, dtype=np.float32)
        self.last_prob = 0.0

    def reset(self):
        self.h.fill(0.0)
        self.c.fill(0.0)
        self.buf = np.empty(0, dtype=np.float32)
        self.last_prob = 0.0

    def process_pcm(self, raw: bytes) -> Optional[float]:
        if not bool(getattr(config, "SILERO_VAD_ENABLED", True)):
            return None
        session = SileroVAD.get_session()
        if session is None:
            return None
        if not raw or len(raw) < 2:
            return self.last_prob

        even_len = len(raw) - (len(raw) % 2)
        samples = np.frombuffer(raw[:even_len], dtype=np.int16).astype(np.float32) / 32768.0
        if self.buf.size > 0:
            self.buf = np.concatenate((self.buf, samples))
        else:
            self.buf = samples

        if self.buf.size < _SILERO_WINDOW_SAMPLES:
            return self.last_prob

        max_prob = 0.0
        offset = 0
        total = self.buf.size
        while offset + _SILERO_WINDOW_SAMPLES <= total:
            win = self.buf[offset:offset + _SILERO_WINDOW_SAMPLES].reshape(1, _SILERO_WINDOW_SAMPLES)
            out, self.h, self.c = session.run(
                None,
                {"input": win, "sr": self._sr_arr, "h": self.h, "c": self.c},
            )
            prob = float(out[0, 0])
            if prob > max_prob:
                max_prob = prob
            offset += _SILERO_WINDOW_SAMPLES

        if offset < total:
            self.buf = self.buf[offset:].copy()
        else:
            self.buf = np.empty(0, dtype=np.float32)

        self.last_prob = max_prob
        return max_prob
