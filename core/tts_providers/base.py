# -*- coding: utf-8 -*-
"""TTS Provider 抽象基类、全局注册表与共享音频编解码工具。"""

from __future__ import annotations

import io
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from typing import Callable, Iterable, Optional

logger = logging.getLogger("LocalVoiceGateway")


class TtsUnavailable(RuntimeError):
    """后端当前不可用（缺 Key / 缺依赖 / 余额不足 / 网络失败等）。"""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


def pcm_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1) -> bytes:
    """将 16-bit signed little-endian PCM 包装为标准 WAV 字节流。"""
    if not pcm_bytes:
        return b""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def find_ffmpeg() -> Optional[str]:
    """查找本机 ffmpeg 可执行文件。"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ffmpeg_mp3_to_wav_bytes(
    mp3_bytes: bytes,
    sample_rate: int = 24000,
    pitch_pct: int = 0,
    timeout_s: float = 30.0,
) -> bytes:
    """使用 ffmpeg 将 MP3 转为 24kHz 单声道 16-bit WAV；pitch_pct > 0 时执行保时长升调。"""
    if not mp3_bytes:
        raise TtsUnavailable("empty_audio", "音频字节为空")

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise TtsUnavailable("ffmpeg_missing", "未检测到 ffmpeg，无法解码 MP3 音频")

    pitch_clamped = max(-30, min(50, int(pitch_pct or 0)))
    tmp_dir = PathTempDir("lvg-tts-")
    try:
        src_path = os.path.join(tmp_dir.path, "in.mp3")
        dst_path = os.path.join(tmp_dir.path, "out.wav")
        with open(src_path, "wb") as f:
            f.write(mp3_bytes)

        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", src_path]
        if pitch_clamped != 0:
            factor = 1.0 + pitch_clamped / 100.0
            filter_chain = (
                f"aresample={sample_rate},"
                f"asetrate={sample_rate}*{factor:.4f},"
                f"aresample={sample_rate},"
                f"atempo={1.0 / factor:.6f}"
            )
            cmd.extend(["-af", filter_chain])
        cmd.extend(["-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", dst_path])

        kwargs: dict = {"check": True, "timeout": timeout_s, "capture_output": True}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        subprocess.run(cmd, **kwargs)
        with open(dst_path, "rb") as f:
            wav_bytes = f.read()
        if len(wav_bytes) < 44:
            raise TtsUnavailable("ffmpeg_empty", "ffmpeg 转码产出无效 WAV")
        return wav_bytes
    except TtsUnavailable:
        raise
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode("utf-8", errors="ignore").strip()
        raise TtsUnavailable("ffmpeg_failed", f"ffmpeg 转码失败: {err[:120]}") from exc
    except Exception as exc:
        raise TtsUnavailable("ffmpeg_failed", f"ffmpeg 转码异常: {exc}") from exc
    finally:
        tmp_dir.cleanup()


class PathTempDir:
    """轻量临时目录上下文封装。"""

    def __init__(self, prefix: str = "lvg-") -> None:
        self.path = tempfile.mkdtemp(prefix=prefix)

    def cleanup(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


class TtsProvider:
    """TTS 后端基类。"""

    id: str = ""
    label: str = ""
    is_cloud: bool = True
    supports_streaming: bool = False
    default_sample_rate: int = 24000

    def available(self) -> tuple[bool, str]:
        """返回 (是否可用, 不可用原因码；可用时为空串)。不得联网或阻塞。"""
        return True, ""

    def list_voices(self) -> list[dict]:
        return []

    def resolve_voice(self, voice: Optional[str] = None) -> str:
        return (voice or "").strip()

    def flavor(self, voice: Optional[str] = None, **opts) -> str:
        """进入磁盘缓存键的稳定参数串（严禁包含 API Key）。"""
        return f"{self.id}|{self.resolve_voice(voice)}"

    def synthesize_wav(self, text: str, voice: Optional[str] = None, **opts) -> bytes:
        """合成完整文本并返回标准单声道 16-bit WAV 字节流。"""
        raise NotImplementedError

    def stream_pcm(
        self,
        text: str,
        voice: Optional[str] = None,
        check_valid: Optional[Callable[[], bool]] = None,
        **opts,
    ) -> tuple[int, Iterable[bytes]]:
        """流式合成接口：返回 (sample_rate, 16-bit mono PCM 帧迭代器)。"""
        raise NotImplementedError


_PROVIDERS: dict[str, TtsProvider] = {}


def register_provider(provider: TtsProvider) -> TtsProvider:
    if not provider.id:
        raise ValueError("TtsProvider.id 不能为空")
    _PROVIDERS[provider.id] = provider
    return provider


def get_provider(provider_id: str) -> Optional[TtsProvider]:
    return _PROVIDERS.get((provider_id or "").strip().lower())


def list_providers() -> list[dict]:
    items: list[dict] = []
    for p in _PROVIDERS.values():
        ok, reason = p.available()
        items.append(
            {
                "id": p.id,
                "label": p.label,
                "is_cloud": p.is_cloud,
                "supports_streaming": p.supports_streaming,
                "available": ok,
                "unavailable_reason": reason,
                "voices": p.list_voices(),
            }
        )
    return items


def resolve_chain(requested_provider: Optional[str], fallback_order: Iterable[str]) -> list[TtsProvider]:
    """根据指定后端与回退顺序，产出待尝试的 Provider 列表。"""
    order = [pid.strip().lower() for pid in fallback_order if pid and pid.strip()]
    req = (requested_provider or "").strip().lower()

    chain: list[TtsProvider] = []
    seen: set[str] = set()

    if req and req != "auto":
        primary = get_provider(req)
        if primary is None:
            raise TtsUnavailable("unknown_provider", f"未知的 TTS 后端: {req}")
        chain.append(primary)
        seen.add(primary.id)

    for pid in order:
        if pid in seen:
            continue
        p = get_provider(pid)
        if p is None:
            continue
        ok, _ = p.available()
        if ok:
            chain.append(p)
            seen.add(p.id)

    return chain
