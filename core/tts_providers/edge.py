# -*- coding: utf-8 -*-
"""微软 Edge TTS Provider：免 Key、剔除已下线音色、显式读系统代理 + 退避重试。"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import time
import urllib.request
from typing import Optional

import config
from .base import TtsProvider, TtsUnavailable, ffmpeg_mp3_to_wav_bytes, register_provider

logger = logging.getLogger("LocalVoiceGateway")

EDGE_SAMPLE_RATE = 24000
EDGE_RETRY_TIMES = 2
EDGE_RETRY_DELAY_S = 1.2

# 已剔除 2026-09 微软下架的 10 款旧中文音色，保留实测在线可用的高质量音色
EDGE_VOICES = [
    {"id": "zh-CN-XiaoyiNeural", "name": "晓伊（女 · 活泼默认）", "lang": "zh"},
    {"id": "zh-CN-XiaoxiaoNeural", "name": "晓晓（女 · 自然）", "lang": "zh"},
    {"id": "zh-CN-YunxiNeural", "name": "云希（男 · 阳光）", "lang": "zh"},
    {"id": "zh-CN-YunjianNeural", "name": "云健（男 · 浑厚）", "lang": "zh"},
    {"id": "zh-CN-YunxiaNeural", "name": "云夏（男 · 少年）", "lang": "zh"},
    {"id": "zh-CN-YunyangNeural", "name": "云扬（男 · 播报）", "lang": "zh"},
    {"id": "zh-CN-liaoning-XiaobeiNeural", "name": "晓北（女 · 东北腔）", "lang": "zh"},
    {"id": "zh-CN-shaanxi-XiaoniNeural", "name": "晓妮（女 · 陕西腔）", "lang": "zh"},
    {"id": "zh-TW-HsiaoChenNeural", "name": "曉臻（女 · 台湾腔）", "lang": "zh-TW"},
    {"id": "zh-HK-HiuGaaiNeural", "name": "曉佳（女 · 粤语）", "lang": "yue"},
    {"id": "en-US-JennyNeural", "name": "Jenny（英文女声 · 甜美）", "lang": "en"},
    {"id": "en-US-AriaNeural", "name": "Aria（英文女声 · 自然）", "lang": "en"},
    {"id": "en-US-GuyNeural", "name": "Guy（英文男声 · 沉稳）", "lang": "en"},
]

_DEFAULT_EDGE_VOICE = "zh-CN-XiaoyiNeural"


def _resolve_proxy() -> Optional[str]:
    try:
        proxies = urllib.request.getproxies()
        return proxies.get("https") or proxies.get("http") or None
    except Exception:
        return None


def _rate_arg(rate) -> str:
    try:
        val = max(-50, min(100, int(rate)))
    except (TypeError, ValueError):
        val = 0
    return f"+{val}%" if val >= 0 else f"{val}%"


def _pitch_arg(pitch) -> str:
    try:
        val = max(-50, min(50, int(pitch)))
    except (TypeError, ValueError):
        val = 0
    return f"+{val}Hz" if val >= 0 else f"{val}Hz"


class EdgeTtsProvider(TtsProvider):
    id = "edge"
    label = "微软 Edge TTS（免 Key，自动适配代理与重试）"
    is_cloud = True
    supports_streaming = False
    default_sample_rate = EDGE_SAMPLE_RATE

    def available(self) -> tuple[bool, str]:
        # 顶层绝不 import edge_tts，只用 find_spec 探测
        try:
            ok = importlib.util.find_spec("edge_tts") is not None
        except Exception:
            ok = False
        return (True, "") if ok else (False, "edge_tts_missing")

    def list_voices(self) -> list[dict]:
        return list(EDGE_VOICES)

    def resolve_voice(self, voice: Optional[str] = None) -> str:
        v = (voice or "").strip()
        if v:
            return v[:64]
        cfg_v = str(getattr(config, "TTS_EDGE_VOICE", _DEFAULT_EDGE_VOICE) or _DEFAULT_EDGE_VOICE).strip()
        return cfg_v or _DEFAULT_EDGE_VOICE

    def flavor(self, voice: Optional[str] = None, **opts) -> str:
        rate = _rate_arg(opts.get("rate", getattr(config, "TTS_RATE", 0)))
        pitch = _pitch_arg(opts.get("pitch", getattr(config, "TTS_PITCH", 0)))
        return f"edge|{self.resolve_voice(voice)}|{rate}|{pitch}"

    def synthesize_wav(self, text: str, voice: Optional[str] = None, **opts) -> bytes:
        ok, code = self.available()
        if not ok:
            raise TtsUnavailable(code, "未安装 edge-tts 依赖")

        import edge_tts  # 惰性导入

        resolved_voice = self.resolve_voice(voice)
        rate = _rate_arg(opts.get("rate", getattr(config, "TTS_RATE", 0)))
        pitch = _pitch_arg(opts.get("pitch", getattr(config, "TTS_PITCH", 0)))
        proxy = _resolve_proxy()

        async def _collect_mp3(target_voice: str) -> bytes:
            comm = edge_tts.Communicate(
                text=text,
                voice=target_voice,
                rate=rate,
                pitch=pitch,
                proxy=proxy,
            )
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk.get("data", b""))
            return bytes(buf)

        last_exc: Optional[Exception] = None
        mp3_bytes = b""
        candidates = [resolved_voice]
        if resolved_voice != _DEFAULT_EDGE_VOICE:
            candidates.append(_DEFAULT_EDGE_VOICE)

        for target_voice in candidates:
            for attempt in range(EDGE_RETRY_TIMES):
                try:
                    mp3_bytes = asyncio.run(asyncio.wait_for(_collect_mp3(target_voice), timeout=25.0))
                    if mp3_bytes:
                        break
                    last_exc = TtsUnavailable("empty_audio", "Edge TTS 返回空音频")
                except Exception as exc:
                    last_exc = exc
                if attempt < EDGE_RETRY_TIMES - 1:
                    time.sleep(EDGE_RETRY_DELAY_S)
            if mp3_bytes:
                break

        if not mp3_bytes:
            raise TtsUnavailable("edge_failed", f"Edge TTS 合成失败: {last_exc}")

        return ffmpeg_mp3_to_wav_bytes(mp3_bytes, sample_rate=EDGE_SAMPLE_RATE, pitch_pct=0)


register_provider(EdgeTtsProvider())
