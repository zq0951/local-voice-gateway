# -*- coding: utf-8 -*-
"""豆包语音合成大模型 3.0 Provider：HTTP 单向流式 (JSONL)，原生 PCM 真·流式，首包约 0.5s。

端点: POST https://voice.cn-beijing.volces.com/api/v3/text-to-speech/{voice_id}/streaming
鉴权: X-Api-Key（豆包语音控制台专用 Key）。仅支持 3.0 音色（multi_*_v3_uranus_bigtts 等），不支持 2.0/1.0 音色。
"""

from __future__ import annotations

import base64
import json
import logging
import urllib.parse
import uuid
from typing import Callable, Iterable, Optional

import httpx

import config
from .base import TtsProvider, TtsUnavailable, pcm_to_wav_bytes, register_provider

logger = logging.getLogger("LocalVoiceGateway")

DOUBAO3_BASE = "https://voice.cn-beijing.volces.com/api/v3/text-to-speech"
DOUBAO3_SAMPLE_RATE = 24000
DOUBAO3_MODEL_ID = "doubao-seed-tts-3.0"
DOUBAO3_FRAME_BYTES = 9600  # 200ms @ 24kHz 16-bit mono

DOUBAO3_VOICES = [
    {"id": "multi_female_tuanzi_v3_uranus_bigtts", "name": "团子 3.0（女 · 可爱日常，默认）", "lang": "multi"},
    {"id": "multi_female_wenrouxiaoya_v3_uranus_bigtts", "name": "温柔小雅 3.0（女 · 温柔）", "lang": "multi"},
    {"id": "multi_female_zhixingnv_v3_uranus_bigtts", "name": "知性女声 3.0", "lang": "multi"},
    {"id": "multi_female_wenroushunv_v3_uranus_bigtts", "name": "温柔淑女 3.0", "lang": "multi"},
    {"id": "multi_female_xinlingjitang_v3_uranus_bigtts", "name": "心灵鸡汤 3.0（女 · 治愈）", "lang": "multi"},
    {"id": "multi_male_m191_v3_uranus_bigtts", "name": "云舟 3.0（男 · 沉稳）", "lang": "multi"},
    {"id": "multi_male_taocheng_v3_uranus_bigtts", "name": "小天 3.0（男 · 阳光）", "lang": "multi"},
]

_ERR_CODE = {400: "text-rejected", 401: "api-key-invalid", 402: "quota-exceeded", 403: "forbidden",
             408: "timeout", 429: "rate-limited", 503: "rate-limited", 504: "timeout"}


def _err_message(body: bytes) -> str:
    try:
        o = json.loads(body[:4096].decode("utf-8", errors="ignore"))
        return str((o.get("error") or {}).get("message") or "")[:160]
    except Exception:
        return ""


class Doubao3TtsProvider(TtsProvider):
    id = "doubao3"
    label = "豆包语音 3.0（HTTP 流式 PCM，首包约 0.5s）"
    is_cloud = True
    supports_streaming = True
    default_sample_rate = DOUBAO3_SAMPLE_RATE

    def _api_key(self) -> str:
        return str(getattr(config, "DOUBAO_API_KEY", "") or "").strip()

    def available(self) -> tuple[bool, str]:
        return (True, "") if self._api_key() else (False, "doubao_key_missing")

    def list_voices(self) -> list[dict]:
        return list(DOUBAO3_VOICES)

    def resolve_voice(self, voice: Optional[str] = None) -> str:
        v = (voice or "").strip()
        if v and "_v3_" in v or v.startswith("S_"):
            return v[:100]
        cfg_v = str(getattr(config, "TTS_DOUBAO3_VOICE", "") or "").strip()
        return cfg_v or DOUBAO3_VOICES[0]["id"]

    def _settings(self, **opts) -> dict:
        speed = float(opts.get("speed", getattr(config, "TTS_DOUBAO3_SPEED", 1.0)))
        pitch = int(opts.get("pitch", getattr(config, "TTS_DOUBAO3_PITCH", 0)))
        fast = bool(getattr(config, "TTS_DOUBAO3_FAST", True))
        return {
            "speed": max(0.5, min(2.0, speed)),
            "pitch": max(-12, min(12, pitch)),
            "fidelity_boost": not fast,
        }

    def flavor(self, voice: Optional[str] = None, **opts) -> str:
        s = self._settings(**opts)
        return f"doubao3|{self.resolve_voice(voice)}|{s['speed']}|{s['pitch']}|{int(s['fidelity_boost'])}"

    def stream_pcm(
        self,
        text: str,
        voice: Optional[str] = None,
        check_valid: Optional[Callable[[], bool]] = None,
        **opts,
    ) -> tuple[int, Iterable[bytes]]:
        key = self._api_key()
        if not key:
            raise TtsUnavailable("doubao_key_missing", "未配置 DOUBAO_API_KEY")

        vid = self.resolve_voice(voice)
        url = f"{DOUBAO3_BASE}/{urllib.parse.quote(vid, safe='')}/streaming"
        body = {
            "text": text,
            "model_id": DOUBAO3_MODEL_ID,
            "output_format": {"format": "pcm", "sample_rate": DOUBAO3_SAMPLE_RATE},
            "voice_settings": self._settings(**opts),
            "enable_markdown_filter": True,
        }
        headers = {"X-Api-Key": key, "Content-Type": "application/json", "X-Request-Id": str(uuid.uuid4())}

        def _iter() -> Iterable[bytes]:
            pending = bytearray()
            try:
                with httpx.Client(timeout=httpx.Timeout(45.0, connect=8.0), trust_env=False) as client:
                    with client.stream("POST", url, headers=headers, json=body) as resp:
                        if resp.status_code != 200:
                            raw = resp.read()
                            code = _ERR_CODE.get(resp.status_code, "service-error")
                            raise TtsUnavailable(code, f"豆包3.0 HTTP {resp.status_code}: {_err_message(raw)}")
                        for line in resp.iter_lines():
                            if check_valid and not check_valid():
                                return
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                ev = json.loads(line)
                            except Exception:
                                continue
                            kind = ev.get("event")
                            if kind == "audio" and ev.get("audio"):
                                pending.extend(base64.b64decode(ev["audio"]))
                                while len(pending) >= DOUBAO3_FRAME_BYTES:
                                    yield bytes(pending[:DOUBAO3_FRAME_BYTES])
                                    del pending[:DOUBAO3_FRAME_BYTES]
                            elif kind == "error":
                                e = ev.get("error") or {}
                                raise TtsUnavailable("service-error", f"豆包3.0 错误: {str(e.get('message'))[:160]}")
                            elif kind == "final":
                                break
                whole = len(pending) - (len(pending) % 2)
                if whole > 0 and not (check_valid and not check_valid()):
                    yield bytes(pending[:whole])
            except TtsUnavailable:
                raise
            except httpx.TimeoutException as exc:
                raise TtsUnavailable("timeout", f"豆包3.0 超时: {exc}") from exc
            except httpx.HTTPError as exc:
                raise TtsUnavailable("service-error", f"豆包3.0 请求异常: {type(exc).__name__}") from exc

        return DOUBAO3_SAMPLE_RATE, _iter()

    def synthesize_wav(self, text: str, voice: Optional[str] = None, **opts) -> bytes:
        sr, frames = self.stream_pcm(text, voice=voice, **opts)
        buf = bytearray()
        for f in frames:
            buf.extend(f)
        if not buf:
            raise TtsUnavailable("empty_audio", "豆包3.0 返回空音频")
        return pcm_to_wav_bytes(bytes(buf), sample_rate=sr, channels=1)


register_provider(Doubao3TtsProvider())
