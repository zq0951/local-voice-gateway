# -*- coding: utf-8 -*-
"""小米 MiMo TTS Provider（mimo-v2.5-tts / mimo-v2.5-tts-voicedesign，限时免费）。"""

from __future__ import annotations

import base64
import json
import logging
import re
import urllib.request
from typing import Optional

import httpx

import config
from .base import TtsProvider, TtsUnavailable, ffmpeg_mp3_to_wav_bytes, register_provider

logger = logging.getLogger("LocalVoiceGateway")

MIMO_BASE_URL = "https://api.xiaomimimo.com"
MIMO_CHAT_PATH = "/v1/chat/completions"
MIMO_MODEL_BUILTIN = "mimo-v2.5-tts"
MIMO_MODEL_VOICE_DESIGN = "mimo-v2.5-tts-voicedesign"
MIMO_SAMPLE_RATE = 24000

MIMO_VOICES = [
    {"id": "冰糖", "name": "冰糖（女 · 中文默认）", "lang": "zh"},
    {"id": "茉莉", "name": "茉莉（女 · 中文）", "lang": "zh"},
    {"id": "苏打", "name": "苏打（男 · 中文）", "lang": "zh"},
    {"id": "白桦", "name": "白桦（男 · 中文）", "lang": "zh"},
    {"id": "Mia", "name": "Mia（女 · 英文）", "lang": "en"},
    {"id": "Chloe", "name": "Chloe（女 · 英文）", "lang": "en"},
    {"id": "Milo", "name": "Milo（男 · 英文）", "lang": "en"},
    {"id": "Dean", "name": "Dean（男 · 英文）", "lang": "en"},
]


def _clean_style(style: Optional[str]) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(style or ""))
    cleaned = re.sub(r"\s*\r?\n\s*", " ", cleaned).strip()
    return cleaned[:300]


class MimoTtsProvider(TtsProvider):
    id = "mimo"
    label = "小米 MiMo TTS（8款音色 + 自然语言音色设计，限时免费）"
    is_cloud = True
    supports_streaming = False
    default_sample_rate = MIMO_SAMPLE_RATE

    def _api_key(self) -> str:
        return str(getattr(config, "MIMO_API_KEY", "") or "").strip()

    def _model(self, model: Optional[str] = None) -> str:
        m = (model or getattr(config, "TTS_MIMO_MODEL", MIMO_MODEL_BUILTIN) or MIMO_MODEL_BUILTIN).strip()
        if m in (MIMO_MODEL_BUILTIN, MIMO_MODEL_VOICE_DESIGN):
            return m
        return MIMO_MODEL_BUILTIN

    def available(self) -> tuple[bool, str]:
        if not self._api_key():
            return False, "mimo_key_missing"
        return True, ""

    def list_voices(self) -> list[dict]:
        return list(MIMO_VOICES)

    def resolve_voice(self, voice: Optional[str] = None) -> str:
        v = (voice or "").strip()
        if v:
            return v[:64]
        cfg_v = str(getattr(config, "TTS_MIMO_VOICE", "冰糖") or "冰糖").strip()
        return cfg_v[:64] if cfg_v else "冰糖"

    def flavor(self, voice: Optional[str] = None, **opts) -> str:
        model = self._model(opts.get("model"))
        style = _clean_style(opts.get("style", getattr(config, "TTS_MIMO_STYLE", "")))
        return f"mimo|{model}|{self.resolve_voice(voice)}|{style}"

    def _build_payload(self, text: str, voice: Optional[str], **opts) -> dict:
        model = self._model(opts.get("model"))
        style = _clean_style(opts.get("style", getattr(config, "TTS_MIMO_STYLE", "")))
        messages: list[dict] = []
        if style:
            messages.append({"role": "user", "content": style})
        elif model == MIMO_MODEL_VOICE_DESIGN:
            messages.append({"role": "user", "content": "元气甜美的少女声音，语速自然轻快"})
        messages.append({"role": "assistant", "content": text})

        audio: dict = {"format": "wav"}
        if model != MIMO_MODEL_VOICE_DESIGN:
            audio["voice"] = self.resolve_voice(voice)

        return {
            "model": model,
            "messages": messages,
            "audio": audio,
            "stream": False,
        }

    def synthesize_wav(self, text: str, voice: Optional[str] = None, **opts) -> bytes:
        api_key = self._api_key()
        if not api_key:
            raise TtsUnavailable("mimo_key_missing", "未配置 MIMO_API_KEY")

        url = MIMO_BASE_URL.rstrip("/") + MIMO_CHAT_PATH
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "api-key": api_key,
            "Authorization": f"Bearer {api_key}",
        }
        payload = self._build_payload(text, voice, **opts)

        raw_bytes: Optional[bytes] = None
        last_exc: Optional[Exception] = None
        # 优先默认网络（尊重系统代理），若代理异常则回退直连
        has_proxy = bool(urllib.request.getproxies())
        attempts = [True, False] if has_proxy else [False]
        for trust_env in attempts:
            try:
                with httpx.Client(timeout=httpx.Timeout(30.0, connect=8.0), trust_env=trust_env) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    if resp.status_code == 401:
                        raise TtsUnavailable("api-key-invalid", "小米 MiMo API Key 无效")
                    if resp.status_code != 200:
                        raise TtsUnavailable("service-error", f"小米 MiMo HTTP {resp.status_code}")
                    raw_bytes = resp.content
                    break
            except TtsUnavailable:
                raise
            except Exception as exc:
                last_exc = exc
                continue

        if raw_bytes is None:
            raise TtsUnavailable("service-error", f"小米 MiMo 请求失败: {last_exc}")

        try:
            data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            choices = data.get("choices") or []
            audio_b64 = choices[0]["message"]["audio"]["data"]
            audio_bytes = base64.b64decode(audio_b64)
        except Exception as exc:
            raise TtsUnavailable("service-error", f"小米 MiMo 响应解析失败: {exc}") from exc

        if not audio_bytes:
            raise TtsUnavailable("empty_audio", "小米 MiMo 返回空音频")
        if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
            return audio_bytes
        return ffmpeg_mp3_to_wav_bytes(audio_bytes, sample_rate=MIMO_SAMPLE_RATE, pitch_pct=0)


register_provider(MimoTtsProvider())
