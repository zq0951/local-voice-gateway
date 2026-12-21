# -*- coding: utf-8 -*-
"""火山引擎豆包语音合成 2.0 Provider（seed-tts-2.0 SSE 单向流 + ffmpeg 保时长升调）。"""

from __future__ import annotations

import base64
import json
import logging
import uuid
from typing import Optional

import httpx

import config
from .base import TtsProvider, TtsUnavailable, ffmpeg_mp3_to_wav_bytes, register_provider

logger = logging.getLogger("LocalVoiceGateway")

DOUBAO_ENDPOINT = "https://openspeech.bytedance.com/api/v3/tts/unidirectional/sse"
DOUBAO_RESOURCE_ID = "seed-tts-2.0"
DOUBAO_SAMPLE_RATE = 24000

DOUBAO_VOICES = [
    {"id": "zh_female_peiqi_uranus_bigtts", "name": "佩奇猪（儿童甜美 · 推荐）", "lang": "zh"},
    {"id": "zh_female_xiaoxue_uranus_bigtts", "name": "儿童绘本（女 · 温柔）", "lang": "zh"},
    {"id": "zh_male_tiancaitongsheng_uranus_bigtts", "name": "天才童声（男 · 活泼）", "lang": "zh"},
    {"id": "zh_female_yingtaowanzi_uranus_bigtts", "name": "樱桃丸子（女 · 元气）", "lang": "zh"},
    {"id": "zh_female_vv_uranus_bigtts", "name": "Vivi（通用女声）", "lang": "zh"},
    {"id": "zh_female_sophie_uranus_bigtts", "name": "魅力苏菲（女 · 知性）", "lang": "zh"},
]


def _clamp_pitch(pitch) -> int:
    try:
        return max(0, min(30, int(pitch)))
    except (TypeError, ValueError):
        return 15


def parse_doubao_sse_mp3(raw_payload: bytes) -> bytes:
    """解析豆包 2.0 SSE 文本载荷，拼接逐片 base64 MP3。"""
    chunks: list[bytes] = []
    for line in raw_payload.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("event:"):
            continue
        raw = line[5:].strip() if line.startswith("data:") else line
        try:
            frame = json.loads(raw)
        except Exception:
            continue
        if not isinstance(frame, dict):
            continue
        candidate = frame.get("data")
        if isinstance(candidate, str) and candidate:
            try:
                chunks.append(base64.b64decode(candidate))
            except Exception:
                continue
            continue
        code = frame.get("code")
        if code not in (None, 0, 20000000):
            msg = str(frame.get("message") or "").strip()[:160]
            raise TtsUnavailable("service-error", f"豆包返回错误 {code}: {msg}")
    return b"".join(chunks)


class DoubaoTtsProvider(TtsProvider):
    id = "doubao"
    label = "豆包语音 2.0（seed-tts-2.0，默认佩奇猪 + 本地升调）"
    is_cloud = True
    supports_streaming = False
    default_sample_rate = DOUBAO_SAMPLE_RATE

    def _api_key(self) -> str:
        return str(getattr(config, "DOUBAO_API_KEY", "") or "").strip()

    def _resource_id(self, resource_override: Optional[str] = None) -> str:
        val = (resource_override or getattr(config, "TTS_DOUBAO_RESOURCE_ID", DOUBAO_RESOURCE_ID) or DOUBAO_RESOURCE_ID)
        return str(val).strip() or DOUBAO_RESOURCE_ID

    def _pitch(self, pitch_override=None) -> int:
        val = pitch_override if pitch_override is not None else getattr(config, "TTS_DOUBAO_PITCH", 15)
        return _clamp_pitch(val)

    def available(self) -> tuple[bool, str]:
        if not self._api_key():
            return False, "doubao_key_missing"
        return True, ""

    def list_voices(self) -> list[dict]:
        return list(DOUBAO_VOICES)

    def resolve_voice(self, voice: Optional[str] = None) -> str:
        v = (voice or "").strip()
        if v:
            return v[:80]
        cfg_v = str(getattr(config, "TTS_DOUBAO_SPEAKER", "zh_female_peiqi_uranus_bigtts") or "").strip()
        return cfg_v or "zh_female_peiqi_uranus_bigtts"

    def flavor(self, voice: Optional[str] = None, **opts) -> str:
        pitch = self._pitch(opts.get("pitch"))
        res_id = self._resource_id(opts.get("resource_id"))
        return f"doubao|{res_id}|{self.resolve_voice(voice)}|{pitch}"

    def synthesize_wav(self, text: str, voice: Optional[str] = None, **opts) -> bytes:
        api_key = self._api_key()
        if not api_key:
            raise TtsUnavailable("doubao_key_missing", "未配置 DOUBAO_API_KEY")

        speaker = self.resolve_voice(voice)
        resource_id = self._resource_id(opts.get("resource_id"))
        pitch = self._pitch(opts.get("pitch"))
        body = {
            "user": {"uid": "local-voice-gateway"},
            "req_params": {
                "text": text,
                "speaker": speaker,
                "audio_params": {"format": "mp3", "sample_rate": DOUBAO_SAMPLE_RATE},
            },
        }
        headers = {
            "Content-Type": "application/json",
            "X-Api-Key": api_key,
            "X-Api-Resource-Id": resource_id,
            "X-Api-Request-Id": str(uuid.uuid4()),
        }

        try:
            with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0), trust_env=False) as client:
                resp = client.post(DOUBAO_ENDPOINT, headers=headers, json=body)
                if resp.status_code == 401:
                    raise TtsUnavailable("api-key-invalid", "豆包 API Key 无效")
                if resp.status_code != 200:
                    raise TtsUnavailable("service-error", f"豆包 TTS HTTP {resp.status_code}")
                raw_payload = resp.content
        except TtsUnavailable:
            raise
        except httpx.TimeoutException as exc:
            raise TtsUnavailable("timeout", f"豆包 TTS 超时: {exc}") from exc
        except Exception as exc:
            raise TtsUnavailable("service-error", f"豆包 TTS 请求异常: {type(exc).__name__}") from exc

        mp3_bytes = parse_doubao_sse_mp3(raw_payload)
        if not mp3_bytes:
            raise TtsUnavailable("empty_audio", "豆包 TTS 返回空音频")

        return ffmpeg_mp3_to_wav_bytes(mp3_bytes, sample_rate=DOUBAO_SAMPLE_RATE, pitch_pct=pitch)


register_provider(DoubaoTtsProvider())
