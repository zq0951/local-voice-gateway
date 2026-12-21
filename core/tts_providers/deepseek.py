# -*- coding: utf-8 -*-
"""DeepSeek 官方 TTS Provider：支持 /v1/tools/tts 真·流式 PCM 下发与整段 WAV 合成。"""

from __future__ import annotations

import json
import logging
from typing import Callable, Iterable, Optional

import httpx

import config
from .base import TtsProvider, TtsUnavailable, pcm_to_wav_bytes, register_provider

logger = logging.getLogger("LocalVoiceGateway")

DEEPSEEK_SAMPLE_RATE = 24000
DEEPSEEK_STREAM_CHUNK_BYTES = 9600  # 24000 Hz * 2 bytes * 0.2s = 200ms 偶数对齐帧

DEEPSEEK_VOICES = [
    {"id": "stella", "name": "海星 (Stella · 女声默认)", "lang": "multi"},
    {"id": "tide", "name": "暗潮 (Tide · 男声)", "lang": "multi"},
]

_STATUS_REASON = {
    400: ("text-rejected", "文本被 DeepSeek TTS 拒绝"),
    401: ("api-key-invalid", "DeepSeek API Key 无效或已过期"),
    402: ("quota-exceeded", "DeepSeek 账户余额不足"),
    404: ("service-unavailable", "DeepSeek TTS 接口地址不可用"),
    408: ("timeout", "DeepSeek TTS 请求超时"),
    413: ("text-rejected", "文本超出 DeepSeek TTS 单次长度上限"),
    429: ("rate-limited", "DeepSeek TTS 触发限流，请稍后重试"),
    503: ("rate-limited", "DeepSeek TTS 服务繁忙"),
    504: ("timeout", "DeepSeek TTS 网关超时"),
}


def _extract_error_message(raw_body: bytes) -> str:
    if not raw_body:
        return ""
    try:
        data = json.loads(raw_body[:8192].decode("utf-8", errors="ignore"))
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])[:200]
            if data.get("message"):
                return str(data["message"])[:200]
    except Exception:
        pass
    return raw_body[:200].decode("utf-8", errors="ignore").strip()


class DeepSeekTtsProvider(TtsProvider):
    id = "deepseek"
    label = "DeepSeek 官方 TTS（流式 PCM，1.5元/万计费字符）"
    is_cloud = True
    supports_streaming = True
    default_sample_rate = DEEPSEEK_SAMPLE_RATE

    def _api_key(self) -> str:
        return str(getattr(config, "DEEPSEEK_API_KEY", "") or "").strip()

    def _endpoint(self) -> str:
        base = str(getattr(config, "DEEPSEEK_TTS_BASE_URL", "https://api.deepseek.com") or "https://api.deepseek.com")
        return base.rstrip("/") + "/v1/tools/tts"

    def available(self) -> tuple[bool, str]:
        if not self._api_key():
            return False, "deepseek_key_missing"
        return True, ""

    def list_voices(self) -> list[dict]:
        return list(DEEPSEEK_VOICES)

    def resolve_voice(self, voice: Optional[str] = None) -> str:
        v = (voice or "").strip().lower()
        valid_ids = {item["id"] for item in DEEPSEEK_VOICES}
        if v in valid_ids:
            return v
        cfg_v = str(getattr(config, "TTS_DEEPSEEK_VOICE", "stella") or "stella").strip().lower()
        return cfg_v if cfg_v in valid_ids else "stella"

    def flavor(self, voice: Optional[str] = None, **opts) -> str:
        return f"deepseek|{self.resolve_voice(voice)}"

    def _raise_for_status(self, status_code: int, raw_body: bytes) -> None:
        code, default_msg = _STATUS_REASON.get(status_code, ("service-error", f"DeepSeek TTS HTTP {status_code}"))
        detail = _extract_error_message(raw_body)
        msg = f"{default_msg} (HTTP {status_code}{': ' + detail if detail else ''})"
        raise TtsUnavailable(code, msg)

    def stream_pcm(
        self,
        text: str,
        voice: Optional[str] = None,
        check_valid: Optional[Callable[[], bool]] = None,
        **opts,
    ) -> tuple[int, Iterable[bytes]]:
        api_key = self._api_key()
        if not api_key:
            raise TtsUnavailable("deepseek_key_missing", "未配置 DEEPSEEK_API_KEY")

        resolved_voice = self.resolve_voice(voice)
        endpoint = self._endpoint()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "text": text,
            "voice_id": resolved_voice,
            "format": "pcm",
            "filter_markdown": False,
        }

        def _iter_frames() -> Iterable[bytes]:
            timeout = httpx.Timeout(60.0, connect=10.0)
            try:
                with httpx.Client(timeout=timeout) as client:
                    with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
                        if resp.status_code != 200:
                            body = resp.read()
                            self._raise_for_status(resp.status_code, body)
                        ctype = (resp.headers.get("content-type") or "").lower()
                        if ctype.startswith("application/json"):
                            body = resp.read()
                            self._raise_for_status(502, body)

                        pending = bytearray()
                        for chunk in resp.iter_bytes(chunk_size=4800):
                            if check_valid and not check_valid():
                                return
                            if not chunk:
                                continue
                            pending.extend(chunk)
                            while len(pending) >= DEEPSEEK_STREAM_CHUNK_BYTES:
                                yield bytes(pending[:DEEPSEEK_STREAM_CHUNK_BYTES])
                                del pending[:DEEPSEEK_STREAM_CHUNK_BYTES]

                        if check_valid and not check_valid():
                            return
                        whole = len(pending) - (len(pending) % 2)
                        if whole > 0:
                            yield bytes(pending[:whole])
            except TtsUnavailable:
                raise
            except httpx.TimeoutException as exc:
                raise TtsUnavailable("timeout", f"DeepSeek TTS 网络超时: {exc}") from exc
            except httpx.HTTPError as exc:
                raise TtsUnavailable("service-error", f"DeepSeek TTS 请求异常: {type(exc).__name__}") from exc

        return DEEPSEEK_SAMPLE_RATE, _iter_frames()

    def synthesize_wav(self, text: str, voice: Optional[str] = None, **opts) -> bytes:
        sr, frames = self.stream_pcm(text, voice=voice, **opts)
        buf = bytearray()
        for frame in frames:
            buf.extend(frame)
        if not buf:
            raise TtsUnavailable("empty_audio", "DeepSeek TTS 返回空音频")
        if bytes(buf[:4]) == b"RIFF" and bytes(buf[8:12]) == b"WAVE":
            return bytes(buf)
        return pcm_to_wav_bytes(bytes(buf), sample_rate=sr, channels=1)


register_provider(DeepSeekTtsProvider())
