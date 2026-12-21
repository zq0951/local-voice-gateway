# -*- coding: utf-8 -*-
"""本地 CPU 离线 MOSS-TTS-Nano Provider（兜底后端，零网络、绝对隐私）。"""

from __future__ import annotations

import io
import os
import wave
from typing import Optional

import config
from .base import TtsProvider, TtsUnavailable, register_provider


class MossTtsProvider(TtsProvider):
    id = "moss"
    label = "本地 MOSS-TTS-Nano（离线 CPU，零费用兜底）"
    is_cloud = False
    supports_streaming = False
    default_sample_rate = 24000

    def available(self) -> tuple[bool, str]:
        import core.tts as tts_core

        if tts_core.MOSS_SERVICE is not None:
            return True, ""
        # 检查本地模型目录是否存在
        candidates = [
            getattr(config, "MOSS_MODEL_DIR", ""),
            os.path.join(config.BASE_DIR, "models", "moss_tts"),
        ]
        if any(p and os.path.exists(p) for p in candidates):
            return True, ""
        return False, "moss_model_missing"

    def list_voices(self) -> list[dict]:
        return [{"id": "default", "name": "MOSS 默认声线（本地离线）", "lang": "zh"}]

    def resolve_voice(self, voice: Optional[str] = None) -> str:
        v = (voice or "").strip()
        return v or "default"

    def flavor(self, voice: Optional[str] = None, **opts) -> str:
        return f"moss|{self.resolve_voice(voice)}"

    def synthesize_wav(self, text: str, voice: Optional[str] = None, **opts) -> bytes:
        import core.tts as tts_core

        if tts_core.MOSS_SERVICE is None:
            tts_core.init_tts_engine(force=True)
        if tts_core.MOSS_SERVICE is None:
            raise TtsUnavailable("moss_unavailable", "本地 MOSS-TTS 引擎未就绪")

        synth = tts_core._moss_synthesize_pcm_bytes(
            text,
            voice=None if self.resolve_voice(voice) == "default" else voice,
            target_sample_rate=None,
            target_channels=1,
            check_task_valid=opts.get("check_valid"),
        )
        if not synth:
            raise TtsUnavailable("moss_failed", "本地 MOSS-TTS 合成失败或已取消")

        pcm_data, sr, ch, _ = synth
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_data)
        return buf.getvalue()


register_provider(MossTtsProvider())
