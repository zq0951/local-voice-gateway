# -*- coding: utf-8 -*-
"""TTS Providers 注册表包：按优先级导入注册所有内置后端。"""

from __future__ import annotations

from .base import (
    TtsProvider,
    TtsUnavailable,
    ffmpeg_mp3_to_wav_bytes,
    get_provider,
    list_providers,
    pcm_to_wav_bytes,
    register_provider,
    resolve_chain,
)
from . import deepseek, doubao, doubao3, edge, mimo, moss  # noqa: F401

__all__ = [
    "TtsProvider",
    "TtsUnavailable",
    "deepseek",
    "doubao",
    "doubao3",
    "edge",
    "ffmpeg_mp3_to_wav_bytes",
    "get_provider",
    "list_providers",
    "mimo",
    "moss",
    "pcm_to_wav_bytes",
    "register_provider",
    "resolve_chain",
]
