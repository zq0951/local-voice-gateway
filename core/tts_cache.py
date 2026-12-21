# -*- coding: utf-8 -*-
"""原子磁盘音频缓存：按 (文本, provider, flavor) 哈希存储完整 WAV，支持 LRU 淘汰与孤儿清理。"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import config

logger = logging.getLogger("LocalVoiceGateway")

TEMP_SUFFIX = ".part"
_cache_lock = threading.Lock()


def default_cache_dir() -> Path:
    custom = getattr(config, "TTS_CACHE_DIR", "")
    if custom:
        return Path(custom)
    return Path(config.BASE_DIR) / "models" / "tts_cache"


def make_cache_key(text: str, provider_id: str, flavor: str) -> str:
    """计算缓存键（只包含影响音频内容的字段，严禁传入 API Key）。"""
    raw = f"{text}\n{provider_id}\n{flavor}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:24]


def is_valid_wav_bytes(data: bytes) -> bool:
    """校验 WAV 内存字节完整性：非空、具备 RIFF/WAVE 头且长度不小于头声明值。"""
    if not data or len(data) < 44:
        return False
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return False
    declared_size = int.from_bytes(data[4:8], "little") + 8
    return len(data) >= declared_size


def is_valid_wav_file(path: Path) -> bool:
    """校验磁盘 WAV 文件非空且 RIFF 头长度自洽，防止半截损坏文件命中缓存。"""
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size < 44:
            return False
        with path.open("rb") as f:
            header = f.read(12)
    except OSError:
        return False
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        return False
    declared_size = int.from_bytes(header[4:8], "little") + 8
    return size >= declared_size


def _atomic_replace_with_retry(src: Path, dst: Path, retries: int = 5) -> None:
    """Windows 下若目标文件正被占用/杀软扫描会抛 PermissionError (WinError 5/32)，做短退避重试。"""
    delay = 0.02
    for attempt in range(retries):
        try:
            os.replace(str(src), str(dst))
            return
        except PermissionError:
            if attempt >= retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.2)
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            if winerr in (5, 32) and attempt < retries - 1:
                time.sleep(delay)
                delay = min(delay * 2, 0.2)
                continue
            raise


def sweep_orphan_parts(cache_dir: Optional[Path] = None) -> int:
    """清扫缓存目录内残留的 *.part 孤儿临时文件，返回清理数量。"""
    target_dir = cache_dir or default_cache_dir()
    if not target_dir.is_dir():
        return 0
    removed = 0
    for item in target_dir.glob(f"*{TEMP_SUFFIX}"):
        try:
            item.unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return removed


def get_cached_wav(key: str, cache_dir: Optional[Path] = None) -> Optional[bytes]:
    """命中完整缓存时刷新 mtime（近似 LRU）并返回 WAV 字节；损坏文件直接清理。"""
    target_dir = cache_dir or default_cache_dir()
    target_path = target_dir / f"{key}.wav"
    if not target_path.exists():
        return None
    if not is_valid_wav_file(target_path):
        logger.warning(f"🧹 [TTS 缓存]: 检测到截断/损坏缓存文件，已自动清除: {target_path.name}")
        try:
            target_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    try:
        data = target_path.read_bytes()
        if not is_valid_wav_bytes(data):
            target_path.unlink(missing_ok=True)
            return None
        try:
            os.utime(target_path, None)
        except OSError:
            pass
        return data
    except OSError:
        return None


def prune_cache(
    cache_dir: Optional[Path] = None,
    max_bytes: Optional[int] = None,
    max_files: Optional[int] = None,
) -> int:
    """按总量上限与条数上限淘汰最旧（mtime 最小）的缓存文件。"""
    target_dir = cache_dir or default_cache_dir()
    if not target_dir.is_dir():
        return 0
    if max_bytes is None:
        max_bytes = int(float(getattr(config, "TTS_CACHE_MAX_MB", 50)) * 1024 * 1024)
    if max_files is None:
        max_files = int(getattr(config, "TTS_CACHE_MAX_FILES", 300))

    entries: list[tuple[float, int, Path]] = []
    for path in target_dir.glob("*.wav"):
        try:
            st = path.stat()
            entries.append((st.st_mtime, st.st_size, path))
        except OSError:
            continue

    entries.sort(key=lambda item: item[0])
    total_bytes = sum(item[1] for item in entries)
    total_files = len(entries)
    removed = 0

    for _mtime, size, path in entries:
        if total_bytes <= max_bytes and total_files <= max_files:
            break
        try:
            path.unlink(missing_ok=True)
            total_bytes -= size
            total_files -= 1
            removed += 1
        except OSError:
            continue
    return removed


def put_cached_wav(
    key: str,
    wav_bytes: bytes,
    cache_dir: Optional[Path] = None,
    max_bytes: Optional[int] = None,
    max_files: Optional[int] = None,
) -> Optional[Path]:
    """原子落盘 WAV 字节：先写 *.part，校验无误后 os.replace，最后触发 LRU 淘汰。"""
    if not is_valid_wav_bytes(wav_bytes):
        logger.warning(f"⚠️ [TTS 缓存]: 拒绝写入无效或空 WAV 数据 (key={key})")
        return None

    target_dir = cache_dir or default_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / f"{key}.wav"
    temp_path = target_dir / f"{key}.{uuid.uuid4().hex[:12]}{TEMP_SUFFIX}"

    with _cache_lock:
        try:
            temp_path.write_bytes(wav_bytes)
            if not is_valid_wav_file(temp_path):
                return None
            _atomic_replace_with_retry(temp_path, final_path)
            prune_cache(target_dir, max_bytes=max_bytes, max_files=max_files)
            return final_path
        except Exception as exc:
            logger.warning(f"⚠️ [TTS 缓存落盘异常]: {exc}")
            return None
        finally:
            try:
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def clear_cache(cache_dir: Optional[Path] = None) -> int:
    """清空全部缓存音频与临时文件，返回删除文件数。"""
    target_dir = cache_dir or default_cache_dir()
    if not target_dir.is_dir():
        return 0
    removed = 0
    with _cache_lock:
        for pattern in ("*.wav", f"*{TEMP_SUFFIX}"):
            for path in target_dir.glob(pattern):
                try:
                    path.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    continue
    return removed


def cache_stats(cache_dir: Optional[Path] = None) -> dict:
    """返回缓存文件数、总字节与目录路径。"""
    target_dir = cache_dir or default_cache_dir()
    if not target_dir.is_dir():
        return {"files": 0, "bytes": 0, "dir": str(target_dir)}
    files = 0
    total_bytes = 0
    for path in target_dir.glob("*.wav"):
        try:
            st = path.stat()
            files += 1
            total_bytes += st.st_size
        except OSError:
            continue
    return {"files": files, "bytes": total_bytes, "dir": str(target_dir)}
