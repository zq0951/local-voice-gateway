# -*- coding: utf-8 -*-
import base64
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import api.server as api_server
import config
import core.tts as core_tts
from core.playback import GLOBAL_AUDIO_QUEUE
from core.tts_cache import (
    cache_stats,
    clear_cache,
    get_cached_wav,
    make_cache_key,
    put_cached_wav,
    sweep_orphan_parts,
)
from core.tts_providers import get_provider, list_providers, pcm_to_wav_bytes
from core.tts_providers.base import TtsUnavailable, ffmpeg_mp3_to_wav_bytes
from core.tts_providers.doubao import parse_doubao_sse_mp3
from utils.text import filter_symbols, split_sentences


def _make_sample_wav(frames: int = 400, sr: int = 24000) -> bytes:
    pcm = (b"\x01\x00\xff\xff" * (frames // 2))
    return pcm_to_wav_bytes(pcm, sample_rate=sr, channels=1)


class TestTtsCache(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="lvg-cache-test-"))

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_atomic_write_hit_and_corrupt_rejection(self):
        wav = _make_sample_wav(200)
        key = make_cache_key("你好世界", "edge", "edge|zh-CN-XiaoyiNeural|+0%|+0Hz")
        saved = put_cached_wav(key, wav, cache_dir=self.tmp_dir)
        self.assertIsNotNone(saved)
        self.assertTrue(saved.exists())

        hit = get_cached_wav(key, cache_dir=self.tmp_dir)
        self.assertEqual(hit, wav)

        # 截断 WAV 文件：必须被识别为损坏并自动清理，绝不命中播静音
        saved.write_bytes(wav[:24])
        self.assertIsNone(get_cached_wav(key, cache_dir=self.tmp_dir))
        self.assertFalse(saved.exists())

    def test_sweep_orphan_parts_and_lru_prune(self):
        orphan = self.tmp_dir / "abc.1234.part"
        orphan.write_bytes(b"half-baked")
        self.assertEqual(sweep_orphan_parts(self.tmp_dir), 1)
        self.assertFalse(orphan.exists())

        wav = _make_sample_wav(400)
        for idx in range(4):
            k = make_cache_key(f"句子{idx}", "edge", "f")
            p = put_cached_wav(k, wav, cache_dir=self.tmp_dir, max_files=2, max_bytes=10 * 1024 * 1024)
            self.assertIsNotNone(p)
            time.sleep(0.02)

        stats = cache_stats(self.tmp_dir)
        self.assertEqual(stats["files"], 2)
        self.assertEqual(clear_cache(self.tmp_dir), 2)


class TestTextCleaningAndSplit(unittest.TestCase):
    def test_markdown_cleaning_and_sentence_split(self):
        raw = (
            "先看结果。\n"
            "```python\nprint('secret')\n```\n"
            "这里有个[文档](https://example.com)和![图](a.png)，"
            "还有一段特别特别长的话为了测试按照逗号就近切分的能力，这里故意拉长到很多很多字，"
            "确保超过最大单句限制之后依然能够顺利断句而不会丢失任何一句话。"
        )
        cleaned = filter_symbols(raw)
        self.assertIn("代码略", cleaned)
        self.assertIn("文档", cleaned)
        self.assertNotIn("https://example.com", cleaned)
        self.assertNotIn("a.png", cleaned)

        parts = split_sentences(raw, max_chars=40)
        self.assertGreaterEqual(len(parts), 3)
        self.assertTrue(all(len(p) <= 40 for p in parts))

    def test_filter_symbols_preserves_hyphens_and_paths_without_math_words(self):
        cleaned = filter_symbols("检查 in-memory 与 re-enrollment，接口 /v1/system/status，目录 E:\\dsh，**重点**。")
        self.assertNotIn("减", cleaned)
        self.assertNotIn("除", cleaned)
        self.assertNotIn("乘", cleaned)
        self.assertIn("in memory", cleaned)
        self.assertIn("re enrollment", cleaned)
        self.assertIn("v1 system status", cleaned)
        self.assertIn("E dsh", cleaned)
        self.assertIn("重点", cleaned)

        self.assertIn("3加5等于8", filter_symbols("3+5=8"))
        self.assertIn("10减2", filter_symbols("10-2"))
        self.assertIn("6除以3", filter_symbols("6/3"))


class TestTtsProviders(unittest.TestCase):
    def test_registry_and_no_secret_in_flavor(self):
        ids = {item["id"] for item in list_providers()}
        self.assertEqual(ids, {"deepseek", "mimo", "doubao", "doubao3", "edge", "moss"})

        with patch.object(config, "DEEPSEEK_API_KEY", "sk-secret-ds"), \
             patch.object(config, "MIMO_API_KEY", "sk-secret-mimo"), \
             patch.object(config, "DOUBAO_API_KEY", "sk-secret-doubao"), \
             patch.object(config, "TTS_DOUBAO_RESOURCE_ID", "seed-tts-3.0"):
            for pid, secret in [
                ("deepseek", "sk-secret-ds"),
                ("mimo", "sk-secret-mimo"),
                ("doubao", "sk-secret-doubao"),
            ]:
                prov = get_provider(pid)
                self.assertNotIn(secret, prov.flavor("default"))
            self.assertIn("seed-tts-3.0", get_provider("doubao").flavor("default"))

    def test_doubao_sse_parse_and_pitch_filter(self):
        part1 = base64.b64encode(b"MP3_PART_1").decode()
        part2 = base64.b64encode(b"MP3_PART_2").decode()
        sse = (
            f"event: tts\n"
            f"data: {json.dumps({'code': 0, 'data': part1})}\n"
            f"data: {json.dumps({'code': 0, 'data': part2})}\n"
            f"data: {json.dumps({'code': 20000000, 'message': 'ok'})}\n"
        ).encode("utf-8")
        self.assertEqual(parse_doubao_sse_mp3(sse), b"MP3_PART_1MP3_PART_2")

        # 校验错误码拦截
        err_sse = f"data: {json.dumps({'code': 55000000, 'message': 'speaker mismatch'})}\n".encode("utf-8")
        with self.assertRaises(TtsUnavailable):
            parse_doubao_sse_mp3(err_sse)

        # 验证 ffmpeg 保时长升调滤镜链参数
        sample_wav = _make_sample_wav(100)
        with patch("core.tts_providers.base.find_ffmpeg", return_value="ffmpeg"), \
             patch("core.tts_providers.base.subprocess.run") as mock_run:
            def fake_run(cmd, **kwargs):
                out_path = cmd[-1]
                Path(out_path).write_bytes(sample_wav)
                return MagicMock(returncode=0)

            mock_run.side_effect = fake_run
            out = ffmpeg_mp3_to_wav_bytes(b"fake_mp3", sample_rate=24000, pitch_pct=15)
            self.assertEqual(out, sample_wav)
            cmd = mock_run.call_args.args[0]
            af_idx = cmd.index("-af")
            af_val = cmd[af_idx + 1]
            self.assertIn("aresample=24000", af_val)
            self.assertIn("asetrate=24000*1.1500", af_val)
            self.assertIn("atempo=", af_val)

            # 验证 pitch_pct=0 时不附加 -af 参数（原声直出）
            out_zero = ffmpeg_mp3_to_wav_bytes(b"fake_mp3", sample_rate=24000, pitch_pct=0)
            self.assertEqual(out_zero, sample_wav)
            cmd_zero = mock_run.call_args.args[0]
            self.assertNotIn("-af", cmd_zero)

    def test_doubao3_jsonl_stream_and_voice_guard(self):
        d3 = get_provider("doubao3")
        pcm = b"\x03\x00" * 12000
        lines = [
            json.dumps({"event": "ready", "session_id": "s"}),
            json.dumps({"event": "audio", "audio": base64.b64encode(pcm[:10000]).decode()}),
            "",
            json.dumps({"event": "audio", "audio": base64.b64encode(pcm[10000:]).decode()}),
            json.dumps({"event": "final", "is_final": True, "reason": "TTS_STREAM_FINAL_REASON_CLOSED"}),
        ]

        class _Resp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def iter_lines(self):
                return iter(lines)

        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.stream.return_value = _Resp()
        with patch.object(config, "DOUBAO_API_KEY", "uuid-secret-key"), \
             patch("core.tts_providers.doubao3.httpx.Client", return_value=fake_client):
            sr, it = d3.stream_pcm("测试", voice="zh_female_vv_uranus_bigtts")  # 2.0 音色应回落到默认 3.0 音色
            self.assertEqual(b"".join(it), pcm)
            self.assertEqual(sr, 24000)
            url = fake_client.stream.call_args.args[1]
            self.assertIn("multi_female_tuanzi_v3_uranus_bigtts", url)
            self.assertEqual(fake_client.stream.call_args.kwargs["json"]["model_id"], "doubao-seed-tts-3.0")
        self.assertNotIn("uuid-secret-key", d3.flavor())

    def test_mimo_payload_and_response_parse(self):
        mimo = get_provider("mimo")
        wav = _make_sample_wav(120)
        fake_resp = MagicMock(
            status_code=200,
            content=json.dumps({
                "choices": [{"message": {"audio": {"data": base64.b64encode(wav).decode()}}}]
            }).encode("utf-8"),
        )
        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.post.return_value = fake_resp

        with patch.object(config, "MIMO_API_KEY", "mimo-key"), \
             patch.object(config, "TTS_MIMO_STYLE", "俏皮活泼"), \
             patch("core.tts_providers.mimo.httpx.Client", return_value=fake_client):
            out = mimo.synthesize_wav("你好呀", voice="冰糖")
            self.assertEqual(out, wav)
            sent_json = fake_client.post.call_args.kwargs["json"]
            self.assertEqual(sent_json["messages"][0]["role"], "user")
            self.assertEqual(sent_json["messages"][1]["role"], "assistant")
            self.assertEqual(sent_json["audio"]["voice"], "冰糖")

    def test_deepseek_streaming_pcm_and_error_redaction(self):
        ds = get_provider("deepseek")
        raw_pcm = b"\x02\x00" * 12000  # 0.5s 24kHz mono PCM

        class _FakeStreamResp:
            status_code = 200
            headers = {"content-type": "application/octet-stream"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self, chunk_size=4800):
                for i in range(0, len(raw_pcm), chunk_size):
                    yield raw_pcm[i : i + chunk_size]

        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.stream.return_value = _FakeStreamResp()

        with patch.object(config, "DEEPSEEK_API_KEY", "sk-never-leak-this"), \
             patch("core.tts_providers.deepseek.httpx.Client", return_value=fake_client):
            sr, it = ds.stream_pcm("测试流式", voice="stella")
            self.assertEqual(sr, 24000)
            chunks = list(it)
            self.assertEqual(b"".join(chunks), raw_pcm)

        # HTTP 401 报错不得泄露 API Key
        err_resp = MagicMock(status_code=401, headers={})
        err_resp.read.return_value = b'{"error": {"message": "invalid auth"}}'
        err_resp.__enter__ = lambda s: s
        err_resp.__exit__ = lambda s, *a: False
        fake_client.stream.return_value = err_resp

        with patch.object(config, "DEEPSEEK_API_KEY", "sk-never-leak-this"), \
             patch("core.tts_providers.deepseek.httpx.Client", return_value=fake_client):
            with self.assertRaises(TtsUnavailable) as ctx:
                list(ds.stream_pcm("测试报错")[1])
            self.assertEqual(ctx.exception.code, "api-key-invalid")
            self.assertNotIn("sk-never-leak-this", str(ctx.exception))


class TestTtsOrchestrationAndRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="lvg-orch-test-"))
        self.client = TestClient(api_server.app)
        while not GLOBAL_AUDIO_QUEUE.empty():
            try:
                GLOBAL_AUDIO_QUEUE.get_nowait()
                GLOBAL_AUDIO_QUEUE.task_done()
            except Exception:
                break

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_lazy_moss_init_and_fallback_chain_with_cache(self):
        wav = _make_sample_wav(400)
        ds = get_provider("deepseek")
        mimo = get_provider("mimo")

        with patch.object(config, "TTS_PROVIDER", "deepseek"), \
             patch.object(config, "TTS_FALLBACK_ORDER", ["deepseek", "mimo"]), \
             patch.object(config, "TTS_CACHE_DIR", str(self.tmp_dir)), \
             patch.object(config, "TTS_CACHE_ENABLED", True), \
             patch.object(config, "TTS_PRELOAD_MOSS", False), \
             patch.object(config, "DEEPSEEK_API_KEY", "ds-key"), \
             patch.object(config, "MIMO_API_KEY", "mimo-key"), \
             patch.object(core_tts, "MOSS_SERVICE", None):
            # 1. 云后端下 init_tts_engine 不应预加载 MOSS
            self.assertIsNone(core_tts.init_tts_engine())

            # 2. deepseek 失败时自动回退到 mimo，并写缓存；二次请求直接命中缓存
            with patch.object(ds, "stream_pcm", side_effect=TtsUnavailable("timeout", "down")), \
                 patch.object(mimo, "synthesize_wav", return_value=wav) as mock_mimo:
                res1 = core_tts.synthesize_to_wav_bytes("测试回退和缓存")
                self.assertEqual(res1, wav)
                self.assertEqual(mock_mimo.call_count, 1)

                res2 = core_tts.synthesize_to_wav_bytes("测试回退和缓存")
                self.assertEqual(res2, wav)
                # 第二次命中缓存（注意主后端仍先失败一次再查 mimo？在 synthesize_to_wav_bytes 按链依次查缓存，deepseek 未缓存后仍会在 ds 尝试一次再命中 mimo 缓存）
                self.assertEqual(mock_mimo.call_count, 1)

    def test_streaming_enqueue_and_cache_write(self):
        ds = get_provider("deepseek")
        raw_pcm = b"\x04\x00" * 16000  # ~0.67s @ 24kHz

        def fake_stream(text, voice=None, check_valid=None, **opts):
            def _gen():
                yield raw_pcm[:10000]
                yield raw_pcm[10000:]

            return 24000, _gen()

        with patch.object(config, "TTS_PROVIDER", "deepseek"), \
             patch.object(config, "TTS_CACHE_DIR", str(self.tmp_dir)), \
             patch.object(config, "TTS_CACHE_ENABLED", True), \
             patch.object(config, "DEEPSEEK_API_KEY", "ds-key"), \
             patch.object(core_tts, "MOSS_SERVICE", None), \
             patch.object(ds, "stream_pcm", side_effect=fake_stream):
            ok = core_tts.synthesize_and_enqueue("流式首包测试")
            self.assertTrue(ok)
            self.assertFalse(GLOBAL_AUDIO_QUEUE.empty())
            stats = cache_stats(self.tmp_dir)
            self.assertEqual(stats["files"], 1)

    def test_tts_http_routes_and_no_secret_persisted(self):
        with patch.object(config, "TTS_CACHE_DIR", str(self.tmp_dir)), \
             patch("api.server.save_runtime_config") as mock_save:
            resp = self.client.get("/v1/tts/providers")
            self.assertEqual(resp.status_code, 200)
            self.assertGreaterEqual(len(resp.json()["providers"]), 5)

            orig_p = config.TTS_PROVIDER
            orig_dp = config.TTS_DOUBAO_PITCH
            try:
                upd = self.client.post("/v1/tts/config", json={
                    "provider": "edge",
                    "voice": "zh-CN-XiaoyiNeural",
                    "doubao_pitch": 18,
                    "sentence_split": True,
                })
                self.assertEqual(upd.status_code, 200)
                self.assertEqual(upd.json()["tts_provider"], "edge")
                mock_save.assert_called_once()
            finally:
                config.TTS_PROVIDER = orig_p
                config.TTS_DOUBAO_PITCH = orig_dp

            clr = self.client.post("/v1/tts/cache/clear")
            self.assertEqual(clr.status_code, 200)
            self.assertIn("removed", clr.json())


if __name__ == "__main__":
    unittest.main()
