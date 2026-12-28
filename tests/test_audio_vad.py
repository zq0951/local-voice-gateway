import os
import sys
import unittest
import wave
from unittest.mock import patch

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from core.audio_processor import MicAudioProcessor, SileroVADStream


def _pcm_rms(raw: bytes) -> float:
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0


class TestMicAudioProcessor(unittest.TestCase):
    def test_highpass_suppresses_dc_and_low_freq_hum(self):
        proc = MicAudioProcessor(sample_rate=16000)
        # 纯直流偏置 + 20Hz 低频嗡嗡声
        t = np.arange(16000, dtype=np.float32) / 16000.0
        sig = np.clip(1200.0 + 800.0 * np.sin(2.0 * np.pi * 20.0 * t), -32768, 32767).astype(np.int16)
        raw_in = sig.tobytes()

        with patch.object(config, "MIC_AGC_ENABLED", True), \
             patch.object(config, "MIC_INPUT_GAIN", 1.0), \
             patch.object(config, "MIC_AGC_MIN_GAIN", 1.0), \
             patch.object(config, "MIC_AGC_MAX_GAIN", 1.0):
            # 分帧处理，避开首帧缓冲收敛阶段
            outs = []
            for i in range(0, len(raw_in), 960):
                outs.append(proc.process_pcm(raw_in[i:i + 960]))
            tail = b"".join(outs[5:])
        self.assertLess(_pcm_rms(tail), _pcm_rms(sig[2400:].tobytes()) * 0.45)

    def test_agc_boosts_far_field_and_keeps_quiet_noise_down(self):
        rng = np.random.default_rng(42)
        with patch.object(config, "MIC_AGC_ENABLED", True), \
             patch.object(config, "MIC_INPUT_GAIN", 2.0), \
             patch.object(config, "MIC_AGC_TARGET_RMS", 2800.0), \
             patch.object(config, "MIC_AGC_MIN_GAIN", 1.0), \
             patch.object(config, "MIC_AGC_MAX_GAIN", 8.0), \
             patch.object(config, "MIC_AGC_NOISE_GATE_RMS", 60.0):
            # 1) 远场小信号（RMS ~120 @ 500Hz）应被拉升
            proc_speech = MicAudioProcessor(sample_rate=16000)
            t = np.arange(480, dtype=np.float32) / 16000.0
            quiet_speech = (170.0 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.int16).tobytes()
            last_out = b""
            for _ in range(40):
                last_out = proc_speech.process_pcm(quiet_speech)
            self.assertGreater(_pcm_rms(last_out), _pcm_rms(quiet_speech) * 4.0)
            self.assertLessEqual(proc_speech.gain, 8.0 + 1e-6)

            # 2) 纯静音底噪（RMS ~20）不应被拉爆到 max_gain
            proc_noise = MicAudioProcessor(sample_rate=16000)
            noise = rng.normal(0.0, 20.0, 480).astype(np.int16).tobytes()
            for _ in range(40):
                last_noise = proc_noise.process_pcm(noise)
            self.assertLess(proc_noise.gain, 3.0)
            self.assertLess(_pcm_rms(last_noise), 120.0)

    def test_agc_soft_limits_near_field_without_overflow(self):
        with patch.object(config, "MIC_AGC_ENABLED", True), \
             patch.object(config, "MIC_INPUT_GAIN", 3.0), \
             patch.object(config, "MIC_AGC_TARGET_RMS", 2800.0), \
             patch.object(config, "MIC_AGC_MIN_GAIN", 1.0), \
             patch.object(config, "MIC_AGC_MAX_GAIN", 8.0):
            proc = MicAudioProcessor(sample_rate=16000)
            t = np.arange(480, dtype=np.float32) / 16000.0
            loud = (28000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
            out_raw = proc.process_pcm(loud.tobytes())
            out = np.frombuffer(out_raw, dtype=np.int16)
            self.assertEqual(out.shape, loud.shape)
            # 验证没有发生 int16 符号溢出反转（正半周仍 >= 0，负半周仍 <= 0）
            pos_idx = loud > 15000
            neg_idx = loud < -15000
            self.assertTrue(np.all(out[pos_idx] > 0))
            self.assertTrue(np.all(out[neg_idx] < 0))
            self.assertLess(proc.gain, 3.0)

    def test_linear_fallback_when_agc_disabled(self):
        with patch.object(config, "MIC_AGC_ENABLED", False), \
             patch.object(config, "MIC_INPUT_GAIN", 2.0):
            proc = MicAudioProcessor(sample_rate=16000)
            inp = np.array([100, -200, 1000, -20000], dtype=np.int16)
            out = np.frombuffer(proc.process_pcm(inp.tobytes()), dtype=np.int16)
            np.testing.assert_array_equal(out, np.array([200, -400, 2000, -32768], dtype=np.int16))


class TestSileroVADStream(unittest.TestCase):
    def test_silence_and_white_noise_stay_low(self):
        vad = SileroVADStream(sample_rate=16000)
        rng = np.random.default_rng(7)
        silence = np.zeros(1280, dtype=np.int16).tobytes()
        p_sil = vad.process_pcm(silence)
        self.assertIsNotNone(p_sil)
        self.assertLess(p_sil, 0.3)

        vad.reset()
        probs = []
        for _ in range(10):
            noise = rng.normal(0.0, 200.0, 1280).astype(np.int16).tobytes()
            probs.append(vad.process_pcm(noise))
        self.assertLess(max(probs), 0.45)

    def test_real_speech_sample_hits_high_probability(self):
        profiles_root = os.path.join(BASE_DIR, "models", "voice_profiles")
        sample_path = None
        if os.path.isdir(profiles_root):
            for entry in sorted(os.listdir(profiles_root)):
                if entry.startswith("_backup_"):
                    continue
                profile_dir = os.path.join(profiles_root, entry)
                if not os.path.isdir(profile_dir):
                    continue
                wavs = sorted(f for f in os.listdir(profile_dir) if f.endswith(".wav"))
                if wavs:
                    sample_path = os.path.join(profile_dir, wavs[0])
                    break
        if not sample_path:
            self.skipTest("no voice profile wav found")

        vad = SileroVADStream(sample_rate=16000)
        with wave.open(sample_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        chunk = 1280 * 2
        probs = [vad.process_pcm(raw[i:i + chunk]) for i in range(0, len(raw) - chunk + 1, chunk)]
        self.assertGreater(max(probs), 0.5)


class TestBugfixRegressions(unittest.TestCase):
    def test_enrollment_expired_session_no_deadlock(self):
        import threading
        import time
        from core.enrollment import VOICEPRINT_MANAGER, EnrollmentSession

        old_sid = "expired_test_01"
        old_session = EnrollmentSession(old_sid, "tmp_old_speaker", total_steps=3)
        old_session.created_at = time.time() - 900.0
        VOICEPRINT_MANAGER.sessions[old_sid] = old_session
        old_temp_dir = old_session.temp_dir
        self.assertTrue(os.path.exists(old_temp_dir))

        result_holder = {}
        err_holder = {}

        def _run():
            try:
                res = VOICEPRINT_MANAGER.start_session("tmp_new_speaker", total_steps=3)
                result_holder["res"] = res
            except Exception as exc:
                err_holder["err"] = exc

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        th.join(timeout=2.0)
        self.assertFalse(th.is_alive(), "start_session deadlocked while cleaning expired session")
        self.assertNotIn("err", err_holder)
        new_sid = result_holder["res"]["session_id"]
        try:
            self.assertNotIn(old_sid, VOICEPRINT_MANAGER.sessions)
            self.assertFalse(os.path.exists(old_temp_dir))
        finally:
            VOICEPRINT_MANAGER.abort_session(new_sid)

    def test_enrollment_record_step_passes_timeout(self):
        from core.enrollment import VOICEPRINT_MANAGER

        info = VOICEPRINT_MANAGER.start_session("tmp_timeout_speaker", total_steps=3)
        sid = info["session_id"]
        try:
            with patch("core.enrollment.record_audio_until_silence", return_value=(None, 0)) as mock_rec:
                res = VOICEPRINT_MANAGER.record_step(sid)
            self.assertFalse(res["success"])
            self.assertTrue(mock_rec.called)
            self.assertIn("listen_timeout", mock_rec.call_args.kwargs)
            self.assertGreater(mock_rec.call_args.kwargs["listen_timeout"], 0)
        finally:
            VOICEPRINT_MANAGER.abort_session(sid)

    def test_runtime_config_persists_thresholds(self):
        import json
        import tempfile
        import api.server as api_server

        with tempfile.TemporaryDirectory() as td:
            cfg_path = os.path.join(td, "runtime_config.json")
            orig_ww = config.WAKE_WORD_THRESHOLD
            orig_vp = config.VOICEPRINT_THRESHOLD
            try:
                config.WAKE_WORD_THRESHOLD = 0.62
                config.VOICEPRINT_THRESHOLD = 0.44
                with patch.object(api_server, "CONFIG_DIR", td), \
                     patch.object(api_server, "RUNTIME_CONFIG_FILE", cfg_path):
                    api_server.save_runtime_config()
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        saved = json.load(f)
                    self.assertAlmostEqual(saved["wake_word_threshold"], 0.62, places=3)
                    self.assertAlmostEqual(saved["voiceprint_threshold"], 0.44, places=3)

                    config.WAKE_WORD_THRESHOLD = 0.11
                    config.VOICEPRINT_THRESHOLD = 0.11
                    api_server.load_runtime_config()
                    self.assertAlmostEqual(config.WAKE_WORD_THRESHOLD, 0.62, places=3)
                    self.assertAlmostEqual(config.VOICEPRINT_THRESHOLD, 0.44, places=3)
            finally:
                config.WAKE_WORD_THRESHOLD = orig_ww
                config.VOICEPRINT_THRESHOLD = orig_vp

    def test_playback_exception_clears_current_player_proc(self):
        import queue
        import threading
        import time
        import core.playback as pb

        class _BrokenStdin:
            def write(self, _data):
                raise BrokenPipeError("mock broken pipe")
            def flush(self):
                pass
            def close(self):
                pass

        class _BrokenPlayer:
            def __init__(self):
                self.stdin = _BrokenStdin()
                self.stderr = None
            def poll(self):
                return None
            def wait(self, timeout=None):
                return 0
            def kill(self):
                pass

        class _StopWorker(Exception):
            pass

        q = queue.Queue()
        q.put(b"\x01\x00" * 1600)
        broken = _BrokenPlayer()
        calls = {"n": 0}
        orig_get = q.get

        def _fake_get(block=True, timeout=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return orig_get(block=False)
            raise _StopWorker()

        with patch.object(pb, "create_audio_player", return_value=broken), \
             patch.object(q, "get", side_effect=_fake_get):
            try:
                pb.playback_worker(q)
            except _StopWorker:
                pass

        self.assertIsNone(pb._current_player_proc)

    def test_resolve_pyaudio_input_device_prefers_mme_over_wasapi_and_wdmks(self):
        from core.audio_device import AudioDeviceManager

        class _FakePyAudio:
            def __init__(self, supported_indices):
                self.supported_indices = set(supported_indices)
                self._apis = {
                    0: {"name": "MME"},
                    1: {"name": "Windows DirectSound"},
                    2: {"name": "Windows WASAPI"},
                    3: {"name": "Windows WDM-KS"},
                }
                self._devices = [
                    {"index": 0, "name": "Microsoft Sound Mapper", "maxInputChannels": 2, "hostApi": 0},
                    {"index": 1, "name": "麦克风 (EMEET OfficeCore M1A)", "maxInputChannels": 1, "hostApi": 0},
                    {"index": 2, "name": "麦克风 (EMEET OfficeCore M1A)", "maxInputChannels": 1, "hostApi": 1},
                    {"index": 3, "name": "麦克风 (EMEET OfficeCore M1A)", "maxInputChannels": 1, "hostApi": 2},
                    {"index": 4, "name": "麦克风 (EMEET OfficeCore M1A)", "maxInputChannels": 1, "hostApi": 3},
                ]

            def get_host_api_info_by_index(self, idx):
                return self._apis[idx]

            def get_default_input_device_info(self):
                return self._devices[0]

            def get_device_count(self):
                return len(self._devices)

            def get_device_info_by_index(self, idx):
                return self._devices[idx]

            def is_format_supported(self, rate, input_device=None, input_channels=None, input_format=None):
                if input_device in self.supported_indices:
                    return True
                raise ValueError("Sample rate not supported")

        # 1) 关键词 M1A 且所有 API 都支持 -> 优先选中 MME (#1)
        pa_all = _FakePyAudio([1, 2, 3, 4])
        idx, name, api_name = AudioDeviceManager.resolve_pyaudio_input_device(pa_all, keyword="M1A")
        self.assertEqual(idx, 1)
        self.assertIn("EMEET OfficeCore M1A", name)
        self.assertEqual(api_name, "MME")

        # 2) 若 MME 不支持 16kHz -> 自动降级到 DirectSound (#2)
        pa_ds = _FakePyAudio([2, 3, 4])
        idx2, _, api_name2 = AudioDeviceManager.resolve_pyaudio_input_device(pa_ds, keyword="M1A")
        self.assertEqual(idx2, 2)
        self.assertEqual(api_name2, "Windows DirectSound")

        # 3) 关键词未命中 -> 回退系统默认 (index=None)
        idx3, name3, api_name3 = AudioDeviceManager.resolve_pyaudio_input_device(pa_all, keyword="NoSuchMicXYZ")
        self.assertIsNone(idx3)
        self.assertEqual(name3, "Microsoft Sound Mapper")
        self.assertEqual(api_name3, "MME")

        # 4) 关键词为空 -> 跟随系统默认 (index=None)
        idx4, name4, _ = AudioDeviceManager.resolve_pyaudio_input_device(pa_all, keyword="")
        self.assertIsNone(idx4)
        self.assertEqual(name4, "Microsoft Sound Mapper")

    def test_enrollment_auto_backups_existing_profile_and_preserves_isolation(self):
        import tempfile
        import wave
        from core.enrollment import VOICEPRINT_MANAGER
        from core.speaker_verifier import SPEAKER_VERIFIER

        def _write_dummy_wav(path, frames=1600):
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x10\x00" * frames)

        with tempfile.TemporaryDirectory() as td:
            speaker = "backup_tester"
            old_dir = os.path.join(td, speaker)
            os.makedirs(old_dir, exist_ok=True)
            _write_dummy_wav(os.path.join(old_dir, "old_1.wav"))
            _write_dummy_wav(os.path.join(old_dir, "old_2.wav"))

            orig_cfg_dir = config.VOICE_PROFILES_DIR
            orig_ver_dir = SPEAKER_VERIFIER.profile_dir
            config.VOICE_PROFILES_DIR = td
            SPEAKER_VERIFIER.profile_dir = td
            try:
                with patch.object(SPEAKER_VERIFIER, "reload_profiles"):
                    info = VOICEPRINT_MANAGER.start_session(speaker, total_steps=4)
                    sid = info["session_id"]
                    session = VOICEPRINT_MANAGER.sessions[sid]
                    for i in range(4):
                        wp = os.path.join(session.temp_dir, f"step_{i + 1}.wav")
                        _write_dummy_wav(wp)
                        session.wav_paths.append(wp)
                        vec = np.ones(192, dtype=np.float32)
                        vec[i] = 1.05
                        session.embeddings.append(vec / np.linalg.norm(vec))
                    session.current_step = 4

                    res = VOICEPRINT_MANAGER.finish_session(sid)
                    self.assertEqual(res["status"], "ok")
                    self.assertIsNotNone(res.get("backup_dir"))
                    backup_path = os.path.join(td, res["backup_dir"])
                    self.assertTrue(os.path.isdir(backup_path))
                    self.assertEqual(sorted(os.listdir(backup_path)), ["old_1.wav", "old_2.wav"])
                    self.assertEqual(len([f for f in os.listdir(old_dir) if f.endswith(".wav")]), 4)

                    # 隔离校验: list_profiles 和 clean_orphaned_dirs 均忽略 _backup_*
                    profiles = VOICEPRINT_MANAGER.list_profiles()
                    self.assertEqual([p["name"] for p in profiles], [speaker])
                    self.assertEqual(VOICEPRINT_MANAGER.clean_orphaned_dirs(), 0)
                    self.assertTrue(os.path.isdir(backup_path))
            finally:
                config.VOICE_PROFILES_DIR = orig_cfg_dir
                SPEAKER_VERIFIER.profile_dir = orig_ver_dir

    def test_enrollment_rejects_short_recording(self):
        import tempfile
        from core.enrollment import VOICEPRINT_MANAGER
        from core.speaker_verifier import SPEAKER_VERIFIER

        info = VOICEPRINT_MANAGER.start_session("tmp_short_speaker", total_steps=3)
        sid = info["session_id"]
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = tf.name
            with patch("core.enrollment.record_audio_until_silence", return_value=(tmp_wav, 500)), \
                 patch.object(SPEAKER_VERIFIER, "_get_audio_duration", return_value=0.5):
                res = VOICEPRINT_MANAGER.record_step(sid)
            self.assertFalse(res["success"])
            self.assertIn("过短", res["error"])
            self.assertEqual(res["current_step"], 0)
            self.assertFalse(os.path.exists(tmp_wav))
        finally:
            VOICEPRINT_MANAGER.abort_session(sid)

    def test_status_and_audio_devices_endpoints(self):
        from fastapi.testclient import TestClient
        from api.server import app

        client = TestClient(app)
        resp_status = client.get("/v1/system/status")
        self.assertEqual(resp_status.status_code, 200)
        body = resp_status.json()
        self.assertIn("input_device", body)
        self.assertIn("mic_config", body)
        self.assertIn("input_gain", body["mic_config"])
        self.assertIn("agc_max_gain", body["mic_config"])

        resp_dev = client.get("/v1/system/audio_devices")
        self.assertEqual(resp_dev.status_code, 200)
        dev_body = resp_dev.json()
        self.assertEqual(dev_body["status"], "ok")
        self.assertIn("active_input", dev_body)
        self.assertIsInstance(dev_body["capture_devices"], list)


if __name__ == "__main__":
    unittest.main()
