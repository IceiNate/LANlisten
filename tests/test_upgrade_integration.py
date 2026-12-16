"""Regression checks for the hardware wizard and live streaming integration."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import config as C
from live_features import LiveFeatures
from profiles import apply_profile, profile_for_tier


PROFILE_KEYS = (
    "ollama_model", "ollama_num_ctx", "device", "asr_engine",
    "asr_max_engines", "hardware_profile", "asr_strategy", "asr_model",
    "asr_model_dir", "asr_compute_type", "asr_cpu_threads",
)


def test_wizard_profile_survives_save_and_reload(tmp_path, monkeypatch):
    # config.data_dir() reads APPDATA; keep the real user's settings untouched.
    monkeypatch.setenv("APPDATA", str(tmp_path))
    cfg = apply_profile(dict(C.DEFAULTS), profile_for_tier("cpu"),
                        whisper_dir=str(tmp_path / "small-snapshot"))
    assert cfg["asr_model"] == "small"
    assert cfg["hardware_profile"] == "cpu"
    C.save(cfg)
    loaded = C.load()
    for key in PROFILE_KEYS:
        assert loaded[key] == cfg[key], key
    assert loaded["asr_model_dir"] == str(tmp_path / "small-snapshot")


def test_live_stream_never_forces_whisper_on_another_engine():
    calls, logs = [], []

    class OtherRouter:
        lang = "ja"
        _engines = {"ja": SimpleNamespace(impl=SimpleNamespace(model=object()))}

        def pick(self):
            return "ja"

        def _ensure(self, kind):
            calls.append(kind)
            raise AssertionError("warm() must not load or evict an engine")

    f = LiveFeatures({"streaming_asr": "auto"}, log=lambda *a, **k: logs.append(str(a[0])))
    f.warm(OtherRouter())
    assert not f.enabled and f.feed("partial", None) is None
    assert calls == []
    assert any("流式预览跳过" in line for line in logs)


def test_live_stream_reuses_resident_whisper_without_loading():
    model = object()
    calls = []

    class WhisperRouter:
        lang = "en"
        _lock = threading.RLock()
        _engines = {
            "whisper": SimpleNamespace(impl=SimpleNamespace(model=model), busy=0)
        }

        def pick(self):
            return "whisper"

        def _ensure(self, kind):
            calls.append(kind)
            raise AssertionError("already-resident Whisper must be reused")

    f = LiveFeatures({"streaming_asr": "whisper"}, log=lambda *a, **k: None)
    f.warm(WhisperRouter())
    assert f.enabled and f._feed.decoder.model is model
    assert WhisperRouter._engines["whisper"].busy == 1
    assert calls == []
    f.close()
    assert WhisperRouter._engines["whisper"].busy == 0


def test_live_stream_refuses_cpu_whisper_and_keeps_sentence_path():
    calls, logs = [], []
    entry = SimpleNamespace(
        impl=SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(device="cpu"))),
        busy=0,
    )

    class CpuWhisperRouter:
        lang = "zh"
        _lock = threading.RLock()
        _engines = {"whisper": entry}

        def pick(self):
            return "whisper"

        def _ensure(self, kind):
            calls.append(kind)
            raise AssertionError("resident CPU model must be reused")

    f = LiveFeatures({"streaming_asr": "whisper"}, log=lambda *a, **k: logs.append(str(a[0])))
    f.warm(CpuWhisperRouter())
    assert not f.enabled and f.feed("partial", None) is None
    assert entry.busy == 0
    assert calls == []
    assert any("CPU" in line and "整句" in line for line in logs)
