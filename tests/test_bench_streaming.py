"""Pure checks for the reproducible streaming benchmark harness."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import wave

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("bench_streaming", ROOT / "scripts" / "bench_streaming.py")
bench = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(bench)


def test_wav_reader_handles_stereo_and_resample(tmp_path):
    path = tmp_path / "stereo-8k.wav"
    sr = 8000
    n = sr // 2
    left = (np.sin(np.linspace(0, 6.28, n)) * 16000).astype("<i2")
    stereo = np.column_stack([left, left]).reshape(-1)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(stereo.tobytes())
    audio = bench.read_wav(path)
    assert audio.dtype == np.float32
    assert len(audio) == 8000
    assert abs(len(audio) / 16000 - 0.5) < 1e-9


def test_metric_normalization_preserves_english_words_and_chinese_chars():
    ref = "The tribal chieftain called for the boy, with 50 pieces of gold."
    assert bench.normalize_for_metric(ref, "en") == bench.normalize_for_metric(
        "the tribal chieftain  called for the boy with 50 pieces of gold", "en"
    )
    assert len(bench._tokens(ref, "en")) == 12
    assert bench.normalize_for_metric("开放时间 早上9点。", "zh") == "开放时间早上9点"
    assert bench._tokens("开放时间 早上9点。", "zh") == list("开放时间早上9点")


def test_error_rate_english_word_and_chinese_character_units():
    ref = "one two three four"
    assert bench.error_rate(ref, "one two four", "en") == 0.25
    assert bench.error_rate("开放时间", "开放", "zh") == 0.5
    assert bench.error_rate("", "anything", "en") is None


class _Seg:
    def __init__(self, text):
        self.text = text
        self.no_speech_prob = 0.01
        self.avg_logprob = -0.1


class _Info:
    language = "en"


class _FakeModel:
    def __init__(self):
        self.calls = 0

    def transcribe(self, audio, **kwargs):
        self.calls += 1
        return [_Seg("hello world.")], _Info()


def test_stream_runner_uses_contiguous_audio_and_releases_final():
    audio = np.full(16000 * 2, 0.08, dtype=np.float32)
    result = bench.run_stream(
        _FakeModel(), audio, "en", chunk_samples=4800, realtime=False, loops=1
    )
    run = result["runs"][0]
    assert run["feed_calls"] == (len(audio) + 4799) // 4800 + 1
    assert run["final_updates"] >= 1
    assert run["text"]
    assert run["first_text_audio_s"] is not None
    assert run["final_audio_s"] == 2.0
    assert run["decode_rtf"] > 0
