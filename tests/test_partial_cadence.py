"""草稿字幕节奏（部分结果）回归测试。

覆盖：
  1. config 默认值是 100ms tick / 0.30s 草稿间隔 / 4 字符门槛
  2. VAD 按 partial_interval_s 出草稿，静音后出 final，set_params 可热改
  3. ASR 队列「最新优先」：新草稿挤掉排队中的旧草稿，final 不丢
  4. apply_settings 能热调三个参数

不开窗口、不加载模型：
    python -m pytest tests/test_partial_cadence.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
import vadseg  # noqa: E402


class DummyOverlay:
    """Pipeline only needs these three calls."""

    def __init__(self):
        self.calls = []
        self.applied = 0

    def set_subtitle(self, *a, **k):
        self.calls.append((a, k))

    def apply_cfg(self, *a, **k):
        self.applied += 1

    def clear(self):
        pass


class FakeTime:
    """Deterministic monotonic clock: feeding 20ms frames advances it."""

    def __init__(self):
        self.t = 100.0

    def monotonic(self):
        return self.t


def _vad_switch(state):
    """Fake VAD: state["speech"] picks between "one full region" and "silence"."""

    def ts(w, vopts, sampling_rate=16000):
        if not state["speech"]:
            return []
        return [{"start": 0, "end": len(w)}] if float(np.max(np.abs(w))) > 1e-4 else []

    return ts


def _noise(rng, amp=0.05):
    return (rng.standard_normal(vadseg.FRAME) * amp).astype(np.float32)


def test_defaults_are_snappy():
    assert C.DEFAULTS["tick_ms"] == 100
    assert abs(float(C.DEFAULTS["partial_interval_s"]) - 0.30) < 1e-9
    assert C.DEFAULTS["min_partial_chars"] == 4


def test_partial_cadence_and_final(monkeypatch):
    state = {"speech": True}
    monkeypatch.setattr(vadseg, "get_speech_timestamps", _vad_switch(state))
    fake = FakeTime()
    monkeypatch.setattr(vadseg, "time", fake)

    seg = vadseg.SileroSegmenter(silence_ms=200, tick_ms=100, partial_interval_s=0.30)
    rng = np.random.default_rng(0)

    marks = []
    for i in range(150):                       # 3.0 s of speech
        fake.t += 0.02
        for kind, _audio in seg.feed(_noise(rng)):
            if kind == "partial":
                marks.append(round(fake.t - 100.0, 3))
    assert len(marks) >= 6, marks               # ~9 drafts in 3 s at 0.3 s cadence
    gaps = np.diff(marks)
    assert gaps.min() >= 0.29, gaps              # never faster than configured
    assert gaps.max() <= 0.45, gaps              # and no long stall

    finals = []
    state["speech"] = False                    # the speaker stops
    for _ in range(30):                        # 0.6 s of silence -> final
        fake.t += 0.02
        for kind, audio in seg.feed(np.zeros(vadseg.FRAME, np.float32)):
            if kind == "final":
                finals.append(audio)
    assert len(finals) == 1
    assert len(finals[0]) >= int(0.8 * 16000)  # min_seg_s

    # Hot retune: 0.6 s cadence must actually take effect on the next sentence
    seg.set_params(tick_ms=200, partial_interval_s=0.60)
    assert seg.tick_frames == 10
    assert abs(seg.partial_interval - 0.60) < 1e-9
    state["speech"] = True
    marks2 = []
    for _ in range(200):                       # 4 s of speech
        fake.t += 0.02
        for kind, _audio in seg.feed(_noise(rng)):
            if kind == "partial":
                marks2.append(round(fake.t - 100.0, 3))
    assert len(marks2) >= 4, marks2
    gaps2 = np.diff(marks2)
    assert gaps2.min() >= 0.59, gaps2


def test_queue_keeps_newest_draft_and_finals():
    import LANlisten as L

    cfg = dict(C.DEFAULTS)
    ov = DummyOverlay()
    p = L.Pipeline(cfg, ov)
    try:
        assert p.asr_q.maxsize == 3
        p.asr_q.put(("final", np.zeros(320, np.float32), 0.0))
        p.asr_q.put(("partial", np.zeros(320, np.float32), 0.0))
        p.asr_q.put(("partial", np.zeros(320, np.float32), 0.0))

        newest = np.ones(320, np.float32)
        p._submit("partial", newest)

        items = []
        while not p.asr_q.empty():
            items.append(p.asr_q.get_nowait())
        kinds = [it[0] for it in items]
        assert kinds.count("final") == 1, kinds
        assert kinds[-1] == "partial"
        assert float(items[-1][1][0]) == 1.0, "队列里应只剩最新草稿"
        assert p.dropped == 2
    finally:
        p._stop.set()


def test_apply_settings_retunes_live():
    import LANlisten as L

    cfg = dict(C.DEFAULTS)
    ov = DummyOverlay()
    p = L.Pipeline(cfg, ov)
    try:
        assert p.min_partial_chars == 4
        p.apply_settings({"tick_ms": 200, "partial_interval_s": 0.55, "min_partial_chars": 7})
        assert p.tick_ms == 200
        assert abs(p.partial_interval_s - 0.55) < 1e-9
        assert p.min_partial_chars == 7
        assert p.seg.tick_frames == 10
        assert abs(p.seg.partial_interval - 0.55) < 1e-9
        assert ov.applied >= 1
        assert p.cfg["min_partial_chars"] == 7
    finally:
        p._stop.set()
