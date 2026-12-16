"""Independent checks for the microphone mixing that landed in capture.py.

These pin the behaviour the pipeline relies on: frames are always 20 ms of 16 kHz mono,
the master source clocks the output, a dead microphone degrades to system audio instead of
stalling, and nothing ever leaves the bus outside [-1, 1].
"""
from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import capture  # noqa: E402

NEED = capture.SR * capture.FRAME_MS // 1000   # 320


def frame(value: float, n: int = NEED) -> np.ndarray:
    return np.full(n, value, dtype=np.float32)


def bus(**kw) -> capture._MixBus:
    return capture._MixBus(NEED, **kw)


# ---------------- the bus ----------------
def test_single_source_passes_through():
    b = bus()
    out = b.push("loopback", frame(0.3))
    assert len(out) == 1 and np.allclose(out[0], 0.3, atol=1e-6)


def test_two_sources_are_summed():
    b = bus()
    b.add_source("mic")
    assert b.mixing is True
    # The master clocks the output: a frame leaves as soon as loopback has enough samples
    first = b.push("loopback", frame(0.2))
    assert len(first) == 1 and np.allclose(first[0], 0.2, atol=1e-6)
    b.push("mic", frame(0.1))
    out = b.push("loopback", frame(0.2))
    assert len(out) == 1
    assert np.allclose(out[0], 0.3, atol=1e-6)


def test_mic_gain_is_applied():
    b = bus(gain=2.0)
    b.add_source("mic")
    b.push("loopback", frame(0.1))
    b.push("mic", frame(0.1))
    out = b.push("loopback", frame(0.1))
    assert np.allclose(out[0], 0.3, atol=1e-6)


def test_sum_never_leaves_the_unit_range():
    b = bus()
    b.add_source("mic")
    b.push("loopback", frame(0.9))
    b.push("mic", frame(0.9))
    out = b.push("loopback", frame(0.9))
    top = float(np.abs(out[0]).max())
    assert top <= 1.0, f"frame reached {top}"
    assert top > 0.9, "limiter squashed a loud frame too far"


def test_mic_without_data_does_not_stall_the_stream():
    b = bus()
    b.add_source("mic")          # announced, but the device never delivered anything
    for _ in range(3):
        out = b.push("loopback", frame(0.2))
        assert len(out) == 1
        assert np.allclose(out[0], 0.2, atol=1e-6)


def test_short_mic_block_is_zero_padded():
    b = bus()
    b.add_source("mic")
    b.push("mic", frame(0.4, n=100))
    out = b.push("loopback", frame(0.1))
    assert len(out) == 1
    got = out[0]
    assert got.size == NEED
    assert np.allclose(got[:100], 0.5, atol=1e-6)
    assert np.allclose(got[100:], 0.1, atol=1e-6)


def test_mic_only_mode_uses_the_microphone_as_clock():
    b = bus(master="mic")
    assert b.push("mic", frame(0.5))[0].size == NEED
    assert np.allclose(b.push("mic", frame(0.5))[0], 0.5, atol=1e-6)
    out = b.push("mic", frame(0.5))
    assert np.allclose(out[0], 0.5, atol=1e-6)


def test_mic_only_gain_scales_the_stream():
    b = bus(master="mic", gain=0.5)
    out = b.push("mic", frame(0.4))
    assert np.allclose(out[0], 0.2, atol=1e-6)


def test_dropped_mic_returns_to_system_audio():
    b = bus()
    b.add_source("mic")
    b.push("mic", frame(0.5))
    b.drop_source("mic")
    assert b.mixing is False
    out = b.push("loopback", frame(0.2))
    assert np.allclose(out[0], 0.2, atol=1e-6)


def test_secondary_buffer_cannot_grow_without_bound():
    b = bus()
    b.add_source("mic")
    b.push("mic", frame(0.1, n=NEED * 100))
    assert b._buf["mic"].size <= NEED * 8 + NEED, "elastic buffer grew past its cap"


def test_frames_are_never_partial():
    b = bus()
    b.add_source("mic")
    out = b.push("loopback", frame(0.1, n=NEED - 1))
    assert out == []
    out = b.push("loopback", frame(0.1, n=5))
    assert len(out) == 1 and out[0].size == NEED


def test_frame_counter_tracks_output():
    b = bus()
    b.push("loopback", frame(0.1, n=NEED * 3))
    assert b.frames == 3


# ---------------- the limiter ----------------
def test_soft_limit_leaves_quiet_signal_untouched():
    x = np.linspace(-0.5, 0.5, 320, dtype=np.float32)
    assert np.allclose(capture._soft_limit(x), x, atol=1e-7)


def test_soft_limit_is_continuous_at_the_knee():
    knee = 0.55
    x = np.array([knee - 1e-4, knee + 1e-4], dtype=np.float32)
    y = capture._soft_limit(x)
    assert abs(float(y[0] - y[1])) < 1e-3


def test_soft_limit_is_monotonic_and_bounded():
    x = np.linspace(0.0, 2.0, 500, dtype=np.float32)
    y = capture._soft_limit(x)
    assert np.all(np.diff(y) >= -1e-7), "limiter is not monotonic"
    assert float(y.max()) < 1.0
    assert float(y[-1]) > 0.95, "loud audio is squashed virtually to silence"


# ---------------- the constructor ----------------
def test_unknown_mic_mode_falls_back_to_off():
    assert capture.LoopbackCapture(mic_mode="bogus").mic_mode == "off"
    assert capture.LoopbackCapture(mic_mode=None).mic_mode == "off"
    assert capture.LoopbackCapture(mic_mode="MIX").mic_mode == "mix"


def test_bad_gain_falls_back_to_one():
    assert capture.LoopbackCapture(mic_gain=0).mic_gain == 1.0
    assert capture.LoopbackCapture(mic_gain=-3).mic_gain == 1.0
    assert capture.LoopbackCapture(mic_gain="oops").mic_gain == 1.0


def test_mic_only_mode_masters_on_the_microphone():
    cap = capture.LoopbackCapture(mic_mode="only")
    assert cap._bus.master == "mic"
    cap2 = capture.LoopbackCapture(mic_mode="mix")
    assert cap2._bus.master == "loopback"


def test_mix_mode_is_recorded_on_the_capture():
    # The mic only joins the bus when _spawn_mic() opens it, so construction cannot promise it
    cap = capture.LoopbackCapture(mic_mode="mix")
    assert cap.mic_mode == "mix"
    assert cap._bus.master == "loopback"
    assert cap._bus.mixing is False       # single source until the microphone is opened


def test_frames_match_the_segmenter_block_size():
    assert NEED == 320 and capture.FRAME_MS == 20 and capture.SR == 16000


# ---------------- error reporting / stall watchdog ----------------
# A fake device that is already gone: opening works, every read raises.
class _DeadRecorder:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes):
        raise RuntimeError("device unplugged")


class _DeadMic:
    name = "dead device"

    def recorder(self, **kw):
        return _DeadRecorder()


# A device that opens fine but never hands back any samples.
class _EmptyRecorder:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes):
        return np.zeros(0, dtype=np.float32)


class _EmptyMic:
    name = "silent device"

    def recorder(self, **kw):
        return _EmptyRecorder()


# A healthy device that simply has nothing to say (all zeros): alive, not deaf.
class _SilentRecorder:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes):
        return np.zeros((numframes, 1), dtype=np.float32)


class _SilentMic:
    name = "quiet device"

    def recorder(self, **kw):
        return _SilentRecorder()


# A device that cannot even be opened.
class _UnopenableMic:
    name = "unopenable device"

    def recorder(self, **kw):
        raise RuntimeError("open failed")


def test_error_callback_fires_only_once():
    calls = []
    cap = capture.LoopbackCapture(on_error=calls.append)
    cap._report_error("first")
    cap._report_error("second")
    cap._report_error("third")
    assert calls == ["first"], f"callback fired {len(calls)} times"
    assert cap.err == "third", "self.err must still carry the latest message"


def test_error_callback_that_raises_is_contained():
    def boom(_msg):
        raise ValueError("the UI is gone")

    cap = capture.LoopbackCapture(on_error=boom)
    cap._report_error("boom")      # must not propagate
    cap._report_error("again")     # and must not propagate on the retry either
    assert cap.err == "again"


def test_stall_timeout_is_injectable_and_sane():
    assert capture.LoopbackCapture().stall_timeout_s == 5.0
    assert capture.LoopbackCapture(stall_timeout_s=0.25).stall_timeout_s == 0.25
    assert capture.LoopbackCapture(stall_timeout_s=0).stall_timeout_s == 5.0
    assert capture.LoopbackCapture(stall_timeout_s="nope").stall_timeout_s == 5.0


def test_loopback_open_failure_is_reported_once(monkeypatch):
    calls = []
    cap = capture.LoopbackCapture(on_error=calls.append)
    monkeypatch.setattr(cap, "_pick", lambda: _UnopenableMic())
    cap._pick_and_capture()
    assert len(calls) == 1, f"three failed formats produced {len(calls)} reports"
    assert "失败" in calls[0]
    assert "44100Hz/2ch" in calls[0], "the message should name the last attempt"
    assert cap.err == calls[0]


def test_mic_only_open_failure_is_reported_once(monkeypatch):
    calls = []
    cap = capture.LoopbackCapture(mic_mode="only", on_error=calls.append)
    monkeypatch.setattr(cap, "_pick_mic", lambda: _UnopenableMic())
    cap._pick_and_capture_mic()
    assert len(calls) == 1
    assert "麦克风" in calls[0]
    assert "48000Hz/1ch" in calls[0]


def test_stalled_loopback_reports_disconnect_and_exits():
    calls = []
    cap = capture.LoopbackCapture(on_error=calls.append, stall_timeout_s=0.05)
    t0 = time.monotonic()
    cap._capture_loop(_DeadMic(), capture.SR, 1)   # returns; must not loop forever
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"stall loop took {elapsed:.2f}s to notice"
    assert len(calls) == 1
    assert "断开" in calls[0] and "输出设备" in calls[0]
    assert "断开" in cap.err


def test_all_empty_reads_also_count_as_a_stall():
    calls = []
    cap = capture.LoopbackCapture(on_error=calls.append, stall_timeout_s=0.05)
    cap._capture_loop(_EmptyMic(), capture.SR, 1)
    assert len(calls) == 1
    assert "断开" in calls[0]
    assert cap._stop.is_set() is False, "a stall must not fake a user stop"


def test_stalled_mic_only_is_fatal():
    calls = []
    cap = capture.LoopbackCapture(mic_mode="only", on_error=calls.append,
                                  stall_timeout_s=0.05)
    cap._mic_capture(_DeadMic(), capture.SR, 1)
    assert len(calls) == 1
    assert "断开" in calls[0] and "麦克风" in calls[0]


def test_silent_but_alive_device_is_not_reported_as_unplugged():
    # The whole point of the watchdog: silence must not be mistaken for a dead device.
    calls = []
    cap = capture.LoopbackCapture(on_error=calls.append, stall_timeout_s=0.05)
    t = threading.Thread(target=cap._capture_loop, args=(_SilentMic(), capture.SR, 1),
                         daemon=True)
    t.start()
    time.sleep(0.25)
    cap._stop.set()
    t.join(timeout=2.0)
    assert not t.is_alive(), "capture loop ignored stop()"
    assert calls == [], f"silence was reported as an error: {calls}"
    assert cap.err is None
    assert cap._bus.frames > 0, "silent audio should still produce frames"


def test_mic_not_found_in_mix_mode_is_not_fatal(monkeypatch):
    calls = []
    cap = capture.LoopbackCapture(mic_mode="mix", on_error=calls.append)

    def no_mic():
        raise RuntimeError("没有找到任何麦克风设备")

    monkeypatch.setattr(cap, "_pick_mic", no_mic)
    cap._spawn_mic()
    assert calls == [], "a missing microphone must not raise the fatal callback"
    assert cap.err is None
    assert cap.warn is not None and "麦克风" in cap.warn


def test_dead_loopback_reports_once_on_the_real_capture_thread(monkeypatch):
    # End to end: start() -> _run -> _pick_and_capture -> _capture_loop -> stall.
    calls = []
    cap = capture.LoopbackCapture(on_error=calls.append, stall_timeout_s=0.05)
    monkeypatch.setattr(cap, "_pick", lambda: _DeadMic())
    cap.start()
    cap._thread.join(timeout=3.0)
    cap.stop()
    assert not cap._thread.is_alive(), "capture thread never noticed the dead device"
    assert len(calls) == 1, f"the UI was told {len(calls)} times"
    assert "断开" in calls[0]
    assert cap.err == calls[0]


def test_dead_mic_in_mix_mode_degrades_without_a_fatal_callback(monkeypatch):
    calls = []
    cap = capture.LoopbackCapture(mic_mode="mix", on_error=calls.append)
    mic = types.SimpleNamespace(name="fake mic")
    monkeypatch.setattr(cap, "_pick_mic", lambda: mic)

    def dead(*_a, **_kw):
        raise RuntimeError("mic gone")

    monkeypatch.setattr(cap, "_mic_capture", dead)
    cap._spawn_mic()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and cap.warn is None:
        time.sleep(0.01)
    assert cap.warn is not None, "the degradation was never announced"
    assert "降级" in cap.warn
    assert calls == [], "system audio is still live, so this is not a fatal error"
    assert cap.err is None
    assert cap._bus.mixing is False, "the dead microphone stayed on the bus"

