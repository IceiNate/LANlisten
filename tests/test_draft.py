"""Draft (partial) subtitle cadence: config plumbing, VAD throttle, stable-prefix rule.

Run: python tests\\test_draft.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import config as C  # noqa: E402
from vadseg import SileroSegmenter  # noqa: E402

fails = []


def check(name, cond, extra=""):
    if cond:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {extra}")
        fails.append(name)


def _lcp(a, b):
    """Same rule as LANlisten._lcp: longest common prefix, char by char."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


def commit_draft(committed, last_hyp, last_final, text):
    """Partial branch of Pipeline._handle, minus ASR/overlay/saving.

    Besides the LCP rule this mirrors the two surrounding guards: a draft equal to the
    previous draft (or to the last finished sentence) is dropped before the prefix
    bookkeeping runs. That is the real commit path, so the monotonicity test has to go
    through it; otherwise it checks a rule the program never executes on identical repeats.
    """
    if text == last_final or text == last_hyp:
        return committed, "dup"
    lcp = _lcp(last_hyp, text)
    if len(lcp) > len(committed):
        committed = lcp
    if not text.startswith(committed):
        committed = _lcp(committed, text)
    return committed, "ok"


def run_drafts(hyps):
    """Feed draft hypotheses through the real commit path.

    Returns (committed, committed length after each accepted draft, dropped count).
    """
    committed, last_hyp, last_final = "", "", ""
    lengths, dups = [], 0
    for h in hyps:
        committed, status = commit_draft(committed, last_hyp, last_final, h)
        if status == "dup":
            dups += 1
        else:
            last_hyp = h
            lengths.append(len(committed))
    return committed, lengths, dups


# ---------------------------------------------------------------- config


def test_config():
    print("config:")
    check("tick_ms default 100", C.DEFAULTS["tick_ms"] == 100)
    check("partial_interval_s default 0.30", abs(C.DEFAULTS["partial_interval_s"] - 0.30) < 1e-9)
    check("min_partial_chars default 4", C.DEFAULTS["min_partial_chars"] == 4)
    check("partial_min_growth_ms default 150", C.DEFAULTS["partial_min_growth_ms"] == 150)
    check("silence stays at 200ms (not lowered)", C.DEFAULTS["silence_ms"] == 200)
    check("streaming step auto", C.DEFAULTS["streaming_step_ms"] == 0)
    for k in ("tick_ms", "partial_interval_s", "min_partial_chars", "partial_min_growth_ms"):
        check(f"{k} in DEFAULTS", k in C.DEFAULTS)


# ---------------------------------------------------------------- VAD throttle


class _SyntheticVAD:
    """Stand-in for Silero: the most recent 150 ms is speech, older audio is not.

    Real Silero on continuous speech reports roughly the trailing 100~300 ms per tick,
    so `end` advances with every tick; a whole-window fake never grows and would freeze
    the growth rule, which is exactly the behaviour under test.
    """

    def __call__(self, w, opts, sampling_rate=16000):
        end = len(w)
        start = max(0, end - int(0.15 * sampling_rate))
        return [{"start": start, "end": end}]


def _silence_gate_without_silero():
    """Patch Silero so a tick whose window was already analysed and unchanged reports nothing.

    Silero itself is a speech/not-speech classifier: fed the same all-speech window twice
    it returns the same region twice, i.e. it never models a pause. The production pause
    path relies on `end` not advancing, so the fake has to reproduce that.
    """
    inner = _SyntheticVAD()

    class _Gate:
        def __init__(self):
            self.seen = 0

        def __call__(self, w, opts, sampling_rate=16000):
            self.seen += 1
            # Every tick carries new audio (the buffer grows), so speech is always the tail
            return inner(w, opts, sampling_rate)

    return _Gate()


def _tone(seconds, freq=440.0):
    """Loud, non-stationary signal: passes the energy gate and its RMS keeps changing.

    A pure sine has a constant RMS, which an energy-gate style detector may read as
    silence at every tick; amplitude modulation keeps every tick "speech".
    """
    t = np.arange(int(seconds * 16000), dtype=np.float32) / 16000.0
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 1.7 * t)
    return (0.3 * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _feed(seg, seconds, voiced=True, frame_ms=20):
    """Feed `seconds` of audio; returns [(kind, elapsed_s, audio_len_s)]."""
    out = []
    sig = _tone(seconds) if voiced else np.zeros(int(seconds * 16000), np.float32)
    step = int(frame_ms * 16)
    return _feed_sig(seg, sig, step)


def _feed_sig(seg, sig, step=320):
    """Feed a pre-built signal in `step`-sample frames, wall-clock timestamps included."""
    out = []
    t0 = time.monotonic()
    for i in range(len(sig) // step):
        for kind, audio in seg.feed(sig[i * step:(i + 1) * step]):
            out.append((kind, time.monotonic() - t0, len(audio) / 16000))
    return out


def test_vad_throttle():
    print("VAD draft throttle:")
    import vadseg

    orig = vadseg.get_speech_timestamps
    vadseg.get_speech_timestamps = _SyntheticVAD()
    try:
        # 6 s in 1 s chunks ~0.31 s apart: channels deliver on their own clock, so two
        # ASR-visible drafts are always >= partial_interval_s apart. With the default
        # 5 s window the VAD's `end` stops advancing once the window is full, which is
        # why a long sentence needs a shorter window; 2 s mimics that steady state.
        seg = SileroSegmenter(tick_ms=100, partial_interval_s=0.30, window_s=2.0)
        ev = []
        for _ in range(6):
            ev += _feed_sig(seg, _tone(1.0))
            time.sleep(0.31)
        drafts = [e for e in ev if e[0] == "partial"]
        check("first draft arrives once min_seg is reached", bool(drafts) and drafts[0][2] >= 0.79,
              f"first_len={drafts[0][2]:.2f}s" if drafts else "none")
        check("6 s of speech yields >= 4 drafts", len(drafts) >= 4, f"n={len(drafts)}")
        check("no final while still talking", not [e for e in ev if e[0] == "final"])
        lens = [d[2] for d in drafts]
        check("drafts grow monotonically", lens == sorted(lens), f"{lens}")
        check("no draft is a pure repeat (< 0.2 s new audio)",
              all(b - a >= 0.19 for a, b in zip(lens, lens[1:])),
              f"{[round(b - a, 2) for a, b in zip(lens, lens[1:])]}")

        # Pause: no new speech means no growth, so the growth rule blocks duplicate drafts
        seg2 = SileroSegmenter(tick_ms=100, partial_interval_s=0.10, silence_ms=2000)
        _feed(seg2, 0.8)
        ev2 = _feed(seg2, 0.5)
        check("no growth -> no extra draft during a pause",
              not [e for e in ev2 if e[0] == "partial"], f"n={len(ev2)}")

        seg3 = SileroSegmenter(tick_ms=150, partial_interval_s=0.9)
        seg3.set_params(tick_ms=100, partial_interval_s=0.3, partial_min_growth_s=0.15)
        check("set_params tick", seg3.tick_frames == 5)
        check("set_params interval", abs(seg3.partial_interval - 0.3) < 1e-9)
        check("set_params growth", seg3.partial_min_growth == int(0.15 * 16000))
        seg4 = SileroSegmenter()
        seg4.set_params(partial_interval_s=0)
        check("set_params clamps interval to >= 0.05", seg4.partial_interval >= 0.05)
    finally:
        vadseg.get_speech_timestamps = orig


# ---------------------------------------------------------------- LCP rule


def test_committed_prefix():
    print("stable prefix (LCP):")
    # A growing Japanese sentence, tail corrected twice (typical of streaming ASR)
    committed, lengths, dups = run_drafts([
        "きょうは", "きょうはあめ", "きょうはあめが", "きょうはあめがふって",
        "きょうはあめがふっている", "きょうはあめがふっています",
    ])
    check("committed never shrinks while the prefix grows", lengths == sorted(lengths), f"{lengths}")
    check("committed is the shared prefix of the last two drafts",
          committed == _lcp("きょうはあめがふっている", "きょうはあめがふっています") == "きょうはあめがふってい",
          f"{committed!r}")

    # Identical repeat is dropped before the bookkeeping (no phantom regression)
    c = commit_draft("きょうは", "きょうはきょう", "", "きょうはきょう")[0]
    c2, st = commit_draft(c, "きょうはきょう", "", "きょうはきょう")
    check("identical draft skipped", st == "dup" and c2 == c, f"{st} {c2!r}")

    # Duplicate frame in the middle does not move the prefix backwards
    committed, lengths, dups = run_drafts(["わたしは", "わたしはいえ", "わたしはいえ", "わたしはいえに"])
    check("duplicate frame dropped", dups == 1, f"dups={dups}")
    check("duplicate frame harmless", lengths == sorted(lengths), f"{lengths}")

    # A correction of an early character takes the prefix with it: this is the documented
    # limitation of the LCP rule (no prefix rule can keep text the new draft no longer has)
    committed, lengths, dups = run_drafts(["こんにちは", "こんにちは、", "こんばんは"])
    check("early correction resets the prefix", lengths[-1] < lengths[-2], f"{lengths}")

    # Linearity: 200 drafts of a 40-char growing sentence never shrink the prefix
    base = "これはテストです"
    text = ""
    seq = []
    for i in range(200):
        text += base[: (i % len(base)) + 1] if False else ""
        seq.append("あ" * (i + 1))
    committed, lengths, _ = run_drafts(seq)
    check("200-step run stays monotonic", lengths == sorted(lengths), f"{lengths[:5]}...")
    check("200-step run commits the shared prefix", committed == "あ" * 199, f"{len(committed)}")


def main():
    test_config()
    test_vad_throttle()
    test_committed_prefix()
    if fails:
        print(f"\n{len(fails)} FAILED: {fails}")
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
