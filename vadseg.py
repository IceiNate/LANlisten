"""Silero VAD utterance segmentation (BGM in film/TV makes energy-threshold methods unusable).

Rolling window plus periodic recomputation of speech regions decides:
  ("partial", audio) — current unfinished utterance, for low-latency preview
  ("final",   audio) — a sentence judged to be finished
"""
from __future__ import annotations

import time
import numpy as np

from faster_whisper.vad import VadOptions, get_speech_timestamps

SR = 16000
FRAME = 320


class SileroSegmenter:
    def __init__(
        self,
        window_s: float = 5.0,
        buf_s: float = 14.0,
        silence_ms: int = 460,
        max_seg_s: float = 10.5,
        min_seg_s: float = 0.80,
        preroll_ms: int = 160,
        tick_ms: int = 100,
        partial_interval_s: float = 0.30,
        partial_min_growth_s: float = 0.15,
        vad_threshold: float = 0.42,
        energy_gate_db: float = -62.0,
    ):
        self.window = int(window_s * SR)
        self.buf_cap = int(buf_s * SR)
        self.silence_samples = int(silence_ms / 1000 * SR)
        self.max_seg = int(max_seg_s * SR)
        self.min_seg = int(min_seg_s * SR)
        self.preroll = int(preroll_ms / 1000 * SR)
        self.tick_frames = max(1, int(tick_ms / 20))
        self.partial_interval = float(partial_interval_s)
        self.partial_min_growth = max(1, int(partial_min_growth_s * SR))
        self.energy_gate_db = energy_gate_db
        self.vopts = VadOptions(
            threshold=vad_threshold,
            neg_threshold=max(vad_threshold - 0.15, 0.01),
            min_speech_duration_ms=220,
            max_speech_duration_s=float("inf"),
            min_silence_duration_ms=420,
            speech_pad_ms=90,
        )

        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0          # absolute sample index of buf[0]
        self.total = 0              # total samples fed in
        self.utt_start: int | None = None
        self.last_voiced: int | None = None
        self._fc = 0
        self._last_partial_t = 0.0
        self._last_partial_len = 0
        self._silence_ticks = 0

        self.n_final = 0
        self.n_partial = 0
        self.vad_ms = 0.0
        self.n_vad = 0

    # ---- Internals ----
    def _db(self, x: np.ndarray) -> float:
        return 20.0 * float(np.log10(float(np.sqrt(np.mean(np.square(x))) + 1e-12) + 1e-12))

    def _slice(self, a: int, b: int) -> np.ndarray:
        a = max(a, self.buf_start)
        b = min(b, self.total)
        if b <= a:
            return np.zeros(0, dtype=np.float32)
        return self.buf[a - self.buf_start: b - self.buf_start].copy()

    def _trim_buf(self, keep_from: int):
        keep_from = max(keep_from, self.buf_start)
        drop = keep_from - self.buf_start
        if drop > 0:
            self.buf = self.buf[drop:]
            self.buf_start = keep_from
        if len(self.buf) > self.buf_cap:
            d = len(self.buf) - self.buf_cap
            self.buf = self.buf[d:]
            self.buf_start += d

    def _cut(self, end: int) -> np.ndarray | None:
        start = self.utt_start if self.utt_start is not None else (end - self.min_seg)
        audio = self._slice(start, end)
        self.utt_start = None
        self.last_voiced = None
        self._last_partial_t = 0.0
        self._last_partial_len = 0
        self._trim_buf(end)
        if len(audio) >= self.min_seg:
            self.n_final += 1
            return audio
        return None

    # ---- Main entry point ----
    def feed(self, frame: np.ndarray) -> list[tuple[str, np.ndarray]]:
        out: list[tuple[str, np.ndarray]] = []
        self.buf = np.concatenate((self.buf, frame.astype(np.float32)))
        self.total += len(frame)
        if len(self.buf) > self.buf_cap * 2:
            self._trim_buf(self.total - self.buf_cap)

        self._fc += 1
        if self._fc % self.tick_frames:
            return out

        w = self.buf[-self.window:]
        w_start = self.total - len(w)

        # Fast-path skip for pure silence
        if self._db(w) < self.energy_gate_db:
            if self.utt_start is not None:
                self._silence_ticks += 1
                if self._silence_ticks * self.tick_frames * 20 >= 460:
                    a = self._cut(self.last_voiced or self.total)
                    if a is not None:
                        out.append(("final", a))
                    self._silence_ticks = 0
            return out
        self._silence_ticks = 0

        t0 = time.monotonic()
        regions = get_speech_timestamps(w, self.vopts, sampling_rate=SR)
        dt = (time.monotonic() - t0) * 1000
        self.vad_ms += dt
        self.n_vad += 1

        if regions:
            first = w_start + int(regions[0]["start"])
            last_end = w_start + int(regions[-1]["end"])
            self.last_voiced = last_end
            if self.utt_start is None:
                self.utt_start = max(self.buf_start, first - self.preroll)

        # 1) End-of-utterance detection
        if self.utt_start is not None:
            end = self.last_voiced if self.last_voiced is not None else self.total
            quiet = self.total - end
            if quiet >= self.silence_samples:
                a = self._cut(end)
                if a is not None:
                    out.append(("final", a))
                return out
            if self.total - self.utt_start >= self.max_seg:
                a = self._cut(end)
                if a is not None:
                    out.append(("final", a))
                return out

            # 2) Preview
            dur = end - self.utt_start
            if dur >= self.min_seg:
                now = time.monotonic()
                # Interval so drafts don't hammer the ASR, growth so a pause doesn't
                # re-recognise identical audio. Both must hold, but the tick that fires
                # the draft is itself new audio: without the tick allowance a growth of
                # exactly one tick (100 ms) would never clear a 150 ms rule and the draft
                # would stall until two ticks (200 ms) had passed.
                if (now - self._last_partial_t >= self.partial_interval
                        and dur - self._last_partial_len >= self.partial_min_growth - 2 * FRAME):
                    self._last_partial_t = now
                    self._last_partial_len = dur
                    self.n_partial += 1
                    out.append(("partial", self._slice(self.utt_start, end)))
        return out

    def flush(self) -> np.ndarray | None:
        if self.utt_start is None:
            return None
        end = self.last_voiced if self.last_voiced is not None else self.total
        return self._cut(end)

    def set_params(self, tick_ms: int | None = None,
                   partial_interval_s: float | None = None,
                   partial_min_growth_s: float | None = None):
        """Adjust the draft-subtitle cadence without restarting the capture."""
        if tick_ms is not None:
            self.tick_frames = max(1, int(tick_ms / 20))
        if partial_interval_s is not None:
            self.partial_interval = max(0.05, float(partial_interval_s))
        if partial_min_growth_s is not None:
            self.partial_min_growth = max(1, int(partial_min_growth_s * SR))

    def reset(self):
        """Clear all state on pause/source switch so no half sentence carries over."""
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0
        self.total = 0
        self.utt_start = None
        self.last_voiced = None
        self._fc = 0
        self._last_partial_t = 0.0
        self._last_partial_len = 0
        self._silence_ticks = 0

    @property
    def avg_vad_ms(self) -> float:
        return self.vad_ms / max(1, self.n_vad)


if __name__ == "__main__":
    import sys

    # Measure VAD cost with a synthetic white-noise + pure-tone signal
    seg = SileroSegmenter()
    rng = np.random.default_rng(0)
    t0 = time.monotonic()
    n = 0
    for i in range(int(20 * 1000 / 20)):  # 20 seconds
        if i % 50 < 20:
            f = (rng.standard_normal(FRAME) * 0.06).astype(np.float32)
        else:
            f = np.zeros(FRAME, np.float32)
        n += len(seg.feed(f))
    print(f"20s 音频耗时 {time.monotonic()-t0:.2f}s, 每次 VAD {seg.avg_vad_ms:.1f}ms, 事件 {n}")
