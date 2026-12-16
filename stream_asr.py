"""Incremental source-text ASR for LANlisten's L1 subtitle path.

This module only produces source text.  Translation stays with the existing
whole-sentence translator: during an utterance show ``update.text`` (with
``stable_text`` as the bright, append-only prefix); translate only an
``is_final`` update.

Two backends implement :class:`StreamingDecoder`:

* :class:`WhisperLocalAgreement` wraps an injected faster-whisper-like model,
  rolling a bounded audio window and committing only LocalAgreement-2 prefixes.
* :class:`SherpaOnline` wraps a streaming sherpa-onnx transducer and emits its
  growing result, finalising on endpoint detection or an explicit finish.

All decoder ``feed`` methods consume *new, contiguous* 16 kHz mono float audio.
They return a list of :class:`AsrUpdate` events in chronology, possibly empty.
At most one event is normally emitted per chunk, but a large block may contain
an endpoint / hard-cap boundary and a later utterance, hence the list.

The existing ``vadseg.SileroSegmenter`` instead emits cumulative slices for an
utterance ("partial", growing prefix; then one "final", the full slice).  Wrap a
decoder in :class:`GrowingSliceFeed` and forward every yielded event to it::

    feed = GrowingSliceFeed(WhisperLocalAgreement(model, lang="en"))
    for update in feed.feed("partial", soft_vad_slice1):
        ...
    for update in feed.feed("partial", soft_vad_slice2):
        ...
    for update in feed.feed("final", final_vad_slice):
        ...

Only the never-before-fed suffix reaches the decoder.  A plain decoder must
instead be called with just the new samples since its previous call.  Calling
``decoder.reset()`` discards an unfinished utterance; a final event already ends
the utterance and backends reset their own utterance state before returning it.

Nothing in this module logs, saves, or returns raw audio, and model exceptions
are left for the owning worker to report without a transcript.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import unicodedata
from typing import Any, Iterable, Sequence

import numpy as np

SR = 16000


@dataclass(frozen=True, slots=True)
class AsrUpdate:
    """One source-text hypothesis, with a confirmed prefix and a bright prefix.

    ``stable_text`` is the cumulative, append-only LocalAgreement prefix for
    this utterance.  With Whisper's commit hold-back it may end in a few agreed
    units that are deliberately still dim; it is still confirmed hypothesis
    text, not the same thing as the bright portion.  ``provisional_text`` is
    only the unconfirmed suffix of the latest hypothesis beyond
    ``stable_text``; it may shrink or change.  ``stable_text + provisional_text``
    (``text``) is the full draft worth showing.  A final update has an empty
    provisional suffix, its complete text in ``stable_text``, and
    ``committed_len == len(stable_text)``.

    ``committed_len`` is the number of leading Unicode code points of
    ``stable_text`` that may be painted bright.  Backends using a hold-back
    keep already-agreed tail units in dim text by making this smaller than
    ``len(stable_text)``; it never decreases during an utterance.  Consumers
    must highlight only ``stable_text[:committed_len]`` and keep the rest of
    ``stable_text`` plus ``provisional_text`` dim (or replace it by a later
    draft).  Translation does not belong here: the final source is still
    supplied by the owner's whole-sentence path.

    The field defaults to ``len(stable_text)`` (no hold-back) for callers that
    construct updates directly; backends normally pass it explicitly.
    """

    stable_text: str
    provisional_text: str = ""
    is_final: bool = False
    committed_len: int | None = None

    def __post_init__(self) -> None:
        n = len(self.stable_text)
        committed = n if self.committed_len is None else self.committed_len
        if isinstance(committed, bool) or not isinstance(committed, int):
            raise ValueError("committed_len must be an integer character count")
        if committed < 0 or committed > n:
            raise ValueError("committed_len must be within stable_text")
        object.__setattr__(self, "committed_len", committed)

    @property
    def text(self) -> str:
        return self.stable_text + self.provisional_text

    @property
    def full_text(self) -> str:
        return self.text

class StreamingDecoder(ABC):
    """Common decoder contract; audio is always new speech from one utterance."""

    @abstractmethod
    def reset(self) -> None:
        """Discard any unfinished utterance and return to the idle state."""

    @abstractmethod
    def feed(
        self, audio: np.ndarray | Sequence[float] | None, *, final: bool = False
    ) -> list[AsrUpdate]:
        """Accept new mono 16 kHz float audio and return zero or more updates.

        ``final=True`` marks the last audio of the caller's utterance.  Empty
        audio is allowed, including as a flush signal.  Backends may also end an
        utterance themselves (Sherpa endpoint, Whisper's hard buffer cap); in
        that case they emit a final event and start a fresh utterance for any
        later audio.
        """


# ----------------------------------------------------------------- text agreement

# Word joiners inside Latin-script words.  Treating a trailing apostrophe or
# hyphen as a boundary would paint fragments such as "don'" or "well-" bright.
_WORD_JOINERS = frozenset(("'", "\u2019", "-"))


def _is_cjk(ch: str) -> bool:
    """Characters that are safe to commit individually (no inter-word spaces)."""
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF          # hiragana + katakana
        or 0x31F0 <= cp <= 0x31FF        # katakana phonetic extensions
        or 0x3400 <= cp <= 0x4DBF        # CJK extension A
        or 0x4E00 <= cp <= 0x9FFF        # CJK unified ideographs
        or 0xF900 <= cp <= 0xFAFF        # compatibility ideographs
        or 0x20000 <= cp <= 0x3134F      # CJK extensions B+
        or 0xAC00 <= cp <= 0xD7AF        # hangul syllables
        or 0x1100 <= cp <= 0x11FF        # hangul jamo
        or 0xFF66 <= cp <= 0xFF9D        # halfwidth katakana
        or cp in (0x3005, 0x3006, 0x3007)  # 々 〆 〇
    )


def _is_word_char(ch: str) -> bool:
    """Latin-style word content; CJK characters are their own boundary units."""
    return bool(ch) and not _is_cjk(ch) and unicodedata.category(ch)[0] in "LNM"


def _is_boundary_char(ch: str) -> bool:
    return (
        ch.isspace()
        or _is_cjk(ch)
        or (unicodedata.category(ch)[0] in "PS" and ch not in _WORD_JOINERS)
    )


def _continues_word(hyp: str, pos: int) -> bool:
    """Whether ``hyp[pos:]`` continues a Latin word across the proposed cut."""
    if pos >= len(hyp):
        return False
    ch = hyp[pos]
    if _is_word_char(ch):
        return True
    if ch in _WORD_JOINERS:
        return pos + 1 < len(hyp) and _is_word_char(hyp[pos + 1])
    return False


def _boundary_before(text: str, pos: int) -> bool:
    """True when a slice at ``pos`` starts a new word/unit (for overlap alignment)."""
    if pos <= 0:
        return True
    prev = text[pos - 1]
    return not _is_word_char(prev) and prev not in _WORD_JOINERS


def _lcp(a: str, b: str) -> str:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return a[:i]


def _text_units(text: str) -> list[tuple[int, int]]:
    """Offsets of complete display units for Whisper's commit hold-back."""
    units: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if _is_cjk(ch):
            units.append((i, i + 1))
            i += 1
        elif _is_word_char(ch):
            j = i + 1
            while j < n and (
                _is_word_char(text[j])
                or (
                    text[j] in _WORD_JOINERS
                    and j + 1 < n
                    and _is_word_char(text[j + 1])
                )
            ):
                j += 1
            units.append((i, j))
            i = j
        else:
            i += 1
    return units


def _safe_commit_prefix(
    prefix: str, a: str, b: str, *, strip_trailing_punctuation: bool = False
) -> str:
    """Longest display-safe prefix of the agreement between ``a`` and ``b``.

    CJK/kana/hangul characters and punctuation are complete units.  A trailing
    Latin word is committed only when it is complete in both hypotheses, not
    just because one hypothesis happened to end (or diverge) mid-word.  Trailing
    whitespace is omitted because it is invisible and normalisation may remove it.
    """
    if not prefix:
        return ""
    cut = 0
    for i, ch in enumerate(prefix, 1):
        if _is_boundary_char(ch):
            cut = i
    if (
        cut < len(prefix)
        and not _continues_word(a, len(prefix))
        and not _continues_word(b, len(prefix))
    ):
        cut = len(prefix)
    # Whisper decides on a full stop/question mark for the audio it has seen
    # *so far*, then replaces it with a comma or removes it once more words
    # arrive.  With stripping enabled, keep that trailing mark out of the
    # append-only agreed text; it remains in the full hypothesis' provisional
    # suffix.  ``finish`` still commits the complete punctuated hypothesis.
    out = prefix[:cut].rstrip()
    if not strip_trailing_punctuation:
        return out
    while out and (
        out[-1].isspace() or unicodedata.category(out[-1]).startswith("P")
    ):
        out = out[:-1]
    return out


class LocalAgreementText:
    """Append-only LocalAgreement-2 text with a separate bright-paint length.

    Inputs are whitespace-normalised full hypotheses.  Once two observations
    agree on a safe common prefix, ``stable_text`` grows to contain the whole
    agreed prefix and never shrinks or gets rewritten during an utterance.
    ``provisional_text`` is the remainder of the latest hypothesis.

    ``holdback_tokens`` delays only the *bright* prefix, not agreement:
    ``stable_text`` already contains all agreed units, while ``committed_len``
    stops before the last few units until later audio confirms them.  Those
    trailing units are safe to show, just dim; they are already part of the
    append-only stable text and therefore are not revised by later conflicting
    hypotheses.  A contradictory non-empty revision clamps the full draft back
    to ``stable_text`` and requires a fresh agreement for more text.
    ``finish`` commits a compatible final hypothesis (or releases the existing
    stable text) and removes the bright hold-back; only ``reset`` starts a new
    utterance.  With ``holdback_tokens=0`` this is the original policy: the
    whole stable text is bright immediately.
    """

    __slots__ = (
        "_stable",
        "_last",
        "_full",
        "_holdback",
        "_strip_trailing_punctuation",
        "_bright_len",
    )

    def __init__(
        self, *, holdback_tokens: int = 0, strip_trailing_punctuation: bool = False
    ) -> None:
        if isinstance(holdback_tokens, bool) or int(holdback_tokens) != holdback_tokens or holdback_tokens < 0:
            raise ValueError("holdback_tokens must be a non-negative integer")
        self._stable = ""
        self._last: str | None = None
        self._full = ""
        self._holdback = int(holdback_tokens)
        self._strip_trailing_punctuation = bool(strip_trailing_punctuation)
        self._bright_len = 0

    @property
    def stable_text(self) -> str:
        return self._stable

    @property
    def provisional_text(self) -> str:
        return self._full[len(self._stable):]

    @property
    def text(self) -> str:
        return self._full

    @property
    def committed_len(self) -> int:
        """Length of the bright prefix ``stable_text[:committed_len]``."""
        return self._bright_len

    def _current(self) -> tuple[str, str]:
        return self._stable, self.provisional_text

    def reset(self) -> None:
        self._stable = ""
        self._last = None
        self._full = ""
        self._bright_len = 0

    def observe(self, hypothesis: str | None) -> tuple[str, str]:
        """Observe a full hypothesis; return ``(stable_text, provisional_suffix)``."""
        hyp = hypothesis or ""
        if not hyp:
            return self._current()
        if self._stable and not hyp.startswith(self._stable):
            # The raw revision cannot rewrite confirmed text.
            # Break the agreement streak rather than let an outlier vote later.
            self._last = None
            self._full = self._stable
            return self._current()
        if self._last is None:
            self._last = hyp
            self._full = hyp
            return self._current()

        common = _lcp(self._last, hyp)
        if len(common) > len(self._stable):
            candidate = _safe_commit_prefix(
                common,
                self._last,
                hyp,
                strip_trailing_punctuation=self._strip_trailing_punctuation,
            )
            if (
                len(candidate) > len(self._stable)
                and candidate.startswith(self._stable)
                and hyp.startswith(candidate)
            ):
                bright = len(candidate)
                if self._holdback:
                    # Whisper sees a cut-off window and may overwrite its last
                    # few words.  They are already agreed and stay in the
                    # append-only stable text, but paint them dim until later
                    # audio supports them.  The bright prefix never regresses.
                    units = _text_units(candidate)
                    if len(units) <= self._holdback:
                        bright = 0
                    else:
                        bright = len(candidate[: units[-self._holdback][0]].rstrip())
                self._stable = candidate
                self._bright_len = max(self._bright_len, min(bright, len(candidate)))
        self._last = hyp
        self._full = hyp
        return self._current()

    def finish(self, hypothesis: str | None = None) -> tuple[str, str]:
        """Finalise the utterance, then return ``(stable_text, "")``.

        A compatible non-empty final hypothesis is committed in full.  A
        conflicting or missing final leaves the already-agreed stable text
        untouched.  In every case the complete stable text is now bright, so
        hold-back can never strand or hide a finished sentence.  The caller
        must call :meth:`reset` before starting another utterance.
        """
        hyp = hypothesis or ""
        if hyp:
            if not self._stable:
                self._stable = hyp
            elif hyp.startswith(self._stable):
                self._stable = hyp
        self._last = None
        self._full = self._stable
        self._bright_len = len(self._stable)
        return self._stable, ""


# ----------------------------------------------------------------- audio helpers

def _to_audio(audio: np.ndarray | Sequence[float] | None) -> np.ndarray:
    if audio is None:
        return np.empty(0, dtype=np.float32)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError("audio must be mono (a 1-D frame or block)")
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


@lru_cache(maxsize=1)
def _asr_text_helpers():
    """Load the existing transcript hygiene only when a backend decodes text."""
    # asr.py imports numpy/cuda_dlls, not faster_whisper.  Keeping this lazy
    # avoids coupling module import, Sherpa setup, and unit tests to that setup.
    from asr import _norm, is_halluc

    return _norm, is_halluc


def _norm_text(text: object) -> str:
    norm, _ = _asr_text_helpers()
    return norm(text if isinstance(text, str) else ("" if text is None else str(text)))


# ----------------------------------------------------------------- Whisper backend

class WhisperLocalAgreement(StreamingDecoder):
    """Streaming text from an offline faster-whisper-like model.

    The model is injected (already loaded); this class never loads weights or
    opens devices.  Only committed audio is trimmed, leaving ``context_overlap_s``
    of already-committed sound in front of the uncommitted tail.  A later raw
    hypothesis is aligned against a suffix of the stable text before it is
    allowed to extend the display, so the overlap is neither duplicated nor
    committed twice.  If that alignment is impossible the hypothesis cannot
    retract stable text; it is ignored until it aligns again / the utterance ends.

    Partial decodes run at most once per ``min_step_s`` of new audio and never
    below ``min_decode_s``.  The window is kept below ``max_buffer_s``: when it
    exceeds ``max_window_s`` committed audio is trimmed; if no safe trim is
    available at the hard cap, a final is emitted and the next audio starts a new
    utterance.  Thus per-call audio work is bounded even for a monotonous noise
    source.  Calls may pass one sample or a large block; blocks crossing a cap
    are split internally and can yield more than one event.

    ``decode_count`` etc. are counters only; no transcript or audio is logged.
    """

    def __init__(
        self,
        model: Any,
        lang: str | None = None,
        *,
        min_decode_s: float = 0.5,
        min_step_s: float = 0.25,
        max_window_s: float = 8.0,
        max_buffer_s: float = 12.0,
        context_overlap_s: float = 1.0,
        min_trim_s: float = 0.5,
        silence_peak: float = 1e-4,
        max_no_speech_prob: float = 0.8,
        min_avg_logprob: float = -1.0,
        holdback_tokens: int = 2,
    ) -> None:
        if model is None:
            raise ValueError("a loaded faster-whisper-like model is required")
        if min_decode_s <= 0 or min_step_s <= 0:
            raise ValueError("min_decode_s and min_step_s must be positive")
        if max_window_s <= 0 or max_buffer_s < max_window_s:
            raise ValueError("need 0 < max_window_s <= max_buffer_s")
        if context_overlap_s < 0 or min_trim_s < 0:
            raise ValueError("overlap and min trim must be non-negative")
        if not 0 <= max_no_speech_prob <= 1:
            raise ValueError("max_no_speech_prob must be in [0, 1]")
        if isinstance(holdback_tokens, bool) or int(holdback_tokens) != holdback_tokens or holdback_tokens < 0:
            raise ValueError("holdback_tokens must be a non-negative integer")
        self.model = model
        self.lang = lang
        self.detected_lang = lang
        self._min_decode = max(1, int(round(min_decode_s * SR)))
        self._min_step = max(1, int(round(min_step_s * SR)))
        self._max_window = max(1, int(round(max_window_s * SR)))
        self._max_buffer = max(1, int(round(max_buffer_s * SR)))
        self._overlap = max(0, int(round(context_overlap_s * SR)))
        self._min_trim = max(1, int(round(min_trim_s * SR)))
        self._silence_peak = float(silence_peak)
        self._max_no_speech_prob = float(max_no_speech_prob)
        self._min_avg_logprob = float(min_avg_logprob)
        self._holdback_tokens = int(holdback_tokens)

        self.decode_count = 0
        self.rejected_count = 0
        self.trim_count = 0
        self.trimmed_samples = 0
        self.auto_final_count = 0
        self._buffer = np.empty(0, dtype=np.float32)
        self._buffer_start = 0
        self._reset_utterance()

    # ---- diagnostics ----
    @property
    def buffered_samples(self) -> int:
        return len(self._buffer)

    @property
    def buffer_start_sample(self) -> int:
        """Absolute sample offset of buffer[0] inside the current utterance."""
        return self._buffer_start

    @property
    def stable_text(self) -> str:
        return self._policy.stable_text

    # ---- state ----
    def _reset_utterance(self) -> None:
        self._buffer = np.empty(0, dtype=np.float32)
        self._buffer_start = 0
        self._samples_since_decode = 0
        self._active = False
        self._decoded_len = -1
        self._last_raw: str | None = None
        self._raw_len = 0
        self._raw_committed = 0
        self._policy = LocalAgreementText(
            holdback_tokens=self._holdback_tokens,
            strip_trailing_punctuation=True,
        )
        self._last_snapshot: tuple[str, str] | None = None
        self.detected_lang = self.lang

    def reset(self) -> None:
        """Discard the unfinished utterance.  Lifetime counters are retained."""
        self._reset_utterance()

    # ---- model ----
    def _transcribe_kwargs(self) -> dict[str, Any]:
        return {
            "language": self.lang,
            "beam_size": 1,
            "best_of": 1,
            "temperature": 0.0,
            "without_timestamps": True,
            "condition_on_previous_text": False,
            "vad_filter": False,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
            "log_prob_threshold": -1.0,
        }

    def _decode_buffer(self, *, force: bool) -> bool:
        """Run at most one model call; True means this buffer was considered."""
        n = len(self._buffer)
        if n < self._min_decode:
            return False
        if not force and self._samples_since_decode < self._min_step:
            return False
        self._samples_since_decode = 0
        self._decoded_len = n
        self._last_raw = None
        peak = float(np.max(np.abs(self._buffer))) if n else 0.0
        if peak < self._silence_peak:
            return True
        audio = self._buffer
        if peak > 0.98:
            audio = (audio * (0.98 / peak)).astype(np.float32, copy=False)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        segments, info = self.model.transcribe(audio, **self._transcribe_kwargs())
        self.decode_count += 1
        # A 0.5-1 s prefix is enough for Whisper to produce fluent, confident-
        # sounding silence hallucinations ("Thank you.", a subtitle credit, or
        # an unrelated sentence).  LocalAgreement-2 will then commit that junk
        # permanently after seeing it twice.  faster-whisper exposes the
        # segment's no-speech probability and average log probability; use
        # those (when present) to keep such a decode out of the agreement
        # votes.  Plain fake models in callers/tests have only .text and keep
        # working unchanged.
        accepted = []
        rejected = False
        for seg in segments or ():
            no_speech = getattr(seg, "no_speech_prob", None)
            avg_logprob = getattr(seg, "avg_logprob", None)
            if (
                isinstance(no_speech, (int, float))
                and no_speech > self._max_no_speech_prob
            ) or (
                isinstance(avg_logprob, (int, float))
                and avg_logprob < self._min_avg_logprob
            ):
                rejected = True
                continue
            accepted.append(getattr(seg, "text", "") or "")
        if rejected:
            self.rejected_count += 1
        text = "".join(accepted)
        raw = _norm_text(text)
        if raw:
            _, is_halluc = _asr_text_helpers()
            detected = getattr(info, "language", None) or self.lang or ""
            if not is_halluc(raw, detected):
                self._last_raw = raw
                if getattr(info, "language", None):
                    self.detected_lang = info.language
        return True

    def _align_raw(self, raw: str) -> tuple[str | None, int]:
        """Place a raw window hypothesis after the global stable prefix.

        Before the first trim raw starts with the full stable prefix.  After a
        trim it starts somewhere in the retained *suffix* of stable context;
        matching that suffix avoids both rewriting and duplicating old words.
        Returns ``(candidate_full_text, raw_chars_covered_by_stable)``.
        """
        old = self._policy.stable_text
        if not old:
            return raw, 0
        if raw.startswith(old):
            return raw, len(old)
        limit = min(len(old), len(raw))
        for k in range(limit, 0, -1):
            if old.endswith(raw[:k]) and _boundary_before(old, len(old) - k):
                candidate = old + raw[k:]
                if candidate.startswith(old):
                    return candidate, k
        return None, 0

    def _partial_update(self) -> AsrUpdate | None:
        raw = self._last_raw
        if not raw:
            return None
        old = self._policy.stable_text
        candidate, matched = self._align_raw(raw)
        if candidate is None:
            # Feeds LocalAgreementText's conflict path: display clamps to stable,
            # provisional is withdrawn, and the old agreement streak is broken.
            stable, prov = self._policy.observe(raw)
            self._raw_committed = 0
        else:
            stable, prov = self._policy.observe(candidate)
            grew = max(0, len(stable) - len(old))
            self._raw_committed = min(len(raw), matched + grew)
        self._raw_len = len(raw)
        snap = (stable, prov)
        if snap == self._last_snapshot:
            return None
        self._last_snapshot = snap
        return AsrUpdate(stable, prov, False, self._policy.committed_len)

    def _maybe_trim(self) -> int:
        n = len(self._buffer)
        if n <= self._max_window or not self._last_raw or self._raw_len <= 0:
            return 0
        if self._raw_committed <= 0 or not self._policy.stable_text:
            return 0
        # Character share is the timestamp-free estimate of where committed
        # speech ends in this window.  The generous overlap is deliberately
        # still-committed audio; _align_raw removes the repeated words.
        fraction = min(1.0, self._raw_committed / self._raw_len)
        committed_end_estimate = int(n * fraction)
        cut = min(n - 1, committed_end_estimate - self._overlap)
        if cut < self._min_trim:
            return 0
        self._buffer = self._buffer[cut:].copy()
        self._buffer_start += cut
        self.trimmed_samples += cut
        self.trim_count += 1
        self._raw_len = 0
        self._raw_committed = 0
        self._last_raw = None
        self._decoded_len = -1
        self._samples_since_decode = 0
        return cut

    def _finish_current(self, *, auto: bool, reuse_decoded: bool) -> AsrUpdate:
        if not self._active:
            return AsrUpdate("", "", True)
        if not reuse_decoded or self._decoded_len != len(self._buffer):
            self._decode_buffer(force=True)
        # A marker from an earlier, longer buffer is not a final hypothesis.
        raw = self._last_raw if self._decoded_len == len(self._buffer) else None
        if raw:
            if self._buffer_start == 0:
                # Nothing was trimmed, so the forced decode saw the entire
                # utterance.  Accept its final transcript, revising earlier
                # tentative guesses; keeping a stuck prefix here froze wrong
                # right-edge completions such as "…with a cup of tea".
                self._policy.reset()
                stable, _ = self._policy.finish(raw)
            else:
                candidate, _ = self._align_raw(raw)
                if candidate is not None:
                    stable, _ = self._policy.finish(candidate)
                else:
                    stable, _ = self._policy.finish(None)
        else:
            stable, _ = self._policy.finish(None)
        if auto:
            self.auto_final_count += 1
        # ``finish`` released any bright hold-back; this is the whole final
        # draft for this utterance.  It remains a draft: the owner produces
        # the authoritative sentence with its offline whole-utterance path.
        update = AsrUpdate(stable, "", True, len(stable))
        self._reset_utterance()
        return update

    def feed(
        self, audio: np.ndarray | Sequence[float] | None, *, final: bool = False
    ) -> list[AsrUpdate]:
        """Consume new samples; optionally finish this utterance after them."""
        arr = _to_audio(audio)
        out: list[AsrUpdate] = []
        if arr.size == 0:
            if not final:
                return out
            if self._active:
                out.append(self._finish_current(auto=False, reuse_decoded=False))
            else:
                out.append(AsrUpdate("", "", True))
            return out

        pos = 0
        total = len(arr)
        while pos < total:
            room = self._max_buffer - len(self._buffer)
            if room <= 0:
                # Normally the cap check below already reset the utterance.
                out.append(self._finish_current(auto=True, reuse_decoded=True))
                room = self._max_buffer - len(self._buffer)
            take = min(total - pos, room)
            piece = arr[pos:pos + take]
            pos += take
            self._buffer = (
                piece.astype(np.float32, copy=True)
                if len(self._buffer) == 0
                else np.concatenate((self._buffer, piece.astype(np.float32, copy=False)))
            )
            self._active = True
            self._samples_since_decode += take
            is_last = final and pos >= total
            if is_last:
                # One final decode for the final buffer; never a partial then a
                # second final call at the same size.
                out.append(self._finish_current(auto=False, reuse_decoded=False))
                break

            # Only a fresh model hypothesis is an agreement vote.  Re-reading
            # the previous decode on a feed that was too soon to decode made
            # that same hypothesis vote twice and promoted speculative text.
            if self._decode_buffer(force=False):
                partial = self._partial_update()
                if partial is not None:
                    out.append(partial)
            self._maybe_trim()
            if len(self._buffer) >= self._max_buffer:
                # No safe committed trim was available for this full window.
                out.append(
                    self._finish_current(
                        auto=True,
                        reuse_decoded=self._decoded_len == len(self._buffer),
                    )
                )
        return out


# ----------------------------------------------------------------- Sherpa backend

def build_sherpa_online_recognizer(
    model_dir: str | Path,
    *,
    encoder: str = "encoder.onnx",
    decoder: str = "decoder.onnx",
    joiner: str = "joiner.onnx",
    tokens: str = "tokens.txt",
    num_threads: int = 2,
    sample_rate: int = SR,
    feature_dim: int = 80,
    enable_endpoint_detection: bool = True,
    rule1_min_trailing_silence: float = 2.4,
    rule2_min_trailing_silence: float = 1.2,
    rule3_min_utterance_length: float = 20.0,
    decoding_method: str = "greedy_search",
    provider: str = "cpu",
) -> Any:
    """Build a streaming transducer from local files only (never downloads).

    ``encoder``/``decoder``/``joiner``/``tokens`` are filenames relative to
    ``model_dir`` (absolute paths are also accepted).  This is the adapter for
    ``sherpa_onnx.OnlineRecognizer.from_transducer`` in sherpa-onnx 2.0.3;
    importing sherpa_onnx is lazy.  Missing files are reported before import.
    """
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"sherpa online model directory not found: {root}")
    files: dict[str, Path] = {}
    missing: list[str] = []
    for label, name in (
        ("encoder", encoder),
        ("decoder", decoder),
        ("joiner", joiner),
        ("tokens", tokens),
    ):
        path = Path(name)
        if not path.is_absolute():
            path = root / path
        files[label] = path
        if not path.is_file():
            missing.append(f"{label}={path}")
    if missing:
        raise FileNotFoundError("missing sherpa online model files: " + ", ".join(missing))

    import sherpa_onnx  # lazy: tests and Whisper-only installs need no sherpa import

    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(files["tokens"]),
        encoder=str(files["encoder"]),
        decoder=str(files["decoder"]),
        joiner=str(files["joiner"]),
        num_threads=int(num_threads),
        sample_rate=int(sample_rate),
        feature_dim=int(feature_dim),
        enable_endpoint_detection=bool(enable_endpoint_detection),
        rule1_min_trailing_silence=float(rule1_min_trailing_silence),
        rule2_min_trailing_silence=float(rule2_min_trailing_silence),
        rule3_min_utterance_length=float(rule3_min_utterance_length),
        decoding_method=str(decoding_method),
        provider=str(provider),
    )


class SherpaOnline(StreamingDecoder):
    """Incremental sherpa-onnx transducer with endpoint/finish finalisation.

    One new ``create_stream()`` is made lazily per utterance and dropped after a
    final.  Incoming blocks are split into small internal frames so an endpoint
    detected inside a block ends that utterance; any remaining frames begin the
    next one with a fresh stream.  Hence a single ``feed`` can return an older
    final followed by the new utterance's partials (or its own final).

    The recognizer is normally built by :func:`build_sherpa_online_recognizer`
    (or ``SherpaOnline(model_dir=..., encoder=..., decoder=..., joiner=...,
    tokens=...)``).  Tests inject an object exposing the 2.0.3 methods used here:
    ``create_stream``, ``is_ready``, ``decode_stream``, ``get_result``,
    ``is_endpoint`` plus stream ``accept_waveform(SR, samples)`` and
    ``input_finished()``.

    The online result is already incremental.  It is passed through the same
    append-only text policy as Whisper, observing only when the result changes
    (so repeated reads of one frame do not count as a second vote).  A final
    commits the last non-empty result from that stream, or keeps the stable
    prefix if the stream contradicts it.  Explicit ``final=True`` calls
    ``input_finished`` and drains the tail; ``reset`` simply discards the stream.
    """

    def __init__(
        self,
        recognizer: Any = None,
        *,
        model_dir: str | Path | None = None,
        encoder: str = "encoder.onnx",
        decoder: str = "decoder.onnx",
        joiner: str = "joiner.onnx",
        tokens: str = "tokens.txt",
        num_threads: int = 2,
        sample_rate: int = SR,
        feature_dim: int = 80,
        enable_endpoint_detection: bool = True,
        rule1_min_trailing_silence: float = 2.4,
        rule2_min_trailing_silence: float = 1.2,
        rule3_min_utterance_length: float = 20.0,
        decoding_method: str = "greedy_search",
        provider: str = "cpu",
        frame_samples: int = 320,
        max_decode_steps: int = 4096,
    ) -> None:
        if recognizer is not None and model_dir is not None:
            raise ValueError("pass either an injected recognizer or model_dir, not both")
        if isinstance(sample_rate, bool) or int(sample_rate) != SR:
            raise ValueError("SherpaOnline requires 16 kHz audio")
        if frame_samples < 1 or max_decode_steps < 1:
            raise ValueError("frame_samples and max_decode_steps must be positive")
        if recognizer is None:
            if model_dir is None:
                raise ValueError("pass an injected recognizer or model_dir")
            recognizer = build_sherpa_online_recognizer(
                model_dir,
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                tokens=tokens,
                num_threads=num_threads,
                sample_rate=SR,
                feature_dim=feature_dim,
                enable_endpoint_detection=enable_endpoint_detection,
                rule1_min_trailing_silence=rule1_min_trailing_silence,
                rule2_min_trailing_silence=rule2_min_trailing_silence,
                rule3_min_utterance_length=rule3_min_utterance_length,
                decoding_method=decoding_method,
                provider=provider,
            )
        self.recognizer = recognizer
        self._frame_samples = int(frame_samples)
        self._max_decode_steps = int(max_decode_steps)
        self.streams_created = 0
        self.decode_steps = 0
        self.endpoint_final_count = 0
        self._stream: Any = None
        self._policy = LocalAgreementText()
        self._last_raw = ""
        self._last_snapshot: tuple[str, str] | None = None
        self.reset()

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, **kwargs: Any) -> "SherpaOnline":
        return cls(model_dir=model_dir, **kwargs)

    @property
    def stable_text(self) -> str:
        return self._policy.stable_text

    def _clear_utterance(self) -> None:
        self._stream = None
        self._policy.reset()
        self._last_raw = ""
        self._last_snapshot = None

    def reset(self) -> None:
        self._clear_utterance()

    def _ensure_stream(self) -> Any:
        if self._stream is None:
            self._policy.reset()
            self._last_raw = ""
            self._last_snapshot = None
            self._stream = self.recognizer.create_stream()
            self.streams_created += 1
        return self._stream

    def _drain(self, stream: Any) -> None:
        steps = 0
        while self.recognizer.is_ready(stream):
            if steps >= self._max_decode_steps:
                raise RuntimeError(
                    f"sherpa stream still ready after {self._max_decode_steps} decode steps"
                )
            self.recognizer.decode_stream(stream)
            self.decode_steps += 1
            steps += 1

    def _observe(self, raw: str, events: list[AsrUpdate]) -> None:
        if raw == self._last_raw:
            return
        stable, prov = self._policy.observe(raw)
        self._last_raw = raw
        snap = (stable, prov)
        if snap != self._last_snapshot:
            self._last_snapshot = snap
            events.append(AsrUpdate(stable, prov, False, self._policy.committed_len))

    def _final_text(self) -> str:
        stable, _ = self._policy.finish(self._last_raw or None)
        return stable

    def _endpoint(self, events: list[AsrUpdate]) -> None:
        stable = self._final_text()
        self.endpoint_final_count += 1
        events.append(AsrUpdate(stable, "", True, len(stable)))
        self._clear_utterance()

    def _finish(self, events: list[AsrUpdate]) -> None:
        stream = self._stream
        if stream is None:
            return
        stream.input_finished()
        self._drain(stream)
        raw = _norm_text(self.recognizer.get_result(stream))
        if raw:
            self._last_raw = raw
        stable = self._final_text()
        events.append(AsrUpdate(stable, "", True, len(stable)))
        self._clear_utterance()

    def feed(
        self, audio: np.ndarray | Sequence[float] | None, *, final: bool = False
    ) -> list[AsrUpdate]:
        """Feed new samples in internal frames; finalise at endpoint/input_finished."""
        arr = _to_audio(audio)
        events: list[AsrUpdate] = []
        if arr.size == 0:
            if final:
                if self._stream is None:
                    events.append(AsrUpdate("", "", True))
                else:
                    self._finish(events)
            return events

        pos = 0
        while pos < arr.size:
            frame = arr[pos:pos + self._frame_samples]
            pos += len(frame)
            stream = self._ensure_stream()
            stream.accept_waveform(SR, frame)
            self._drain(stream)
            raw = _norm_text(self.recognizer.get_result(stream))
            if raw:
                self._observe(raw, events)
            # Checking only after this stream produced text avoids treating
            # leading/trailing silence as a string of empty "utterances".
            if (
                self._last_raw
                and self._stream is stream
                and self.recognizer.is_endpoint(stream)
            ):
                self._endpoint(events)

        if final:
            if self._stream is not None:
                self._finish(events)
            # If an endpoint closed exactly the last frame, its final above is
            # already this call's final; do not append a second empty boundary.
        return events


# ----------------------------------------------------------------- VAD slice adapter

def _advance_audio(
    seen: np.ndarray, incoming: np.ndarray
) -> tuple[np.ndarray | None, int]:
    """Find the unread suffix of a possibly shifted/replayed cumulative slice.

    Returns ``(delta_or_None_if_discontinuous, matched_samples)``.  Matching is
    exact float32 equality because the slices are copies of one capture buffer.
    Supported relations: extension, duplicate/stale prefix, and a slice whose
    front was dropped (its prefix equals a suffix of everything already fed).
    """
    ns, ni = len(seen), len(incoming)
    if ns == 0:
        return incoming.copy(), 0
    if ni >= ns and np.array_equal(incoming[:ns], seen):
        return incoming[ns:].copy(), ns
    if ni <= ns and np.array_equal(seen[:ni], incoming):
        return np.empty(0, dtype=np.float32), ni
    # The front of the VAD buffer may roll away, leaving a later-starting slice.
    # Its prefix then overlaps the *suffix* of what the decoder already received.
    for k in range(min(ns, ni), 0, -1):
        if np.array_equal(incoming[:k], seen[ns - k:]):
            return incoming[k:].copy(), k
    return None, 0


class GrowingSliceFeed:
    """Adapt cumulative VAD slices to a :class:`StreamingDecoder`'s delta feed.

    Forward every ``(kind, audio)`` from ``SileroSegmenter.feed`` (or a final
    flushed slice) to :meth:`feed` in order.  ``kind`` is ``"partial"`` or
    ``"final"``; final may carry ``None``/empty to close an active utterance.
    This adapter remembers the accepted samples of the current utterance and
    sends the decoder only the never-before-fed suffix.  Repeated/stale slices
    cause no decode, and a slice whose front was dropped is matched by overlap.

    After a final the adapter clears its buffer and expects the next partial or
    final to begin a new utterance; the decoder is not re-fed old samples.  A
    discontinuity (unrelated audio while an utterance is open) raises
    ``ValueError`` rather than corrupting decoder state.  Call :meth:`reset` at
    an intentional utterance/source boundary.  The retained prefix is bounded
    by one VAD utterance (the existing segmenter caps this around 10.5 s) and is
    released on final/reset.
    """

    def __init__(self, decoder: StreamingDecoder) -> None:
        if decoder is None:
            raise ValueError("a decoder is required")
        self.decoder = decoder
        self._seen = np.empty(0, dtype=np.float32)
        self._active = False
        self._decoder_closed = True

    @property
    def active(self) -> bool:
        return self._active

    @property
    def accepted_samples(self) -> int:
        """Samples in the accepted prefix of the current VAD utterance."""
        return len(self._seen)

    def reset(self) -> None:
        self._seen = np.empty(0, dtype=np.float32)
        self._active = False
        self._decoder_closed = True
        self.decoder.reset()

    def feed(
        self, kind: str, audio: np.ndarray | Sequence[float] | None
    ) -> list[AsrUpdate]:
        if kind not in ("partial", "final"):
            raise ValueError("kind must be 'partial' or 'final'")
        arr = _to_audio(audio)

        if kind == "partial":
            if arr.size == 0:
                return []
            if not self._active:
                # First slice of a new utterance: the decoder is idle or has
                # already reset itself after its previous final.
                self.decoder.reset()
                self._seen = arr.copy()
                self._active = True
                updates = self.decoder.feed(arr, final=False)
                self._decoder_closed = bool(updates and updates[-1].is_final)
                return updates
            delta, _ = _advance_audio(self._seen, arr)
            if delta is None:
                raise ValueError(
                    "discontinuous VAD slice while utterance is active; call reset() at a boundary"
                )
            if delta.size == 0:
                return []
            self._seen = np.concatenate((self._seen, delta))
            updates = self.decoder.feed(delta, final=False)
            self._decoder_closed = bool(updates and updates[-1].is_final)
            return updates

        # kind == "final"
        if not self._active:
            if arr.size == 0:
                return []
            # A final-only utterance (e.g. a short slice from flush()).
            self.decoder.reset()
            self._seen = arr.copy()
            self._active = True
            updates = self.decoder.feed(arr, final=True)
            self._close()
            return updates

        delta, _ = _advance_audio(self._seen, arr)
        if delta is None:
            raise ValueError(
                "final VAD slice does not continue the active utterance; call reset() at a boundary"
            )
        if delta.size:
            self._seen = np.concatenate((self._seen, delta))
            updates = self.decoder.feed(delta, final=True)
        elif not self._decoder_closed:
            # The final slice ended at a voiced sample already sent to the
            # decoder (possibly shorter/stale).  Flush without replaying audio.
            updates = self.decoder.feed(np.empty(0, dtype=np.float32), final=True)
        else:
            # A backend (Sherpa endpoint / Whisper hard cap) already finalised
            # this utterance on the previous feed; do not emit a phantom end.
            updates = []
        self._close()
        return updates

    def _close(self) -> None:
        self._seen = np.empty(0, dtype=np.float32)
        self._active = False
        self._decoder_closed = True


__all__ = [
    "AsrUpdate",
    "StreamingDecoder",
    "LocalAgreementText",
    "WhisperLocalAgreement",
    "SherpaOnline",
    "build_sherpa_online_recognizer",
    "GrowingSliceFeed",
]
