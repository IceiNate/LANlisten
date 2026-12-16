r"""Best-effort online speaker labels for finalized, single-channel utterances.

This is sentence-level online clustering, not overlap-aware diarization.  A
complete utterance is embedded with a pretrained speaker-recognition model and
assigned to a speaker centroid.  The tracker never looks at streaming frames or
changes any library/UI state.  It also has no heuristic cueing fallback: if a
neural model is unavailable, the utterance simply goes unlabeled.

Optional model
--------------
``models-speaker/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx``
is a 28,281,165-byte, 192-dimensional 3D-Speaker CAM++ model distributed by
sherpa-onnx.  Its source repository (modelscope/3D-Speaker) is Apache-2.0:

https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx

The recent download used by this workspace had SHA-256
``53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b``.
Only the optional adapter imports ``sherpa_onnx``, and only when a model is
actually loaded or used.  The factory never downloads anything.  No raw audio
is logged or persisted.

Basic use
---------
::

    embedder = create_speaker_embedder()
    tracker = SpeakerTracker(embedder)
    result = tracker.label(audio, sample_rate=16000)
    if result.speaker_id is not None:
        show(result.display)       # e.g. 说话人 1

``audio`` is one finalized, mono, 1-D float PCM utterance normalized to
[-1, 1], at its actual sample rate.  The expected rate is 16 kHz; passing
another real rate lets sherpa-onnx resample it.  There is no chunking API:
feed the complete sentence once.  A cached embedding can be supplied instead
of audio, in which case the caller is attesting that it came from a valid
finalized utterance.

Why no spectral fallback?
-------------------------
Log-mel/spectral statistics largely measure channel, pitch range and content;
they are not a substitute for a speaker-recognition embedding.  Returning no
label is more honest than silently grouping incompatible voices.
"""

from __future__ import annotations

import math
import numbers
import random
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_MODEL_FILENAME",
    "SpeakerLabel",
    "SpeakerTracker",
    "SherpaSpeakerEmbedder",
    "create_speaker_embedder",
    "find_speaker_model",
    "normalize_embedding",
]

DEFAULT_MODEL_FILENAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"

# One outcome counter is incremented per label() call.  "assigned" and
# "created" are the only outcomes that yield a visible label (dropout can
# subsequently hide that output, in which case only "dropped" is counted).
_OUTCOMES = (
    "assigned",
    "created",
    "dropped",
    "ambiguous",
    "max_speakers",
    "too_short",
    "silent_audio",
    "invalid_audio",
    "embedding_unavailable",
    "invalid_embedding",
    "dimension_mismatch",
    "disabled",
)
_SPEAKER_ID_RE = re.compile(r"spk-([1-9][0-9]*)\Z")


def normalize_embedding(embedding: Any) -> np.ndarray | None:
    """Return a finite, unit-L2 float64 vector, or ``None`` if unusable.

    Lists, tuples and NumPy arrays are accepted.  Scaling before taking the
    norm avoids overflow/underflow for otherwise valid vectors.  The result is
    a new array; the input is never modified.
    """

    try:
        raw = np.asarray(embedding)
    except (TypeError, ValueError, OverflowError):
        return None
    if raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in "iuf":
        return None
    try:
        arr = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale == 0.0:
        return None
    scaled = arr / scale
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm) or norm == 0.0:
        return None
    result = scaled / norm
    if not np.all(np.isfinite(result)):
        return None
    return result


def _coerce_sample_rate(sample_rate: Any) -> float | None:
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, numbers.Real):
        return None
    value = float(sample_rate)
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


def _prepare_waveform(audio: Any) -> np.ndarray | None:
    """Validate a normalized mono float utterance and make it contiguous."""

    try:
        raw = np.asarray(audio)
    except (TypeError, ValueError, OverflowError):
        return None
    if raw.ndim != 1 or raw.size == 0 or raw.dtype.kind != "f":
        return None
    try:
        # Values beyond float32 range are invalid normalized PCM, not a useful
        # embedding input.  Convert quietly, then reject them via isfinite
        # rather than emitting a RuntimeWarning from the optional backend.
        with np.errstate(over="ignore", invalid="ignore"):
            wave = np.array(raw, dtype=np.float32, order="C", copy=True)
    except (TypeError, ValueError, OverflowError):
        return None
    if not np.all(np.isfinite(wave)):
        return None
    return wave


def _number(value: Any, name: str, *, finite: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        if finite:
            raise ValueError(f"{name} must be finite")
    return result


def _format_display(template: str, index: int) -> str:
    try:
        display = template.format(n=index)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError("label_template must accept the named field {n}") from exc
    if not isinstance(display, str) or not display:
        raise ValueError("label_template must produce a non-empty string")
    return display


@dataclass(frozen=True, slots=True)
class SpeakerLabel:
    """Result of one :meth:`SpeakerTracker.label` call.

    ``speaker_id`` and ``display`` are both ``None`` whenever no label should
    be shown.  ``score`` is the pre-EMA cosine similarity for an assignment;
    it is ``None`` for a new cluster and for every unlabeled outcome.
    ``created`` is true only when this call created a new visible cluster.
    """

    speaker_id: str | None
    display: str | None
    score: float | None = None
    created: bool = False
    reason: str = ""


class SpeakerTracker:
    """Thread-safe, online nearest-centroid speaker tracker.

    Parameters
    ----------
    embedder:
        Object providing ``extract(audio, sample_rate=...)`` and returning an
        embedding or ``None``.  It may be ``None`` when using cached vectors.
    threshold:
        Minimum cosine similarity to reuse an existing centroid.  Inclusive.
    max_speakers:
        Maximum number of persistent clusters.  No eviction or guessing occurs
        once full; existing speakers can still be recognized.
    margin:
        If the best score passes ``threshold`` but is less than ``margin``
        ahead of the second-best existing speaker, refuse with ``ambiguous``.
        Zero disables the margin check and breaks exact ties by creation order.
    ema_alpha:
        Optional EMA weight for assigned centroids, in [0, 1].  ``None`` or
        zero disables adaptation.  Updated centroids are renormalized.
    min_duration_sec:
        Refuse provided audio shorter than this before calling the embedder.
    min_rms:
        Refuse audio whose RMS sample amplitude is below this threshold.
        Zero disables the energy gate.
    label_template:
        Format string with ``{n}`` for the 1-based speaker display number.
        It does not affect stable IDs such as ``spk-1``.
    enabled:
        If false, calls return immediately with reason ``disabled`` and do not
        learn.  The property can be toggled at runtime.
    dropout:
        Probability in [0, 1] of hiding an otherwise valid output for one call.
        Learning still happens before the draw.  Default zero is deterministic.
    rng:
        Optional ``random.Random``-like object with ``random()``.  Useful for a
        reproducible dropout stream in tests.  Not part of persisted state.

    Notes
    -----
    Online clustering has no way to know that a first utterance belongs to an
    as-yet unseen voice: a below-threshold utterance creates a new speaker if
    capacity remains.  Tune ``threshold`` and ``margin`` for the actual audio
    domain.  Overlapped speech is not separated.
    """

    def __init__(
        self,
        embedder: Any | None = None,
        *,
        threshold: float = 0.5,
        max_speakers: int = 8,
        margin: float = 0.03,
        ema_alpha: float | None = 0.1,
        min_duration_sec: float = 0.5,
        min_rms: float = 1e-4,
        label_template: str = "说话人 {n}",
        enabled: bool = True,
        dropout: float = 0.0,
        rng: Any | None = None,
    ) -> None:
        threshold_value = _number(threshold, "threshold")
        if not -1.0 <= threshold_value <= 1.0:
            raise ValueError("threshold must be between -1 and 1")

        if isinstance(max_speakers, bool) or not isinstance(max_speakers, (int, np.integer)):
            raise TypeError("max_speakers must be an integer")
        if max_speakers < 1:
            raise ValueError("max_speakers must be at least 1")

        margin_value = _number(margin, "margin")
        if margin_value < 0.0:
            raise ValueError("margin must not be negative")

        if ema_alpha is None:
            alpha: float | None = None
        else:
            alpha = _number(ema_alpha, "ema_alpha")
            if not 0.0 <= alpha <= 1.0:
                raise ValueError("ema_alpha must be between 0 and 1, or None")

        duration_value = _number(min_duration_sec, "min_duration_sec")
        if duration_value < 0.0:
            raise ValueError("min_duration_sec must not be negative")
        rms_value = _number(min_rms, "min_rms")
        if rms_value < 0.0:
            raise ValueError("min_rms must not be negative")
        if not isinstance(label_template, str):
            raise TypeError("label_template must be a string")
        # A template without a changing number would give every speaker the
        # same visible label.  Validate two examples, not just the first.
        if (
            not _format_display(label_template, 1)
            or _format_display(label_template, 1) == _format_display(label_template, 2)
        ):
            raise ValueError("label_template must produce distinct labels for speakers 1 and 2")
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool")
        dropout_value = _validate_dropout(dropout)
        if rng is None:
            rng = random.Random()
        elif not callable(getattr(rng, "random", None)):
            raise TypeError("rng must provide a callable random() method")

        self._embedder = embedder
        self._threshold = threshold_value
        self._max_speakers = int(max_speakers)
        self._margin = margin_value
        self._ema_alpha = alpha
        self._min_duration_sec = duration_value
        self._min_rms = rms_value
        self._label_template = label_template
        self._enabled = enabled
        self._dropout = dropout_value
        self._rng = rng

        self._lock = threading.RLock()
        self._ids: list[str] = []
        self._centroids: list[np.ndarray] = []
        self._next_index = 1
        self._counts = {name: 0 for name in _OUTCOMES}

    # ---------------------------- configuration ----------------------------
    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def max_speakers(self) -> int:
        return self._max_speakers

    @property
    def margin(self) -> float:
        return self._margin

    @property
    def ema_alpha(self) -> float | None:
        return self._ema_alpha

    @property
    def min_duration_sec(self) -> float:
        return self._min_duration_sec

    @property
    def min_rms(self) -> float:
        return self._min_rms

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("enabled must be a bool")
        with self._lock:
            self._enabled = value

    @property
    def dropout(self) -> float:
        with self._lock:
            return self._dropout

    @dropout.setter
    def dropout(self, value: float) -> None:
        checked = _validate_dropout(value)
        with self._lock:
            self._dropout = checked

    # ------------------------------- read-only ------------------------------
    @property
    def speaker_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._ids)

    def __len__(self) -> int:
        with self._lock:
            return len(self._centroids)

    @property
    def stats(self) -> dict[str, int]:
        """Return a copy of per-outcome counts plus derived totals."""

        with self._lock:
            result = {name: self._counts[name] for name in _OUTCOMES}
            calls = sum(self._counts.values())
            labeled = self._counts["assigned"] + self._counts["created"]
            result.update(
                calls=calls,
                labeled=labeled,
                unlabeled=calls - labeled,
                speakers=len(self._centroids),
            )
            return result

    # ------------------------------ result helpers --------------------------
    def _refuse(self, reason: str) -> SpeakerLabel:
        self._counts[reason] += 1
        return SpeakerLabel(None, None, None, False, reason)

    def _visible_label(self, index: int, score: float | None, created: bool) -> SpeakerLabel:
        reason = "created" if created else "assigned"
        if self._dropout > 0.0 and self._rng.random() < self._dropout:
            self._counts["dropped"] += 1
            return SpeakerLabel(None, None, None, False, "dropped")
        self._counts[reason] += 1
        return SpeakerLabel(
            self._ids[index],
            _format_display(self._label_template, index + 1),
            score,
            created,
            reason,
        )

    def _create(self, vector: np.ndarray) -> SpeakerLabel:
        index = len(self._centroids)
        speaker_id = f"spk-{self._next_index}"
        self._ids.append(speaker_id)
        self._centroids.append(vector.copy())
        self._next_index += 1
        return self._visible_label(index, None, True)

    # -------------------------------- labeling ------------------------------
    def label(
        self,
        audio: Any | None = None,
        *,
        sample_rate: float = 16000,
        embedding: Any | None = None,
    ) -> SpeakerLabel:
        """Label one finalized utterance, or return an unlabeled result.

        If ``embedding`` is not ``None`` it takes priority and ``audio`` is not
        inspected or embedded.  Otherwise ``audio`` must be a complete mono,
        1-D normalized float utterance.  The entire operation is serialized by
        an RLock, which also makes concurrent calls on one tracker safe.

        Refusing a label never mutates a centroid.  A visible new assignment
        may EMA-update a centroid; dropout draws only after that update and
        hides only the returned label.  Disabled calls neither extract nor
        learn.  See the class and module docstrings for policy details.
        """

        with self._lock:
            if not self._enabled:
                return self._refuse("disabled")

            if embedding is not None:
                vector = normalize_embedding(embedding)
                if vector is None:
                    return self._refuse("invalid_embedding")
            else:
                if audio is None:
                    raise ValueError("label() requires audio or embedding")

                sr = _coerce_sample_rate(sample_rate)
                wave = _prepare_waveform(audio)
                if sr is None or wave is None:
                    return self._refuse("invalid_audio")
                if wave.size / sr < self._min_duration_sec:
                    return self._refuse("too_short")
                rms = float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))
                if rms < self._min_rms:
                    return self._refuse("silent_audio")
                if self._embedder is None:
                    return self._refuse("embedding_unavailable")
                try:
                    raw = self._embedder.extract(wave, sample_rate=sr)
                except Exception:  # noqa: BLE001 - labels are best-effort
                    raw = None
                if raw is None:
                    return self._refuse("embedding_unavailable")
                vector = normalize_embedding(raw)
                if vector is None:
                    return self._refuse("invalid_embedding")

            if not self._centroids:
                return self._create(vector)
            if vector.shape[0] != self._centroids[0].shape[0]:
                return self._refuse("dimension_mismatch")

            # Dot product is cosine similarity: both vectors have unit L2 norm.
            scores = [float(np.dot(centroid, vector)) for centroid in self._centroids]
            best_index = 0
            best_score = scores[0]
            for index in range(1, len(scores)):
                if scores[index] > best_score:       # exact ties keep older ID
                    best_index = index
                    best_score = scores[index]

            if best_score >= self._threshold:
                if len(scores) > 1:
                    second_score = max(
                        score for index, score in enumerate(scores) if index != best_index
                    )
                    if best_score - second_score < self._margin:
                        return self._refuse("ambiguous")
                alpha = self._ema_alpha
                if alpha is not None and alpha > 0.0:
                    old = self._centroids[best_index]
                    blended = normalize_embedding((1.0 - alpha) * old + alpha * vector)
                    if blended is not None:
                        self._centroids[best_index] = blended
                score = max(-1.0, min(1.0, best_score))
                return self._visible_label(best_index, score, False)

            if len(self._centroids) >= self._max_speakers:
                return self._refuse("max_speakers")
            return self._create(vector)

    # -------------------------- lifecycle / persistence ----------------------
    def reset(self) -> None:
        """Forget all speakers, IDs, and counters; the next ID is ``spk-1``.

        The configured policy, embedder, and dropout RNG stream are retained.
        """

        with self._lock:
            self._ids.clear()
            self._centroids.clear()
            self._next_index = 1
            for name in _OUTCOMES:
                self._counts[name] = 0

    def to_state(self) -> dict[str, Any]:
        """Return JSON-serializable learned state (no audio and no statistics)."""

        with self._lock:
            return {
                "version": 1,
                "next_index": self._next_index,
                "speakers": [
                    {"id": speaker_id, "centroid": [float(value) for value in centroid]}
                    for speaker_id, centroid in zip(self._ids, self._centroids)
                ],
            }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Atomically replace learned state from :meth:`to_state` output.

        Invalid state raises ``ValueError`` without changing the tracker.
        Policy settings (threshold, margin, EMA, limits, labels, enable,
        dropout) are owned by this instance; statistics are session-local and
        reset on a successful load.  Centroid order is creation order.
        """

        if not isinstance(state, Mapping):
            raise ValueError("invalid speaker tracker state: expected a mapping")
        version = state.get("version")
        if isinstance(version, bool) or version != 1:
            raise ValueError("invalid speaker tracker state: unsupported version")
        next_index = state.get("next_index")
        if isinstance(next_index, bool) or not isinstance(next_index, int) or next_index < 1:
            raise ValueError("invalid speaker tracker state: bad next_index")
        speakers = state.get("speakers")
        if not isinstance(speakers, (list, tuple)):
            raise ValueError("invalid speaker tracker state: speakers must be a list")
        if len(speakers) > self._max_speakers:
            raise ValueError("invalid speaker tracker state: more speakers than max_speakers")
        if next_index != len(speakers) + 1:
            raise ValueError("invalid speaker tracker state: next_index is inconsistent")

        restored_ids: list[str] = []
        restored_centroids: list[np.ndarray] = []
        expected_dim: int | None = None
        for position, entry in enumerate(speakers, start=1):
            if not isinstance(entry, Mapping):
                raise ValueError("invalid speaker tracker state: speaker entry must be a mapping")
            speaker_id = entry.get("id")
            if not isinstance(speaker_id, str):
                raise ValueError("invalid speaker tracker state: bad speaker id")
            match = _SPEAKER_ID_RE.fullmatch(speaker_id)
            if match is None or int(match.group(1)) != position:
                raise ValueError("invalid speaker tracker state: ids must be spk-1, spk-2, ... in order")
            centroid = normalize_embedding(entry.get("centroid"))
            if centroid is None:
                raise ValueError("invalid speaker tracker state: bad centroid")
            if expected_dim is None:
                expected_dim = int(centroid.shape[0])
            elif centroid.shape[0] != expected_dim:
                raise ValueError("invalid speaker tracker state: centroid dimensions differ")
            restored_ids.append(speaker_id)
            restored_centroids.append(centroid)

        with self._lock:
            self._ids = restored_ids
            self._centroids = restored_centroids
            self._next_index = next_index
            for name in _OUTCOMES:
                self._counts[name] = 0

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any],
        embedder: Any | None = None,
        *,
        threshold: float = 0.5,
        max_speakers: int = 8,
        margin: float = 0.03,
        ema_alpha: float | None = 0.1,
        min_duration_sec: float = 0.5,
        min_rms: float = 1e-4,
        label_template: str = "说话人 {n}",
        enabled: bool = True,
        dropout: float = 0.0,
        rng: Any | None = None,
    ) -> SpeakerTracker:
        """Build a tracker from saved state with caller-owned policy settings."""

        tracker = cls(
            embedder,
            threshold=threshold,
            max_speakers=max_speakers,
            margin=margin,
            ema_alpha=ema_alpha,
            min_duration_sec=min_duration_sec,
            min_rms=min_rms,
            label_template=label_template,
            enabled=enabled,
            dropout=dropout,
            rng=rng,
        )
        tracker.load_state(state)
        return tracker


def _validate_dropout(value: Any) -> float:
    result = _number(value, "dropout")
    if not 0.0 <= result <= 1.0:
        raise ValueError("dropout must be between 0 and 1")
    return result


# ================================ sherpa adapter ============================
def _default_models_dir() -> Path:
    return Path(__file__).resolve().with_name("models-speaker")


def find_speaker_model(
    model_path: str | Path | None = None,
    *,
    models_dir: str | Path | None = None,
) -> Path | None:
    """Choose an existing model file deterministically, without downloading.

    An explicit ``model_path`` is authoritative: if it is missing, no fallback
    is attempted.  Otherwise the preferred multilingual CAM++ filename is used
    when present in ``models_dir`` (default: sibling ``models-speaker``).
    Any remaining top-level ``*.onnx`` fallback is sorted by filename, not by
    modification time or environment variables.
    """

    if model_path is not None:
        try:
            candidate = Path(model_path).expanduser()
            if candidate.is_file():
                return candidate
        except (TypeError, ValueError, OSError):
            pass
        return None

    try:
        base = _default_models_dir() if models_dir is None else Path(models_dir).expanduser()
        if not base.is_dir():
            return None
        primary = base / DEFAULT_MODEL_FILENAME
        if primary.is_file():
            return primary
        candidates = sorted(
            (entry for entry in base.glob("*.onnx") if entry.is_file()),
            key=lambda entry: entry.name,
        )
        return candidates[0] if candidates else None
    except (TypeError, ValueError, OSError):
        return None


class SherpaSpeakerEmbedder:
    """Lazy adapter for sherpa-onnx pretrained speaker embedding extraction.

    Construction only validates configuration and discovers a model file.  It
    deliberately does not raise for a missing dependency, missing model, or
    model load failure: :meth:`load` returns false and records the reason.
    :meth:`extract` returns ``None`` in those cases, so caller code can emit no
    labels and carry on.  Programmer configuration errors (for example
    ``num_threads=0``) raise at construction.

    This class logs nothing.  It holds one extractor and serializes access to
    it with an RLock; there is no background thread, queue, or chunk buffer.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        models_dir: str | Path | None = None,
        num_threads: int = 1,
        provider: str = "cpu",
        debug: bool = False,
    ) -> None:
        if isinstance(num_threads, bool) or not isinstance(num_threads, (int, np.integer)):
            raise TypeError("num_threads must be an integer")
        if num_threads < 1:
            raise ValueError("num_threads must be at least 1")
        if not isinstance(provider, str) or not provider:
            raise TypeError("provider must be a non-empty string")
        if not isinstance(debug, bool):
            raise TypeError("debug must be a bool")

        self._lock = threading.RLock()
        self._num_threads = int(num_threads)
        self._provider = provider
        self._debug = debug
        self._extractor: Any | None = None
        self._dim: int | None = None
        self._last_error: str | None = None
        self._model_path = find_speaker_model(model_path, models_dir=models_dir)
        if self._model_path is not None:
            self._unavailable_reason: str | None = None
        else:
            self._unavailable_reason = self._not_found_reason(model_path, models_dir)

    @staticmethod
    def _not_found_reason(model_path: str | Path | None, models_dir: str | Path | None) -> str:
        if model_path is not None:
            return f"speaker embedding model not found: {model_path}"
        base = _default_models_dir() if models_dir is None else Path(models_dir)
        # Do not let an unprintable/non-path-like caller value break diagnostics.
        try:
            return f"speaker embedding model not found in: {base}"
        except Exception:  # noqa: BLE001
            return "speaker embedding model not found"

    @property
    def model_path(self) -> Path | None:
        """Discovered model file, or ``None`` when discovery failed."""

        return self._model_path

    @property
    def available(self) -> bool:
        """Whether a model was discovered and has not failed to load."""

        with self._lock:
            return self._model_path is not None and self._unavailable_reason is None

    @property
    def ready(self) -> bool:
        """Whether the extractor has actually been loaded successfully."""

        with self._lock:
            return self._extractor is not None

    @property
    def dim(self) -> int | None:
        with self._lock:
            return self._dim

    @property
    def unavailable_reason(self) -> str | None:
        with self._lock:
            return self._unavailable_reason

    @property
    def last_error(self) -> str | None:
        """Most recent load/extraction error (never contains raw audio)."""

        with self._lock:
            return self._last_error or self._unavailable_reason

    def _fail_load(self, reason: str) -> bool:
        self._extractor = None
        self._dim = None
        self._unavailable_reason = reason
        self._last_error = reason
        return False

    def load(self) -> bool:
        """Load the ONNX extractor once.  Never raises for unavailable models."""

        with self._lock:
            if self._extractor is not None:
                return True
            if self._unavailable_reason is not None or self._model_path is None:
                return False
            try:
                import sherpa_onnx  # optional and deliberately lazy

                config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self._model_path),
                    num_threads=self._num_threads,
                    debug=self._debug,
                    provider=self._provider,
                )
                if not config.validate():
                    raise ValueError("invalid speaker embedding model configuration")
                extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
                dim = int(extractor.dim)
                if dim <= 0:
                    raise ValueError("speaker embedding model returned an invalid dimension")
            except Exception as exc:  # noqa: BLE001 - optional feature must degrade cleanly
                return self._fail_load(f"{type(exc).__name__}: {exc}")
            self._extractor = extractor
            self._dim = dim
            self._last_error = None
            return True

    def extract(self, audio: Any, sample_rate: float = 16000) -> np.ndarray | None:
        """Return a unit-L2 float32 embedding for one complete utterance.

        ``audio`` must be a non-empty, finite, mono 1-D float waveform in the
        normalized PCM range [-1, 1].  The input array is not modified.
        Invalid audio, unavailable models, and extraction failures return
        ``None``.  ``last_error`` records only an error description.
        """

        with self._lock:
            if not self.load():
                return None
            sr = _coerce_sample_rate(sample_rate)
            wave = _prepare_waveform(audio)
            if sr is None or wave is None:
                self._last_error = "invalid audio input"
                return None
            try:
                stream = self._extractor.create_stream()
                stream.accept_waveform(sr, wave)
                stream.input_finished()
                if not self._extractor.is_ready(stream):
                    self._last_error = "audio is too short for the speaker embedding model"
                    return None
                raw = self._extractor.compute(stream)
            except Exception as exc:  # noqa: BLE001 - extraction is best-effort
                self._last_error = f"{type(exc).__name__}: {exc}"
                return None
            vector = normalize_embedding(raw)
            if vector is None:
                self._last_error = "speaker embedding model returned an invalid embedding"
                return None
            self._last_error = None
            return vector.astype(np.float32, copy=False)


def create_speaker_embedder(
    model_path: str | Path | None = None,
    *,
    models_dir: str | Path | None = None,
    num_threads: int = 1,
    provider: str = "cpu",
    debug: bool = False,
) -> SherpaSpeakerEmbedder:
    """Deterministically construct the optional sherpa speaker embedder.

    No dependency import, file download, logging setup, or model load happens
    here.  A missing model still returns an embedder, with ``available=False``
    and an explanatory ``unavailable_reason``; the caller can attach it to a
    tracker and naturally get unlabeled results instead of a startup failure.
    """

    return SherpaSpeakerEmbedder(
        model_path,
        models_dir=models_dir,
        num_threads=num_threads,
        provider=provider,
        debug=debug,
    )
