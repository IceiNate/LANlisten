r"""Offline policy tests, plus opt-in checks against the real pretrained model.

The core tests need only numpy and pytest.  If the optional CAM++ weights are
present, an automatic smoke test loads the real model.  A more expensive
accuracy check is opt-in via LANLISTEN_SPEAKER_EVAL_MANIFEST, a JSON mapping
of speaker names to finalized WAV paths (see the last test).

Run from the repository:

    .\.venv\Scripts\python.exe -m pytest tests/test_speaker_id.py -q
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import speaker_id as sid  # noqa: E402
from speaker_id import (  # noqa: E402
    DEFAULT_MODEL_FILENAME,
    SherpaSpeakerEmbedder,
    SpeakerLabel,
    SpeakerTracker,
    create_speaker_embedder,
    find_speaker_model,
    normalize_embedding,
)


def vec(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def cosine(a, b) -> float:
    return float(np.dot(a, b))


class FakeAudioEmbedder:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def extract(self, audio, *, sample_rate=16000):
        self.calls.append((sample_rate, int(audio.shape[0]), audio.copy()))
        # Also prove that changing a supplied array cannot mutate caller data.
        audio[0] = 123.0
        if not self.outputs:
            raise AssertionError("unexpected embedding extraction")
        return self.outputs.pop(0)


class SequenceRandom:
    def __init__(self, values):
        self.values = list(values)

    def random(self):
        return self.values.pop(0)


# ------------------------------ vector normalization ------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ([3, 4], [0.6, 0.8]),
        ([-6, 8], [-0.6, 0.8]),
        ([1e-300, 1e-300], [math.sqrt(0.5), math.sqrt(0.5)]),
        ([1e300, 1e300], [math.sqrt(0.5), math.sqrt(0.5)]),
        (np.array([True, False]), None),
    ],
)
def test_normalize_embedding_scale(raw, expected):
    original = copy.deepcopy(raw)
    result = normalize_embedding(raw)
    if expected is None:
        assert result is None
        return
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    assert float(np.linalg.norm(result)) == pytest.approx(1.0)
    if isinstance(raw, np.ndarray):
        np.testing.assert_array_equal(raw, original)


def test_normalize_integer_and_unit_vectors():
    result = normalize_embedding(np.array([3, 4], dtype=np.int16))
    assert result is not None and result.dtype == np.float64
    np.testing.assert_allclose(result, [0.6, 0.8])
    unit = normalize_embedding(vec([1, 2, 3]))
    again = normalize_embedding(unit)
    np.testing.assert_allclose(again, unit, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        [0, 0],
        [float("nan"), 1],
        [float("inf"), 1],
        [[1, 0]],
        ["1", "0"],
        [1 + 2j],
        [None, 1],
        {"x": 1},
    ],
)
def test_normalize_rejects_unusable_vectors(bad):
    assert normalize_embedding(bad) is None


# ------------------------------- tracker policy -----------------------------
def test_creation_then_exact_threshold_is_inclusive():
    tracker = SpeakerTracker(threshold=0.8, margin=0.03, ema_alpha=None)
    assert tracker.speaker_ids == () and len(tracker) == 0
    first = tracker.label(embedding=vec([7, 0]))
    assert first == SpeakerLabel("spk-1", "说话人 1", None, True, "created")
    assert first.score is None
    assert tracker.speaker_ids == ("spk-1",)

    accepted = tracker.label(embedding=vec([0.8, 0.6]))
    assert accepted.speaker_id == "spk-1" and accepted.created is False
    assert accepted.reason == "assigned"
    assert accepted.score == pytest.approx(0.8)
    assert accepted.display == "说话人 1"
    assert len(tracker) == 1
    assert tracker.stats["assigned"] == 1
    assert tracker.stats["created"] == 1


def test_below_threshold_when_full_is_refused_without_mutating():
    tracker = SpeakerTracker(
        threshold=0.8, max_speakers=1, margin=0.03, ema_alpha=0.9
    )
    tracker.label(embedding=vec([1, 0]))
    before = copy.deepcopy(tracker.to_state())
    result = tracker.label(embedding=vec([0.79, math.sqrt(1.0 - 0.79**2)]))
    assert result == SpeakerLabel(None, None, None, False, "max_speakers")
    assert tracker.to_state() == before
    assert tracker.stats["max_speakers"] == 1
    # A familiar voice is still recognized after the refusal.
    recognized = tracker.label(embedding=vec([1, 0]))
    assert recognized.speaker_id == "spk-1" and recognized.score == pytest.approx(1.0)


def test_creation_order_stable_ids_and_tie_prefers_older_speaker():
    tracker = SpeakerTracker(threshold=0.5, margin=0.0, ema_alpha=None)
    first = tracker.label(embedding=vec([2, 0, 0]))
    second = tracker.label(embedding=vec([0, 2, 0]))
    assert (first.speaker_id, second.speaker_id) == ("spk-1", "spk-2")
    assert (first.display, second.display) == ("说话人 1", "说话人 2")
    assert second.created and second.score is None
    tie = tracker.label(embedding=vec([1, 1, 0]))
    assert tie.speaker_id == "spk-1" and tie.score == pytest.approx(math.sqrt(0.5))
    assert tracker.speaker_ids == ("spk-1", "spk-2")
    assert len(tracker) == 2
    assert tracker.stats["ambiguous"] == 0
    assert tracker.stats["assigned"] == 1


def test_margin_refuses_ambiguous_even_when_space_remains():
    tracker = SpeakerTracker(threshold=0.5, max_speakers=4, margin=0.03, ema_alpha=None)
    tracker.label(embedding=vec([1, 0, 0]))
    tracker.label(embedding=vec([0, 1, 0]))
    before = tracker.to_state()
    ambiguous = tracker.label(embedding=vec([1, 1, 0]))
    assert ambiguous == SpeakerLabel(None, None, None, False, "ambiguous")
    assert tracker.to_state() == before
    assert len(tracker) == 2
    # A clear best match still passes with the same margin.
    clear = tracker.label(embedding=vec([1, 0.1, 0]))
    assert clear.speaker_id == "spk-1" and clear.reason == "assigned"
    assert tracker.stats["ambiguous"] == 1
    assert tracker.stats["assigned"] == 1
    assert tracker.stats["created"] == 2


def test_ema_updates_centroid_and_returns_pre_update_score():
    raw = vec([1, 0])
    tracker = SpeakerTracker(threshold=0.5, margin=0.0, ema_alpha=0.25)
    tracker.label(embedding=raw)
    candidate = vec([0.8, 0.6])  # already normalized
    result = tracker.label(embedding=candidate)
    assert result.speaker_id == "spk-1" and result.score == pytest.approx(0.8)
    updated = vec(tracker.to_state()["speakers"][0]["centroid"])
    expected = normalize_embedding(0.75 * vec([1, 0]) + 0.25 * candidate)
    np.testing.assert_allclose(updated, expected, atol=1e-15)
    assert float(np.linalg.norm(updated)) == pytest.approx(1.0)
    assert tracker.speaker_ids == ("spk-1",)
    # The next match sees the updated centroid, not the original enrollment.
    again = tracker.label(embedding=candidate)
    assert again.speaker_id == "spk-1"
    assert again.score == pytest.approx(cosine(expected, candidate))
    assert again.score > 0.8

    frozen = SpeakerTracker(threshold=0.5, margin=0.0, ema_alpha=0.0)
    frozen.label(embedding=raw)
    original_centroid = frozen.to_state()["speakers"][0]["centroid"]
    assert frozen.label(embedding=candidate).speaker_id == "spk-1"
    assert frozen.to_state()["speakers"][0]["centroid"] == original_centroid


def test_repeated_drift_can_be_followed_only_when_ema_is_enabled():
    angles = [math.radians(8 * index) for index in range(13)]
    samples = [vec([math.cos(theta), math.sin(theta)]) for theta in angles]

    adaptive = SpeakerTracker(threshold=0.95, margin=0, ema_alpha=0.5)
    frozen = SpeakerTracker(threshold=0.95, margin=0, ema_alpha=0)
    for index, sample in enumerate(samples):
        adaptive_result = adaptive.label(embedding=sample)
        assert adaptive_result.created is (index == 0)
        frozen.label(embedding=sample)
    assert adaptive.speaker_ids == ("spk-1",)
    assert len(adaptive) == 1 and adaptive.stats["assigned"] == len(samples) - 1
    # The frozen centroid eventually loses the original voice as it drifts.
    assert frozen.stats["created"] >= 2
    assert len(frozen) >= 2


def test_max_speakers_refuses_new_voice_but_keeps_recognizing_old_ones():
    tracker = SpeakerTracker(
        threshold=0.8, max_speakers=2, margin=0.03, ema_alpha=0.2
    )
    tracker.label(embedding=vec([1, 0, 0]))
    tracker.label(embedding=vec([0, 1, 0]))
    before = copy.deepcopy(tracker.to_state())
    assert tracker.label(embedding=vec([0, 0, 1])).reason == "max_speakers"
    assert tracker.to_state() == before
    assert tracker.speaker_ids == ("spk-1", "spk-2")
    assert len(tracker) == 2
    known = tracker.label(embedding=vec([0, 1, 0]))
    assert known.speaker_id == "spk-2" and known.score == pytest.approx(1.0)
    assert known.created is False
    # No spk-3 is reserved by the refused call; IDs expose only actual clusters.
    assert "spk-3" not in tracker.speaker_ids
    assert tracker.stats["max_speakers"] == 1
    assert tracker.stats["speakers"] == 2


# --------------------------- audio gates and embedding ----------------------
def test_short_audio_is_refused_before_embedding_and_exact_minimum_is_allowed():
    embedder = FakeAudioEmbedder([[1, 0], [1, 0]])
    tracker = SpeakerTracker(embedder, threshold=0.8, min_duration_sec=0.5, min_rms=1e-4)
    audio = np.full(7840, 0.1, dtype=np.float32)
    assert tracker.label(audio, sample_rate=16000).reason == "too_short"
    assert embedder.calls == [] and len(tracker) == 0
    # A low sample rate uses the supplied, real rate rather than assuming 16 kHz.
    accepted = tracker.label(np.full(4000, 0.1, dtype=np.float32), sample_rate=8000)
    assert accepted.speaker_id == "spk-1"
    assert len(embedder.calls) == 1 and embedder.calls[0][:2] == (8000, 4000)
    assert tracker.label(audio, sample_rate=16000).reason == "too_short"
    assert tracker.stats["too_short"] == 2
    assert tracker.stats["created"] == 1 and tracker.stats["assigned"] == 0


def test_caller_audio_is_not_mutated_by_adapter_bridge():
    original = np.full(8000, 0.1, dtype=np.float32)
    before = original.copy()
    tracker = SpeakerTracker(FakeAudioEmbedder([[1, 0]]))
    assert tracker.label(original).speaker_id == "spk-1"
    np.testing.assert_array_equal(original, before)


@pytest.mark.parametrize(
    "sample_rate", [0, -16000, float("nan"), float("inf"), True, None, "16000"]
)
def test_invalid_sample_rate_is_refused(sample_rate):
    embedder = FakeAudioEmbedder([])
    tracker = SpeakerTracker(embedder, min_duration_sec=0.0)
    result = tracker.label(np.ones(20, dtype=np.float32) * 0.1, sample_rate=sample_rate)
    assert result.reason == "invalid_audio" and result.speaker_id is None
    assert embedder.calls == [] and len(tracker) == 0


@pytest.mark.parametrize(
    "bad_audio",
    [
        np.array([], dtype=np.float32),
        np.zeros((1600, 2), dtype=np.float32),
        np.ones(1600, dtype=np.int16),
        np.ones(1600, dtype=np.float64) * (1 + 1j),
        np.array([float("nan")] + [0.1] * 1599, dtype=np.float32),
        np.array([float("inf")] + [0.1] * 1599, dtype=np.float32),
        np.array([1e300] + [0.1] * 1599, dtype=np.float64),
        ["audio"],
    ],
)
def test_invalid_audio_is_refused_not_embedded(bad_audio):
    embedder = FakeAudioEmbedder([])
    tracker = SpeakerTracker(embedder, min_duration_sec=0.0)
    assert tracker.label(bad_audio).reason == "invalid_audio"
    assert embedder.calls == [] and len(tracker) == 0


def test_silence_and_low_rms_are_refused():
    embedder = FakeAudioEmbedder([[1, 0]])
    tracker = SpeakerTracker(embedder, min_rms=1e-4, min_duration_sec=0.5)
    assert tracker.label(np.zeros(8000, dtype=np.float32)).reason == "silent_audio"
    assert tracker.label(np.full(8000, 5e-5, dtype=np.float32)).reason == "silent_audio"
    assert embedder.calls == [] and len(tracker) == 0
    assert tracker.stats["silent_audio"] == 2
    # RMS gate can be explicitly disabled; the embedder then gets the audio.
    ungated = SpeakerTracker(embedder, min_rms=0.0, min_duration_sec=0.5, threshold=0.8)
    assert ungated.label(np.zeros(8000, dtype=np.float32)).speaker_id == "spk-1"
    assert len(embedder.calls) == 1


def test_no_embedder_missing_vector_and_cached_embedding_priority():
    no_model = SpeakerTracker(min_duration_sec=0.5)
    wave = np.full(8000, 0.1, dtype=np.float32)
    assert no_model.label(wave).reason == "embedding_unavailable"
    assert no_model.label(wave, embedding=[1, 0]).speaker_id == "spk-1"
    # Cached vectors do not inspect audio: useful when the caller already ran
    # extraction on the finalized sentence, and tested explicitly as precedence.
    assert no_model.label(None, sample_rate=-1, embedding=[0, 1]).speaker_id == "spk-2"
    assert len(no_model) == 2
    with pytest.raises(ValueError, match="requires audio or embedding"):
        no_model.label()
    assert no_model.stats["invalid_audio"] == 0
    assert no_model.stats["embedding_unavailable"] == 1


@pytest.mark.parametrize("bad", [[float("nan"), 1], [0, 0], ["x"], [[1, 0]], 1])
def test_invalid_cached_or_returned_embedding_is_refused(bad):
    cached = SpeakerTracker()
    result = cached.label(embedding=bad)
    assert result.reason == "invalid_embedding" and result.speaker_id is None
    assert len(cached) == 0

    class BadEmbedder:
        def extract(self, audio, *, sample_rate=16000):
            return bad

    returned = SpeakerTracker(BadEmbedder())
    wave = np.full(8000, 0.1, dtype=np.float32)
    assert returned.label(wave).reason == "invalid_embedding"
    assert len(returned) == 0


def test_embedder_exception_and_none_are_nonfatal():
    class Boom:
        def extract(self, audio, *, sample_rate=16000):
            raise RuntimeError("simulated optional backend failure")

    wave = np.full(8000, 0.1, dtype=np.float32)
    for embedder in (Boom(), FakeAudioEmbedder([None])):
        tracker = SpeakerTracker(embedder)
        result = tracker.label(wave)
        assert result.reason == "embedding_unavailable" and result.speaker_id is None
        assert len(tracker) == 0
        # There is no guess or heuristic fallback; the next call can still work.
        assert tracker.label(wave, embedding=[1, 0]).speaker_id == "spk-1"


def test_dimension_mismatch_is_refused_after_an_enrolled_dimension_exists():
    tracker = SpeakerTracker(threshold=0.8)
    tracker.label(embedding=[1, 0])
    before = tracker.to_state()
    assert tracker.label(embedding=[1, 0, 0]).reason == "dimension_mismatch"
    assert tracker.to_state() == before
    assert tracker.stats["dimension_mismatch"] == 1


# ------------------------------ policy controls -----------------------------
def test_enabled_false_short_circuits_extraction_learning_and_counters():
    embedder = FakeAudioEmbedder([[1, 0]])
    tracker = SpeakerTracker(embedder, enabled=False)
    wave = np.full(8000, 0.1, dtype=np.float32)
    assert tracker.label(wave).reason == "disabled"
    assert tracker.label(wave, embedding=[1, 0]).reason == "disabled"
    assert embedder.calls == [] and len(tracker) == 0
    assert tracker.stats["disabled"] == 2 and tracker.stats["calls"] == 2
    assert tracker.stats["labeled"] == 0 and tracker.stats["unlabeled"] == 2

    tracker.enabled = True
    assert tracker.label(wave).speaker_id == "spk-1"
    assert len(embedder.calls) == 1
    tracker.enabled = False
    assert tracker.label(wave, embedding=[1, 0]).reason == "disabled"
    assert len(tracker) == 1 and tracker.stats["assigned"] == 0
    with pytest.raises(TypeError, match="bool"):
        tracker.enabled = 1
    assert tracker.enabled is False


def test_dropout_hides_label_after_learning_and_does_not_draw_on_refusal():
    rng = SequenceRandom([0.99, 0.0])
    tracker = SpeakerTracker(
        threshold=0.8, max_speakers=2, ema_alpha=None, dropout=0.5, rng=rng
    )
    first = tracker.label(embedding=[1, 0])
    assert first.speaker_id == "spk-1" and first.created
    # Refusals do not consume the RNG stream.
    assert tracker.label(np.zeros(10, dtype=np.float32)).reason == "too_short"
    second = tracker.label(embedding=[0, 1])
    assert second == SpeakerLabel(None, None, None, False, "dropped")
    assert len(tracker) == 2 and tracker.speaker_ids == ("spk-1", "spk-2")
    assert rng.values == []
    stats = tracker.stats
    assert stats["created"] == 1 and stats["dropped"] == 1
    assert stats["too_short"] == 1
    assert stats["calls"] == 3 and stats["labeled"] == 1 and stats["unlabeled"] == 2
    assert stats["speakers"] == 2
    # With dropout off the hidden speaker is immediately recognizable.
    tracker.dropout = 0.0
    recovered = tracker.label(embedding=[0, 1])
    assert recovered.speaker_id == "spk-2" and recovered.created is False
    assert recovered.score == pytest.approx(1.0)


def test_dropout_one_never_emits_label_even_for_known_voice():
    tracker = SpeakerTracker(dropout=1.0)
    for value in ([1, 0], [1, 0], [0, 1], [0, 1]):
        result = tracker.label(embedding=value)
        assert result.speaker_id is None and result.display is None
        assert result.reason == "dropped" and result.created is False
        assert result.score is None
    assert len(tracker) == 2
    stats = tracker.stats
    assert stats["created"] == 0 and stats["assigned"] == 0
    assert stats["dropped"] == 4 and stats["labeled"] == 0 and stats["unlabeled"] == 4


def test_stats_are_isolated_copies_and_counters_cover_every_outcome():
    tracker = SpeakerTracker(threshold=0.9)
    tracker.label(embedding=[1, 0])
    snapshot = tracker.stats
    snapshot["created"] = 999
    snapshot["calls"] = 999
    assert tracker.stats["created"] == 1 and tracker.stats["calls"] == 1
    assert set(tracker.stats) == {
        "assigned", "created", "dropped", "ambiguous", "max_speakers", "too_short",
        "silent_audio", "invalid_audio", "embedding_unavailable", "invalid_embedding",
        "dimension_mismatch", "disabled", "calls", "labeled", "unlabeled", "speakers",
    }
    current = tracker.stats
    assert current["calls"] == sum(current[key] for key in current if key not in {
        "calls", "labeled", "unlabeled", "speakers"
    })
    assert current["labeled"] == current["assigned"] + current["created"]
    assert current["unlabeled"] == current["calls"] - current["labeled"]
    assert current["speakers"] == len(tracker)


def test_custom_display_template_does_not_change_stable_ids():
    tracker = SpeakerTracker(label_template="客人 {n} / guest {n}", ema_alpha=None)
    result = tracker.label(embedding=[1, 0])
    assert result.speaker_id == "spk-1"
    assert result.display == "客人 1 / guest 1"
    assert tracker.speaker_ids == ("spk-1",)
    for bad_template in ("", "no field", "{missing}", "{n[", "{}"):
        with pytest.raises(ValueError):
            SpeakerTracker(label_template=bad_template)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 1.01}, {"threshold": -1.1}, {"threshold": float("nan")},
        {"max_speakers": 0}, {"max_speakers": 1.5}, {"max_speakers": True},
        {"margin": -0.01}, {"margin": float("inf")}, {"ema_alpha": 1.1},
        {"ema_alpha": -0.1}, {"min_duration_sec": -0.1}, {"min_duration_sec": float("inf")},
        {"min_rms": -1}, {"min_rms": float("nan")}, {"enabled": 1},
        {"dropout": 1.1}, {"dropout": -0.1}, {"dropout": True},
        {"label_template": 42}, {"rng": object()}, {"threshold": "0.5"},
    ],
)
def test_invalid_configuration_raises(kwargs):
    with pytest.raises((TypeError, ValueError)):
        SpeakerTracker(**kwargs)


# ---------------------------- persistence / reset ---------------------------
def test_state_roundtrip_json_restore_continues_ids_and_never_saves_audio():
    original = SpeakerTracker(threshold=0.8, max_speakers=2, margin=0.03, ema_alpha=None)
    original.label(embedding=[3, 0, 0])
    original.label(embedding=[0, 1, 0])
    state = original.to_state()
    encoded = json.dumps(state, ensure_ascii=True, allow_nan=False)
    assert set(state) == {"version", "next_index", "speakers"}
    assert state["version"] == 1 and state["next_index"] == 3
    assert set(state["speakers"][0]) == {"id", "centroid"}
    assert "stats" not in state and "rng" not in state and "audio" not in state

    restored = SpeakerTracker.from_state(
        json.loads(encoded), threshold=0.8, max_speakers=2, margin=0.03,
        ema_alpha=None,
    )
    assert restored.speaker_ids == ("spk-1", "spk-2")
    assert restored.stats["calls"] == 0
    assert restored.to_state() == state
    assigned = restored.label(embedding=[3, 0, 0])
    assert assigned.speaker_id == "spk-1" and assigned.score == pytest.approx(1.0)
    created = restored.label(embedding=[0, 0, 1])
    assert created.speaker_id is None and created.reason == "max_speakers"
    assert len(restored) == 2

    room = SpeakerTracker.from_state(state, max_speakers=3, threshold=0.8)
    third = room.label(embedding=[0, 0, 1])
    assert third.speaker_id == "spk-3" and third.created
    assert room.to_state()["next_index"] == 4
    # Restore does not alias the saved or original centroid buffers.
    state["speakers"][0]["centroid"][0] = 1e9
    assert room.to_state()["speakers"][0]["centroid"][0] != 1e9
    assert original.to_state()["speakers"][0]["centroid"][0] != 1e9


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: [],
        lambda s: s.pop("version"),
        lambda s: s.update(version=2),
        lambda s: s.update(version=True),
        lambda s: s.pop("speakers"),
        lambda s: s.update(speakers={}),
        lambda s: s.update(speakers=[s["speakers"][0]]),
        lambda s: s.update(speakers=[s["speakers"][0], s["speakers"][0]]),
        lambda s: s.update(next_index=True),
        lambda s: s.update(next_index=4),
        lambda s: s["speakers"][0].update(id="spk-2"),
        lambda s: s["speakers"][0].update(id="spk-01"),
        lambda s: s["speakers"][0].update(id=1),
        lambda s: s["speakers"].__setitem__(0, "not a mapping"),
        lambda s: s["speakers"][1].update(centroid=[0, 0]),
        lambda s: s["speakers"][1].update(centroid=[float("nan"), 1]),
        lambda s: s["speakers"][1].update(centroid=[[1, 0]]),
        lambda s: s["speakers"][1].update(centroid="bad"),
        lambda s: s["speakers"][1].update(centroid=[1, 0, 0]),
    ],
)
def test_invalid_state_is_rejected_atomically(mutate):
    tracker = SpeakerTracker(max_speakers=2)
    tracker.label(embedding=[1, 0])
    tracker.label(embedding=[0, 1])
    before = copy.deepcopy(tracker.to_state())
    bad = copy.deepcopy(before)
    replacement = mutate(bad)
    if replacement is not None:
        bad = replacement
    with pytest.raises(ValueError):
        tracker.load_state(bad)
    assert tracker.to_state() == before and tracker.speaker_ids == ("spk-1", "spk-2")


def test_restore_rejects_capacity_overflow_and_normalizes_centroids():
    saved = SpeakerTracker(max_speakers=3)
    saved.label(embedding=[1, 0])
    saved.label(embedding=[0, 1])
    state = saved.to_state()
    with pytest.raises(ValueError, match="max_speakers"):
        SpeakerTracker(max_speakers=1).load_state(state)
    state["speakers"][0]["centroid"] = [5, 0]
    restored = SpeakerTracker.from_state(state, max_speakers=3)
    assert restored.to_state()["speakers"][0]["centroid"] == [1.0, 0.0]


def test_reset_restarts_ids_and_counters_but_keeps_policy_and_rng():
    embedder = FakeAudioEmbedder([[1, 0], [0, 1], [1, 0], [0, 1]])
    tracker = SpeakerTracker(
        embedder, threshold=0.9, max_speakers=2, ema_alpha=0.2,
        dropout=0.5, rng=SequenceRandom([0.99, 0.99, 0.99, 0.99]),
    )
    tracker.label(np.full(8000, 0.1, dtype=np.float32))
    tracker.label(np.full(8000, 0.1, dtype=np.float32))
    assert tracker.speaker_ids == ("spk-1", "spk-2")
    tracker.reset()
    assert tracker.speaker_ids == () and len(tracker) == 0
    assert tracker.stats["calls"] == 0 and tracker.stats["speakers"] == 0
    assert all(value == 0 for value in tracker.stats.values())
    assert tracker.to_state() == {"version": 1, "next_index": 1, "speakers": []}
    assert (tracker.threshold, tracker.max_speakers, tracker.ema_alpha) == (0.9, 2, 0.2)
    assert tracker.dropout == 0.5 and tracker.enabled is True
    assert tracker.label(np.full(8000, 0.1, dtype=np.float32)).speaker_id == "spk-1"
    assert tracker.label(np.full(8000, 0.1, dtype=np.float32)).speaker_id == "spk-2"
    assert len(embedder.calls) == 4


# ------------------------------- model discovery ----------------------------
def test_model_discovery_is_deterministic_and_explicit_path_is_authoritative(tmp_path):
    assert find_speaker_model(models_dir=tmp_path) is None
    (tmp_path / "z-model.onnx").write_bytes(b"z")
    (tmp_path / "a-model.onnx").write_bytes(b"a")
    (tmp_path / "ignored.onnx.bin").write_bytes(b"x")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "aaa.onnx").write_bytes(b"nested")
    assert find_speaker_model(models_dir=tmp_path) == tmp_path / "a-model.onnx"
    (tmp_path / DEFAULT_MODEL_FILENAME).write_bytes(b"preferred")
    assert find_speaker_model(models_dir=tmp_path) == tmp_path / DEFAULT_MODEL_FILENAME

    other = tmp_path / "explicit.onnx"
    other.write_bytes(b"explicit")
    assert find_speaker_model(other, models_dir=tmp_path) == other
    missing = tmp_path / "missing.onnx"
    assert find_speaker_model(missing, models_dir=tmp_path) is None
    assert find_speaker_model(tmp_path, models_dir=tmp_path) is None
    assert find_speaker_model(models_dir=missing) is None


def test_factory_missing_model_is_clean_unavailable_and_does_not_fall_back(tmp_path):
    model = tmp_path / "does-not-exist.onnx"
    embedder = create_speaker_embedder(model)
    assert isinstance(embedder, SherpaSpeakerEmbedder)
    assert embedder.model_path is None
    assert embedder.available is False and embedder.ready is False
    assert embedder.dim is None
    assert "not found" in embedder.unavailable_reason
    assert str(model) in embedder.unavailable_reason
    assert embedder.load() is False
    wave = np.full(16000, 0.05, dtype=np.float32)
    assert embedder.extract(wave) is None
    assert embedder.last_error == embedder.unavailable_reason
    tracker = SpeakerTracker(embedder, min_duration_sec=0.5)
    assert tracker.label(wave).reason == "embedding_unavailable"
    assert len(tracker) == 0


def test_factory_construction_is_lazy_and_explicit_path_controls_reason(tmp_path):
    missing_dir = tmp_path / "models-empty"
    missing_dir.mkdir()
    embedder = create_speaker_embedder(models_dir=missing_dir)
    assert embedder.model_path is None and not embedder.ready
    assert str(missing_dir) in embedder.unavailable_reason
    explicit_missing = tmp_path / "other.onnx"
    embedder = create_speaker_embedder(explicit_missing, models_dir=tmp_path)
    assert str(explicit_missing) in embedder.unavailable_reason
    for kwargs in ({"num_threads": 0}, {"num_threads": True}, {"num_threads": 1.5},
                   {"provider": ""}, {"provider": 3}, {"debug": 1}):
        with pytest.raises((TypeError, ValueError)):
            create_speaker_embedder(tmp_path / "unused.onnx", **kwargs)


class _FakeOnlineStream:
    def __init__(self, extractor):
        self.extractor = extractor
        self.ready = False
        self.finished = False
        self.waveform = None
        self.rate = None

    def accept_waveform(self, sample_rate, waveform):
        self.rate = sample_rate
        self.waveform = waveform.copy()

    def input_finished(self):
        self.finished = True
        self.ready = self.extractor.config.accepts_stream


class _FakeOnlineExtractor:
    accepts_stream = True
    embedding = [3.0, 4.0, 0.0]

    def __init__(self, config):
        self.config = config
        self.dim = 3
        self.streams = []
        if config.constructor_error:
            raise RuntimeError("simulated constructor failure")

    def create_stream(self):
        if self.config.stream_error:
            raise RuntimeError("simulated stream failure")
        stream = _FakeOnlineStream(self)
        self.streams.append(stream)
        return stream

    def is_ready(self, stream):
        return stream.ready

    def compute(self, stream):
        stream.ready = stream.ready  # noqa: PLW0127 - keep simple state handoff
        return self.config.embedding_for_compute


@pytest.fixture
def fake_sherpa(monkeypatch):
    state = {"configs": [], "extractors": []}

    class FakeConfig:
        constructor_error = False
        stream_error = False
        valid = True
        dim = 3
        accepts_stream = True
        embedding_for_compute = [3.0, 4.0, 0.0]

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.embedding_for_compute = [3.0, 4.0, 0.0]
            state["configs"].append(self)

        def validate(self):
            return self.valid

    class Extractor(_FakeOnlineExtractor):
        accepts_stream = True
        embedding = [3.0, 4.0, 0.0]

        def __init__(self, config):
            self.config = config
            self.dim = config.dim
            self.streams = []
            state["extractors"].append(self)
            if config.constructor_error:
                raise RuntimeError("simulated constructor failure")

        def create_stream(self):
            if self.config.stream_error:
                raise RuntimeError("simulated stream failure")
            stream = _FakeOnlineStream(self)
            self.streams.append(stream)
            return stream

        def is_ready(self, stream):
            return stream.ready

        def compute(self, stream):
            return stream.extractor.config.embedding_for_compute

    module = types.SimpleNamespace(
        SpeakerEmbeddingExtractorConfig=FakeConfig,
        SpeakerEmbeddingExtractor=Extractor,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    state["FakeConfig"] = FakeConfig
    return state


def test_adapter_real_api_call_shape_with_fake_backend(tmp_path, fake_sherpa):
    model = tmp_path / DEFAULT_MODEL_FILENAME
    model.write_bytes(b"unit-test-fake-model")
    adapter = create_speaker_embedder(
        model, num_threads=2, provider="cpu", debug=False
    )
    assert adapter.model_path == model and adapter.available and not adapter.ready
    assert adapter.dim is None and fake_sherpa["configs"] == []
    assert adapter.load() is True and adapter.ready and adapter.dim == 3
    assert len(fake_sherpa["configs"]) == 1 and len(fake_sherpa["extractors"]) == 1
    config = fake_sherpa["configs"][0].kwargs
    assert config == {"model": str(model), "num_threads": 2, "debug": False, "provider": "cpu"}
    assert adapter.load() is True
    assert len(fake_sherpa["extractors"]) == 1  # load is idempotent

    audio = np.full(24000, 0.05, dtype=np.float32)
    before = audio.copy()
    result = adapter.extract(audio, sample_rate=24000)
    assert result is not None and result.dtype == np.float32
    np.testing.assert_allclose(result, [0.6, 0.8, 0.0], atol=1e-7)
    assert float(np.linalg.norm(result)) == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.isfinite(result))
    np.testing.assert_array_equal(audio, before)
    stream = fake_sherpa["extractors"][0].streams[0]
    assert stream.rate == 24000 and stream.finished and stream.ready
    assert stream.waveform.shape == (24000,) and stream.waveform.dtype == np.float32
    assert adapter.last_error is None and adapter.available and adapter.ready

    # Invalid input is nonfatal, sets a descriptive error, and creates no stream.
    assert adapter.extract(audio[:100, None]) is None
    assert adapter.last_error == "invalid audio input"
    assert adapter.extract(audio, sample_rate=float("nan")) is None
    assert adapter.last_error == "invalid audio input"
    assert len(fake_sherpa["extractors"][0].streams) == 1
    assert adapter.extract(audio) is not None and adapter.last_error is None
    assert len(fake_sherpa["extractors"][0].streams) == 2


@pytest.mark.parametrize("mode", ["invalid_config", "constructor", "invalid_dim", "stream_error", "compute_error", "bad_embedding"])
def test_adapter_load_or_extract_failures_degrade_cleanly(tmp_path, fake_sherpa, mode):
    model = tmp_path / "fake.onnx"
    model.write_bytes(b"not a real model; backend is mocked")
    config = fake_sherpa["FakeConfig"]
    adapter = create_speaker_embedder(model)
    if mode == "invalid_config":
        config.valid = False
        assert adapter.load() is False
        assert "invalid speaker embedding model configuration" in adapter.unavailable_reason
    elif mode == "constructor":
        config.constructor_error = True
        assert adapter.load() is False
        assert adapter.unavailable_reason == "RuntimeError: simulated constructor failure"
    elif mode == "invalid_dim":
        config.dim = 0
        assert adapter.load() is False
        assert "invalid dimension" in adapter.unavailable_reason
    else:
        assert adapter.load() is True
        extractor_config = fake_sherpa["configs"][0]
        audio = np.full(16000, 0.05, dtype=np.float32)
        if mode == "stream_error":
            extractor_config.stream_error = True
        elif mode == "compute_error":
            extractor_config.embedding_for_compute = None
        else:
            extractor_config.embedding_for_compute = [0.0, 0.0, 0.0]
        assert adapter.extract(audio) is None
        if mode == "stream_error":
            assert adapter.last_error == "RuntimeError: simulated stream failure"
        elif mode == "compute_error":
            assert adapter.last_error == "speaker embedding model returned an invalid embedding"
        else:
            assert adapter.last_error == "speaker embedding model returned an invalid embedding"
        # Extraction failure is ordinary best-effort refusal, not a crash.
        if mode in {"stream_error", "compute_error"}:
            extractor_config.stream_error = False
            extractor_config.embedding_for_compute = [1.0, 0.0, 0.0]
            recovered = adapter.extract(audio)
            assert recovered is not None
            np.testing.assert_allclose(recovered, [1.0, 0.0, 0.0])
            assert adapter.last_error is None
        return
    assert adapter.ready is False and adapter.available is False and adapter.dim is None
    assert adapter.last_error == adapter.unavailable_reason
    assert adapter.load() is False
    assert len(fake_sherpa["configs"]) == 1  # permanent unavailable, no retry loop
    assert adapter.extract(np.full(16000, 0.1, dtype=np.float32)) is None


def test_adapter_reports_not_ready_stream_without_compute(tmp_path, fake_sherpa):
    model = tmp_path / "fake.onnx"
    model.write_bytes(b"fake")
    fake_sherpa["FakeConfig"].accepts_stream = False
    adapter = create_speaker_embedder(model)
    assert adapter.load() is True
    assert adapter.extract(np.full(16000, 0.05, dtype=np.float32)) is None
    assert adapter.last_error == "audio is too short for the speaker embedding model"
    assert adapter.ready is True and adapter.available is True


# -------------------------- real model / real voices ------------------------
def _default_real_model():
    model = find_speaker_model()
    if model is None:
        pytest.skip("optional speaker model not present in models-speaker/")
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        pytest.skip("optional sherpa_onnx runtime not installed")
    return model


def _read_pcm16_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        rate = source.getframerate()
        data = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    return data.astype(np.float32) / 32768.0, rate


def test_real_campplus_model_smoke_and_normalization():
    model = _default_real_model()
    adapter = create_speaker_embedder(model)
    assert adapter.model_path == model and adapter.available and not adapter.ready
    assert adapter.load() is True and adapter.ready and adapter.dim == 192
    assert adapter.unavailable_reason is None and adapter.last_error is None
    # A pure tone checks plumbing only; this is NOT evidence of speaker accuracy.
    t = np.arange(16000, dtype=np.float32) / 16000.0
    tone = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    first = adapter.extract(tone)
    second = adapter.extract(tone)
    assert first is not None and second is not None
    assert first.dtype == np.float32 and first.shape == (192,)
    assert np.all(np.isfinite(first))
    assert float(np.linalg.norm(first)) == pytest.approx(1.0, abs=1e-5)
    assert cosine(first, second) == pytest.approx(1.0, abs=1e-5)
    # Real audio uses the same adapter path without needing any mock.
    tracker = SpeakerTracker(adapter, min_duration_sec=0.5)
    result = tracker.label(tone, sample_rate=16000)
    assert result.speaker_id == "spk-1" and result.created
    repeated = tracker.label(tone, sample_rate=16000)
    assert repeated.speaker_id == "spk-1" and not repeated.created
    assert repeated.score is not None and repeated.score > 0.99


def test_real_voice_manifest_opt_in():
    """Measure real clip separation and online labels, with no accuracy inflation.

    Set LANLISTEN_SPEAKER_EVAL_MANIFEST to a JSON object whose keys are speaker
    names and whose values are lists of mono PCM16 WAV files.  These checks are
    deliberately data-gated: no generated audio or official clips are bundled.
    Reports useful measured numbers in pytest with ``-s``.
    """

    manifest = os.environ.get("LANLISTEN_SPEAKER_EVAL_MANIFEST")
    if not manifest:
        pytest.skip("set LANLISTEN_SPEAKER_EVAL_MANIFEST to run opt-in real voice checks")
    model = _default_real_model()
    groups = json.loads(Path(manifest).read_text(encoding="utf-8"))
    adapter = create_speaker_embedder(model)
    assert adapter.load()
    all_embeddings = []
    all_speakers = []
    all_audio = []
    durations = []
    for speaker_index, (speaker, paths) in enumerate(groups.items()):
        assert speaker_index < 8 and paths
        for path in paths:
            audio, rate = _read_pcm16_mono(Path(path))
            assert rate == 16000
            embedding = adapter.extract(audio, sample_rate=rate)
            assert embedding is not None
            all_embeddings.append(embedding)
            all_speakers.append(speaker)
            all_audio.append((audio, rate))
            durations.append(audio.size / rate)
    same_scores = []
    diff_scores = []
    leave_one_out_correct = 0
    for index, embedding in enumerate(all_embeddings):
        others = [j for j in range(len(all_embeddings)) if j != index]
        assert others
        scores = [cosine(embedding, all_embeddings[j]) for j in others]
        for j, score in zip(others, scores):
            (same_scores if all_speakers[index] == all_speakers[j] else diff_scores).append(score)
        nearest = others[max(range(len(others)), key=lambda position: scores[position])]
        leave_one_out_correct += int(all_speakers[nearest] == all_speakers[index])

    assert same_scores and diff_scores
    same_min, diff_max = min(same_scores), max(diff_scores)
    assert same_min > 0.5 and diff_max < 0.5
    assert leave_one_out_correct == len(all_embeddings)

    # End-to-end online path: real finalized WAV -> adapter -> tracker.label().
    tracker = SpeakerTracker(adapter, threshold=0.5, max_speakers=len(groups))
    expected_by_speaker = {}
    correct = 0
    creation_indices = []
    for index, ((audio, rate), speaker) in enumerate(zip(all_audio, all_speakers)):
        result = tracker.label(audio, sample_rate=rate)
        expected_by_speaker.setdefault(speaker, result.speaker_id)
        correct += int(result.speaker_id is not None and result.speaker_id == expected_by_speaker[speaker])
        if result.created:
            creation_indices.append(index)
        if not result.created:
            assert result.score is not None and result.score >= 0.5
    assert correct == len(all_embeddings)
    assert len(tracker) == len(groups)
    assert len(creation_indices) == len(groups)
    online_ids = tuple(f"spk-{index}" for index in range(1, len(groups) + 1))
    assert tracker.speaker_ids == online_ids

    print(
        "\nREAL VOICE CHECK:",
        f"clips={len(all_embeddings)} speakers={len(groups)} duration={min(durations):.3f}-{max(durations):.3f}s "
        f"same_min={same_min:.6f} same_mean={np.mean(same_scores):.6f} diff_max={diff_max:.6f} "
        f"diff_mean={np.mean(diff_scores):.6f} leave_one_out={leave_one_out_correct}/{len(all_embeddings)} "
        f"online={correct}/{len(all_embeddings)} new_cluster_at={creation_indices} "
        f"ids={tracker.speaker_ids}",
    )
