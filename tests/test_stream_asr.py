"""Unit tests for stream_asr using only lightweight injected model fakes.

Run directly:
    D:\\DSH\\zysub\\.venv\\Scripts\\python.exe -m pytest tests\\test_stream_asr.py -q

No real Whisper/Sherpa weights, audio device, or network are used.  The
installed sherpa-onnx 2.0.3 signature was inspected separately; its factory is
exercised here through a fake module and a temporary local directory.
"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stream_asr as S  # noqa: E402


def _whisper_result(text, language="en"):
    return [SimpleNamespace(text=text)], SimpleNamespace(language=language)


class ScriptedWhisper:
    """Records args/audio and returns the next scripted transcript."""

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio.copy(), kwargs))
        text = self.texts.pop(0) if self.texts else ""
        return _whisper_result(text)


def _song(n, start=0):
    return np.full(n, 0.1, dtype=np.float32) + np.arange(start, start + n, dtype=np.float32) * 1e-6


# ----------------------------------------------------------------- text policy

def test_asr_update_committed_len_defaults_explicit_and_validates():
    implicit = S.AsrUpdate("hello world", " again", False)
    explicit = S.AsrUpdate("hello world", " again", False, len("hello"))
    assert implicit.committed_len == len(implicit.stable_text) == len("hello world")
    assert explicit.committed_len == len("hello")
    assert explicit.stable_text == "hello world"
    assert explicit.provisional_text == " again"
    assert explicit.text == "hello world again" and explicit.is_final is False
    assert S.AsrUpdate("done", "", True).committed_len == len("done")
    for bad in (-1, 4, True, 1.5):
        with pytest.raises(ValueError, match="committed_len"):
            S.AsrUpdate("abc", "", False, bad)


def test_local_agreement_english_word_boundaries_and_append_only():
    p = S.LocalAgreementText()
    assert p.observe("hello wor") == ("", "hello wor")
    # The third character of "wor" is shared, but it is not a whole English word.
    assert p.observe("hello world") == ("hello", " world")
    assert p.text == "hello world"
    # A compatible correction to punctuation in the provisional tail is allowed.
    assert p.observe("hello, world") == ("hello", ", world")
    # A second growing observation can now commit the corrected whole words.
    assert p.observe("hello, world again") == ("hello, world", " again")
    # LocalAgreement compares two full hypotheses; a brand-new trailing mark is
    # still provisional and joins the agreed words only on the next observation.
    assert p.observe("hello, world again!") == ("hello, world again", "!")
    # Conflict after a committed phrase never retracts or rewrites stable text.
    assert p.observe("hellish nonsense") == ("hello, world again", "")
    assert p.text == p.stable_text
    assert p.observe("") == (p.stable_text, "")


@pytest.mark.parametrize(
    ("first", "second", "stable", "prov"),
    [
        ("今日はいい", "今日はいい天気", "今日はいい", "天気"),
        ("这是测试", "这是测试句子", "这是测试", "句子"),
        ("你好世界", "你好世界今天", "你好世界", "今天"),
        ("今日はhel", "今日はhello", "今日は", "hello"),
        ("東京に行", "東京に行きます", "東京に行", "きます"),
        ("I wo", "I would", "I", " would"),
        ("Hello, wor", "Hello, world", "Hello,", " world"),
        ("well-known fac", "well-known facts", "well-known", " facts"),
        ("don't sto", "don't stop", "don't", " stop"),
    ],
)
def test_local_agreement_cjk_and_latin_units(first, second, stable, prov):
    p = S.LocalAgreementText()
    assert p.observe(first) == ("", first)
    assert p.observe(second) == (stable, prov)


def test_local_agreement_duplicate_noise_final_and_reset():
    p = S.LocalAgreementText()
    assert p.observe("hello wor") == ("", "hello wor")
    assert p.observe("hello world") == ("hello", " world")
    assert p.observe("") == ("hello", " world")  # missing evidence keeps baseline
    assert p.observe("hello, world") == ("hello", ", world")
    assert p.finish("hello, world!") == ("hello, world!", "")
    assert p.text == "hello, world!"
    p.reset()
    assert (p.stable_text, p.provisional_text, p.text) == ("", "", "")

    p.observe("hello world")
    assert p.observe("hello world") == ("hello world", "")
    assert p.observe("help me") == ("hello world", "")
    # finish cannot retract a committed prefix, even if the final conflicts.
    assert p.finish("help me") == ("hello world", "")

    q = S.LocalAgreementText()
    q.observe("hello world")
    assert q.finish(None) == ("", "")  # one tentative hyp + invalid/missing final
    q.reset()
    q.observe("今日はいい")
    assert q.finish("今日はいい天気です") == ("今日はいい天気です", "")


def test_safe_cut_does_not_split_latin_word():
    p = S.LocalAgreementText()
    p.observe("I am tes")
    stable, prov = p.observe("I am testing")
    assert stable == "I am"
    assert prov == " testing"


def test_holdback_delays_bright_text_not_the_confirmed_stable_prefix():
    p = S.LocalAgreementText(holdback_tokens=2)
    assert p.committed_len == 0 and p.stable_text == ""
    assert p.observe("hello world") == ("", "hello world")
    assert (p.stable_text, p.committed_len, p.provisional_text) == ("", 0, "hello world")

    # Both agreed words are now confirmed stable text, but neither is bright:
    # hold-back controls painting, never whether the agreement happened.
    assert p.observe("hello world again") == ("hello world", " again")
    assert p.stable_text == "hello world" and p.committed_len == 0
    assert p.text == "hello world again"
    assert p.stable_text[:p.committed_len] == ""

    # The newly agreed "again" is still dim, as is "world"; only "hello" is
    # bright even though all three words are in the confirmed stable text.
    assert p.observe("hello world again today") == ("hello world again", " today")
    assert p.stable_text == "hello world again"
    assert p.committed_len == len("hello") and p.committed_len <= len(p.stable_text)
    assert p.stable_text[:p.committed_len] == "hello"
    assert p.text == "hello world again today"

    # A changed tentative suffix never retracts stable text or the bright prefix.
    assert p.observe("hello world again tomorrow") == ("hello world again", " tomorrow")
    assert p.committed_len == len("hello")
    assert p.observe("goodbye now") == ("hello world again", "")
    assert p.committed_len == len("hello")

    # Missing/conflicting final evidence still releases every agreed unit;
    # hold-back must not leave a finished sentence partly or wholly dim.
    assert p.finish(None) == ("hello world again", "")
    assert p.committed_len == len(p.stable_text) == len("hello world again")
    assert p.text == "hello world again"
    p.reset()
    assert (p.stable_text, p.provisional_text, p.committed_len) == ("", "", 0)


def test_holdback_cjk_code_point_offsets_and_final_release():
    q = S.LocalAgreementText(holdback_tokens=2)
    assert q.observe("今日はいい") == ("", "今日はいい")
    assert q.observe("今日はいい天気") == ("今日はいい", "天気")
    # Each kana/kanji is one display unit, so two held-back characters leave
    # the first three code points bright in the five-character stable prefix.
    assert q.stable_text == "今日はいい" and q.committed_len == len("今日は") == 3
    assert q.stable_text[:q.committed_len] == "今日は"
    assert q.text == "今日はいい天気"

    assert q.observe("今日はいい天気です") == ("今日はいい天気", "です")
    assert q.committed_len == len("今日はいい") == 5
    assert q.stable_text[:q.committed_len] == "今日はいい"
    assert q.provisional_text == "です"

    # A final can extend and fully brighten the agreed text without a second
    # partial vote or a leftover dim tail.
    assert q.finish("今日はいい天気ですね") == ("今日はいい天気ですね", "")
    assert q.committed_len == len(q.stable_text) == len(q.text) == 10
    assert q.stable_text[:q.committed_len] == "今日はいい天気ですね"


# ----------------------------------------------------------------- Whisper

def test_whisper_agreement_parameters_final_reset_and_no_transcript_log(capsys):
    model = ScriptedWhisper(
        ["hello wor", "hello world", "hello world again", "hello world again!", "new sentence"]
    )
    d = S.WhisperLocalAgreement(
        model, lang="en", holdback_tokens=0, min_decode_s=0.5, min_step_s=0.25,
        max_window_s=9.0, max_buffer_s=10.0,
    )
    sig = np.full(30_000, 0.1, dtype=np.float32)
    assert d.feed(sig[:4800]) == []  # short input: no model call yet
    assert len(model.calls) == 0
    u1 = d.feed(sig[4800:9600])
    assert [(u.stable_text, u.provisional_text, u.is_final) for u in u1] == [
        ("", "hello wor", False)
    ]
    u2 = d.feed(sig[9600:14400])
    assert [(u.stable_text, u.provisional_text) for u in u2] == [("hello", " world")]
    u3 = d.feed(sig[14400:19200])
    assert [(u.stable_text, u.provisional_text) for u in u3] == [("hello world", " again")]
    fin = d.feed(sig[19200:24000], final=True)
    assert len(fin) == 1 and fin[0].is_final
    assert fin[0].provisional_text == ""
    assert fin[0].stable_text == fin[0].text == "hello world again!"
    assert fin[0].committed_len == len(fin[0].stable_text)

    assert len(model.calls) == 4
    assert [len(a) for a, _ in model.calls] == [9600, 14400, 19200, 24000]
    for _, kw in model.calls:
        assert kw["language"] == "en"
        assert kw["beam_size"] == 1
        assert kw["temperature"] == 0.0
        assert kw["without_timestamps"] is True
        assert kw["condition_on_previous_text"] is False
        assert kw["vad_filter"] is False
        assert "initial_prompt" not in kw

    # After a final, new audio starts a new utterance with no old stable text.
    assert d.buffered_samples == 0 and d.stable_text == ""
    fresh = d.feed(sig[19200:28800])
    assert len(fresh) == 1
    assert (fresh[0].stable_text, fresh[0].provisional_text, fresh[0].is_final) == (
        "", "new sentence", False
    )
    assert d.buffered_samples == 9600
    captured = capsys.readouterr()
    assert "hello world" not in captured.out + captured.err
    assert "new sentence" not in captured.out + captured.err


def test_whisper_default_holdback_keeps_unconfirmed_words_dim_until_final():
    import inspect

    assert inspect.signature(S.WhisperLocalAgreement).parameters["holdback_tokens"].default == 2
    model = ScriptedWhisper(
        ["hello world", "hello world again", "hello world again today",
         "hello world again today!"]
    )
    # No explicit holdback/strip arguments: these are the production defaults.
    d = S.WhisperLocalAgreement(model, lang="en", min_decode_s=0.2, min_step_s=0.1)
    audio = np.full(3200, 0.1, np.float32)
    first = d.feed(audio)
    second = d.feed(audio)
    third = d.feed(audio)
    assert len(first) == len(second) == len(third) == 1
    assert [
        (u.stable_text, u.provisional_text, u.committed_len)
        for u in (first[0], second[0], third[0])
    ] == [
        ("", "hello world", 0),
        ("hello world", " again", 0),
        ("hello world again", " today", len("hello")),
    ]
    assert second[0].text == "hello world again"
    assert second[0].stable_text[:second[0].committed_len] == ""
    bright = third[0].stable_text[:third[0].committed_len]
    assert bright == "hello"
    # These agreed words are stable-but-dim; they must not be reported bright.
    assert "world" not in bright and "again" not in bright
    assert third[0].text == third[0].stable_text + third[0].provisional_text
    assert all(not u.is_final for u in (first[0], second[0], third[0]))

    fin = d.feed(audio, final=True)
    assert len(fin) == 1 and fin[0].is_final
    assert fin[0].stable_text == fin[0].text == "hello world again today!"
    assert fin[0].provisional_text == ""
    assert fin[0].committed_len == len(fin[0].stable_text)
    assert d.stable_text == "" and d.buffered_samples == 0
    assert len(model.calls) == 4


def test_whisper_default_holdback_trim_alignment_and_final_release():
    model = TokenWhisper()
    # Deliberately omit holdback_tokens: rolling trim must now retain the full
    # agreed stable text (including the held-back tail) in its alignment key.
    d = S.WhisperLocalAgreement(
        model, lang="en", min_decode_s=0.2, min_step_s=0.1,
        max_window_s=0.6, max_buffer_s=1.4,
        context_overlap_s=0.2, min_trim_s=0.05,
    )
    sig = _song(16000)
    updates = []
    for i in range(4):
        updates += d.feed(sig[i * 3200:(i + 1) * 3200])
    last = updates[-1]
    assert last.stable_text == "planet silver garden window bridge forest"
    assert last.provisional_text == " orange travel"
    assert last.text == last.stable_text + last.provisional_text
    # The last two agreed words are in stable_text but not yet bright.
    assert last.committed_len == len("planet silver garden window")
    assert last.stable_text[:last.committed_len] == "planet silver garden window"
    assert d.trim_count == 1 and d.trimmed_samples == 6341
    assert d.buffer_start_sample == 6341 and d.buffered_samples == 6459
    assert not any(u.is_final for u in updates)

    fin = d.feed(sig[12800:16000], final=True)
    assert len(fin) == 1 and fin[0].is_final
    assert fin[0].stable_text == " ".join(TokenWhisper.WORDS[:10])
    assert fin[0].provisional_text == ""
    # The trimmed tail aligned against the full confirmed prefix, so the final
    # includes the previously held-back words without swallowing or duplicating.
    assert fin[0].committed_len == len(fin[0].stable_text) == len(fin[0].text)
    assert model.starts[-1] == 6341 and model.audio_lengths[-1] == 9659
    assert d.stable_text == "" and d.buffer_start_sample == 0 and d.buffered_samples == 0


def test_whisper_short_silent_empty_and_hallucination_are_conservative():
    model = ScriptedWhisper([])
    d = S.WhisperLocalAgreement(model, lang="en", min_decode_s=0.2, min_step_s=0.1)
    # Too short even for an explicit final: emit a boundary, never call the model.
    assert d.feed(np.full(100, 0.1, np.float32), final=True) == [S.AsrUpdate("", "", True)]
    assert len(model.calls) == 0
    # Digital silence is not sent to Whisper, even when long enough.
    assert d.feed(np.zeros(6400, np.float32)) == []
    assert d.feed(np.zeros(1, np.float32), final=True) == [S.AsrUpdate("", "", True)]
    assert len(model.calls) == 0
    # Duplicate/stale/empty calls add no model work.
    assert d.feed(None) == [] and d.feed(np.empty(0, np.float32)) == []
    assert len(model.calls) == 0

    m = ScriptedWhisper(["Thank you for watching", "Hello there", "Hello there!"])
    d = S.WhisperLocalAgreement(m, lang="en", min_decode_s=0.2, min_step_s=0.1,
                                 max_window_s=9.0, max_buffer_s=10.0)
    audio = np.full(3200, 0.1, np.float32)
    assert d.feed(audio) == []  # filtered hallucination does not become a draft
    u = d.feed(audio)
    assert [(x.stable_text, x.provisional_text) for x in u] == [("", "Hello there")]
    f = d.feed(audio, final=True)
    assert f[-1] == S.AsrUpdate("Hello there!", "", True)

    # An unrealisable/hallucinated final does not commit the earlier tentative tail.
    m2 = ScriptedWhisper(["hello world", "Thank you for watching"])
    d2 = S.WhisperLocalAgreement(m2, lang="en", min_decode_s=0.8, min_step_s=0.4,
                                  max_window_s=9.0, max_buffer_s=10.0)
    u = d2.feed(np.full(12800, 0.1, np.float32))
    assert u[-1] == S.AsrUpdate("", "hello world", False)
    f = d2.feed(np.full(12800, 0.1, np.float32), final=True)
    assert f == [S.AsrUpdate("", "", True)]


class TokenWhisper:
    """Content-aware fake: one six-letter word per 0.1 s of encoded audio.

    Each sample encodes its absolute utterance index in a tiny float offset.
    The fake decodes from the first sample of whatever buffer it receives, so a
    trimmed window begins at a later word and its output can be aligned against
    the global stable suffix exactly like real overlap context.
    """

    WORDS = [
        "planet", "silver", "garden", "window", "bridge", "forest",
        "orange", "travel", "winter", "summer", "copper", "market",
    ]
    word_samples = 1600

    def __init__(self):
        self.calls = []
        self.audio_lengths = []
        self.starts = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(audio.copy())
        self.audio_lengths.append(len(audio))
        start = int(round((float(audio[0]) - 0.1) * 1_000_000))
        self.starts.append(start)
        first = start // self.word_samples
        last = (start + len(audio) - 1) // self.word_samples
        text = " ".join(self.WORDS[i % len(self.WORDS)] for i in range(first, last + 1))
        return _whisper_result(text)


def test_whisper_rolling_trim_keeps_context_reconstructs_text_and_bounds_work():
    model = TokenWhisper()
    d = S.WhisperLocalAgreement(
        model, lang="en", holdback_tokens=0, min_decode_s=0.2, min_step_s=0.1,
        max_window_s=0.6, max_buffer_s=1.4,
        context_overlap_s=0.2, min_trim_s=0.05,
    )
    sig = _song(16000)  # 1.0 s of token-encoded speech
    updates = []
    for i in range(4):
        updates += d.feed(sig[i * 3200:(i + 1) * 3200])
    assert updates[-1].stable_text == "planet silver garden window bridge forest"
    assert updates[-1].provisional_text == " orange travel"
    assert d.decode_count == len(model.calls) == 4
    assert model.audio_lengths == [3200, 6400, 9600, 12800]
    assert d.trim_count == 1
    assert d.trimmed_samples == 6341
    assert d.buffer_start_sample == 6341
    assert d.buffered_samples == 12800 - 6341  # bounded rolling window, not full utterance
    assert not any(u.is_final for u in updates)

    # The next decode starts at the retained overlap sample, not at utterance 0
    # and not after all committed audio.  Final text stitches back with no gap
    # or duplicate word.
    fin = d.feed(sig[12800:16000], final=True)
    assert len(fin) == 1 and fin[0].is_final
    assert fin[0].stable_text == " ".join(TokenWhisper.WORDS[:10])
    assert fin[0].provisional_text == ""
    assert model.starts[-1] == 6341
    assert model.audio_lengths[-1] == 12800 - 6341 + 3200
    assert d.decode_count == 5
    assert d.buffered_samples == 0 and d.buffer_start_sample == 0 and d.stable_text == ""
    assert not fin[0].stable_text.startswith("planet silver planet")
    assert all(len(u.stable_text) <= len(fin[0].stable_text) for u in updates)


def test_whisper_hard_cap_auto_final_bounds_uncommittable_noise():
    class EmptyModel:
        def __init__(self):
            self.audio_lengths = []

        def transcribe(self, audio, **kwargs):
            self.audio_lengths.append(len(audio))
            return _whisper_result("")

    model = EmptyModel()
    d = S.WhisperLocalAgreement(
        model, lang="en", min_decode_s=0.2, min_step_s=0.1,
        max_window_s=0.4, max_buffer_s=0.6, context_overlap_s=0.1, min_trim_s=0.05,
    )
    step = 1600  # 0.1 s
    events = []
    for _ in range(30):
        events += d.feed(np.full(step, 0.1, np.float32))
    assert len(events) == 5, "one hard-cap final per six 0.1 s chunks"
    assert all(u.is_final and u.text == "" for u in events)
    assert d.auto_final_count == 5
    assert d.decode_count == len(model.audio_lengths) == 25
    assert max(model.audio_lengths) <= 9600  # 0.6 s hard cap
    assert d.trim_count == 0
    assert d.buffered_samples <= 9600
    # Arbitrary large blocks are split at the same cap and can return several
    # auto-final events in one call.
    d2 = S.WhisperLocalAgreement(
        model, lang="en", min_decode_s=0.2, min_step_s=0.1,
        max_window_s=0.4, max_buffer_s=0.6, context_overlap_s=0.1, min_trim_s=0.05,
    )
    block_events = d2.feed(np.full(32000, 0.1, np.float32))
    assert len(block_events) == 3
    assert all(u.is_final for u in block_events)
    assert max(model.audio_lengths[-5:]) <= 9600
    assert d2.auto_final_count == 3
    assert d2.buffered_samples <= 9600


def test_whisper_reset_discards_unfinished_utterance():
    model = ScriptedWhisper(["old partial", "new partial"])
    d = S.WhisperLocalAgreement(model, lang="en", min_decode_s=0.2, min_step_s=0.1)
    audio = np.full(3200, 0.1, np.float32)
    assert d.feed(audio)[0].text == "old partial"
    d.reset()
    assert d.buffered_samples == 0 and d.stable_text == ""
    assert d.feed(audio)[0].text == "new partial"
    assert d.decode_count == 2


# ----------------------------------------------------------------- Sherpa

class FakeStream:
    def __init__(self, rec, script):
        self.rec = rec
        self.script = list(script)
        self.accepted = []
        self.accepted_samples = 0
        self.decode_budget = 0
        self.decoded_count = 0
        self.text = ""
        self.finished = False

    def accept_waveform(self, sr, wave):
        assert sr == 16000
        self.accepted.append(np.array(wave, dtype=np.float32, copy=True))
        self.accepted_samples += len(wave)
        # Real online streams accumulate feature context and expose is_ready
        # only when enough new samples/features arrived, not on every tiny frame.
        self.decode_budget = self.accepted_samples // self.rec.frame_size
        self.rec.accept_calls += 1

    def input_finished(self):
        self.finished = True
        self.rec.finished.append(self)
        # Mimic a buffered tail becoming decodable after input_finished.
        self.decode_budget = max(self.decode_budget, self.decoded_count + 1)


class FakeOnlineRecognizer:
    def __init__(self, scripts, endpoint_at=None, frame_size=320):
        self.scripts = [list(s) for s in scripts]
        self.endpoint_at = dict(endpoint_at or {})
        self.frame_size = frame_size
        self.streams = []
        self.accept_calls = 0
        self.finished = []
        self.decode_calls = 0

    def create_stream(self):
        idx = len(self.streams)
        script = self.scripts[idx] if idx < len(self.scripts) else []
        stream = FakeStream(self, script)
        stream.index = idx
        self.streams.append(stream)
        return stream

    def is_ready(self, stream):
        return stream.decoded_count < stream.decode_budget

    def decode_stream(self, stream):
        stream.decoded_count += 1
        self.decode_calls += 1
        if stream.script:
            stream.text = stream.script[min(stream.decoded_count - 1, len(stream.script) - 1)]

    def get_result(self, stream):
        return stream.text

    def is_endpoint(self, stream):
        at = self.endpoint_at.get(stream.index)
        return at is not None and stream.decoded_count >= at


def _assert_utterance_monotonic(updates):
    stable = ""
    for u in updates:
        assert u.text.startswith(u.stable_text)
        assert u.stable_text.startswith(stable)
        stable = u.stable_text


def test_sherpa_incremental_growth_arbitrary_chunks_and_explicit_finish():
    rec = FakeOnlineRecognizer([
        ["今日", "今日は", "今日はいい", "今日はいい天気です", "今日はいい天気ですね"]
    ])
    d = S.SherpaOnline(rec, frame_samples=320, max_decode_steps=32)
    sig = _song(4 * 320)
    updates = []
    # Arbitrary input blocks (not multiples of the internal frame size).
    for chunk in (sig[:1], sig[1:77], sig[77:700], sig[700:1199], sig[1199:]):
        updates += d.feed(chunk)
    assert len(updates) == 4
    assert not any(u.is_final for u in updates)
    assert [(u.stable_text, u.provisional_text) for u in updates] == [
        ("", "今日"),
        ("今日", "は"),
        ("今日は", "いい"),
        ("今日はいい", "天気です"),
    ]
    assert all(u.text == u.stable_text + u.provisional_text for u in updates)
    assert [u.committed_len for u in updates] == [0, 2, 3, 5]
    _assert_utterance_monotonic(updates)
    assert len(rec.streams) == 1
    stream = rec.streams[0]
    assert stream.accepted_samples == 4 * 320
    assert all(len(c) <= 320 for c in stream.accepted)
    assert np.array_equal(np.concatenate(stream.accepted), sig)
    assert rec.decode_calls == 4

    final = d.feed(None, final=True)
    assert len(final) == 1 and final[0].is_final
    assert final[0].stable_text == "今日はいい天気ですね"
    assert final[0].provisional_text == ""
    assert stream.finished is True
    assert rec.finished == [stream]
    assert stream.decoded_count == 5 and rec.decode_calls == 5
    assert d.streams_created == 1 and d.decode_steps == 5
    assert d.stable_text == ""
    # Explicit finish on an already reset/fresh state is a safe empty boundary.
    assert d.feed(None, final=True) == [S.AsrUpdate("", "", True)]
    assert len(rec.streams) == 1


def test_sherpa_endpoint_multiple_utterances_in_one_block_and_finalize_new():
    rec = FakeOnlineRecognizer(
        [["你好", "你好世界", "你好世界今天"], ["早上", "早上好"]],
        endpoint_at={0: 3},
    )
    d = S.SherpaOnline(rec, frame_samples=320, max_decode_steps=32)
    events = d.feed(np.full(5 * 320, 0.1, np.float32))
    finals = [u for u in events if u.is_final]
    assert len(finals) == 1
    assert finals[0].stable_text == "你好世界今天" and finals[0].provisional_text == ""
    assert d.endpoint_final_count == 1 and d.streams_created == 2
    assert len(rec.streams) == 2
    first_final_at = next(i for i, u in enumerate(events) if u.is_final)
    assert first_final_at >= 1
    before = events[:first_final_at]
    after = events[first_final_at + 1:]
    assert [u.stable_text for u in before] == ["", "你好", "你好世界"]
    assert before[-1].text == "你好世界今天"
    _assert_utterance_monotonic(before + [finals[0]])
    # The remaining frames in the same block went to a fresh stream, not to the
    # already-finalised first utterance.
    assert after and all(not u.is_final for u in after)
    assert after[-1].text == "早上好"
    assert after[-1].stable_text == "早上"
    _assert_utterance_monotonic(after)
    assert rec.streams[0].accepted_samples == 3 * 320
    assert rec.streams[1].accepted_samples == 2 * 320
    assert not rec.streams[0].finished and not rec.finished

    final2 = d.feed(None, final=True)
    assert len(final2) == 1 and final2[0].is_final
    assert final2[0].text == "早上好"
    assert rec.streams[1].finished and rec.finished == [rec.streams[1]]
    assert d.endpoint_final_count == 1
    assert d.streams_created == 2 and d.decode_steps == 3 + 3
    assert d.stable_text == ""


def test_sherpa_endpoint_on_last_explicit_final_frame_does_not_duplicate_final():
    rec = FakeOnlineRecognizer([["你好", "你好世界"]], endpoint_at={0: 2})
    d = S.SherpaOnline(rec, frame_samples=320, max_decode_steps=32)
    events = d.feed(np.full(2 * 320, 0.1, np.float32), final=True)
    finals = [u for u in events if u.is_final]
    assert len(finals) == 1
    assert finals[0] == S.AsrUpdate("你好世界", "", True)
    assert not rec.streams[0].finished
    assert d.endpoint_final_count == 1
    assert d.streams_created == 1


def test_sherpa_repeated_identical_result_is_not_a_second_agreement_vote():
    # Fake script repeats the same growing-frame text on the first two frames.
    rec = FakeOnlineRecognizer([["hello wor", "hello wor", "hello world"]])
    d = S.SherpaOnline(rec, frame_samples=320, max_decode_steps=32)
    events = d.feed(np.full(3 * 320, 0.1, np.float32))
    # Only two distinct raw results were observed: first is tentative, second
    # can commit the safe word "hello", never the Latin fragment "wor".
    assert [(u.stable_text, u.provisional_text) for u in events] == [
        ("", "hello wor"), ("hello", " world")
    ]
    assert all("hello wor" not in u.stable_text for u in events)
    fin = d.feed(None, final=True)[-1]
    assert fin.is_final and fin.text == "hello world"
    assert d.streams_created == 1


def test_sherpa_reset_discards_unfinished_stream_and_starts_fresh():
    rec = FakeOnlineRecognizer([["one", "one two"], ["new", "new start"]])
    d = S.SherpaOnline(rec, frame_samples=320, max_decode_steps=32)
    audio = np.full(2 * 320, 0.1, np.float32)
    first = d.feed(audio)
    assert first[-1].text == "one two"
    d.reset()
    assert d.stable_text == ""
    second = d.feed(audio)
    assert second[0] == S.AsrUpdate("", "new", False)
    assert d.streams_created == 2 and rec.streams[1].text == "new start"
    fin = d.feed(None, final=True)[-1]
    assert fin.text == "new start"
    assert d.streams_created == 2


# ----------------------------------------------------------------- VAD adapter

class RecordingDecoder(S.StreamingDecoder):
    """Pure delta decoder: remembers every call, flags one final per call."""

    def __init__(self):
        self.resets = 0
        self.fed = []
        self.final_flags = []
        self.active = False

    def reset(self):
        self.resets += 1
        self.active = False

    def feed(self, audio, *, final=False):
        arr = S._to_audio(audio)
        self.fed.append(arr.copy())
        self.final_flags.append(bool(final))
        if final:
            self.active = False
            return [S.AsrUpdate("", "", True)]
        self.active = True
        return []


def _joined(dec):
    return np.concatenate(dec.fed) if dec.fed else np.empty(0, np.float32)


def test_growing_slice_feed_only_forwards_unseen_suffix_duplicates_and_roll():
    dec = RecordingDecoder()
    vad = S.GrowingSliceFeed(dec)
    song = np.arange(0, 24, dtype=np.float32)
    assert vad.feed("partial", song[:4]) == []
    assert vad.feed("partial", song[:8]) == []
    # Exact duplicate and shorter stale prefix must not reach the decoder.
    assert vad.feed("partial", song[:8]) == []
    assert vad.feed("partial", song[:6]) == []
    assert len(dec.fed) == 2
    # The VAD buffer's front rolls forward; overlap detection sends only 8..12.
    assert vad.feed("partial", song[5:12]) == []
    assert len(dec.fed) == 3 and len(dec.fed[-1]) == 4
    assert vad.accepted_samples == 12
    # A later front sends only 12..18.
    assert vad.feed("partial", song[9:18]) == []
    assert len(dec.fed) == 4 and len(dec.fed[-1]) == 6
    # Final slice starts even later but extends to 20: only 18,19 are new, and
    # they carry the final flag.
    assert vad.feed("final", song[10:20]) == [S.AsrUpdate("", "", True)]
    assert dec.final_flags == [False, False, False, False, True]
    assert np.array_equal(_joined(dec), song[:20])
    assert not vad.active and vad.accepted_samples == 0
    assert dec.resets == 1  # only the first utterance needed an explicit reset

    # Next partial is a new utterance; whole slice goes in and decoder is reset.
    new_song = np.arange(100, 108, dtype=np.float32)
    assert vad.feed("partial", new_song) == []
    assert dec.resets == 2 and np.array_equal(dec.fed[-1], new_song)
    assert len(dec.fed) == 6
    # Missing final audio closes the active decoded utterance by flush only,
    # without replaying any old samples.
    assert vad.feed("final", None) == [S.AsrUpdate("", "", True)]
    assert len(dec.fed) == 7 and len(dec.fed[-1]) == 0 and dec.final_flags[-1] is True
    assert np.array_equal(_joined(dec), np.concatenate((song[:20], new_song)))
    assert not vad.active


def test_growing_slice_final_shorter_than_seen_flushes_without_refeed():
    dec = RecordingDecoder()
    vad = S.GrowingSliceFeed(dec)
    song = np.arange(50, 70, dtype=np.float32)
    vad.feed("partial", song[:10])
    vad.feed("final", song[:6])  # endpoint moved backwards relative to last preview
    assert len(dec.fed) == 2
    assert len(dec.fed[0]) == 10 and len(dec.fed[1]) == 0
    assert dec.final_flags == [False, True]
    assert np.array_equal(_joined(dec), song[:10])
    assert not vad.active and vad.accepted_samples == 0


def test_growing_slice_discontinuity_raises_without_feeding():
    dec = RecordingDecoder()
    vad = S.GrowingSliceFeed(dec)
    vad.feed("partial", np.arange(10, dtype=np.float32))
    before = len(dec.fed)
    with pytest.raises(ValueError, match="discontinuous VAD slice"):
        vad.feed("partial", np.arange(100, 110, dtype=np.float32))
    assert len(dec.fed) == before
    with pytest.raises(ValueError, match="kind must be"):
        vad.feed("draft", np.arange(3, dtype=np.float32))
    assert len(dec.fed) == before


def test_growing_vad_slices_integrated_with_whisper_match_delta_final_text():
    sig = _song(16000)
    delta_model = TokenWhisper()
    delta = S.WhisperLocalAgreement(
        delta_model, lang="en", min_decode_s=0.2, min_step_s=0.1,
        max_window_s=9.0, max_buffer_s=10.0,
    )
    delta_events = delta.feed(sig[:6400])
    delta_events += delta.feed(sig[6400:9600])
    delta_events += delta.feed(None, final=True)

    cumulative_model = TokenWhisper()
    decoder = S.WhisperLocalAgreement(
        cumulative_model, lang="en", min_decode_s=0.2, min_step_s=0.1,
        max_window_s=9.0, max_buffer_s=10.0,
    )
    vad = S.GrowingSliceFeed(decoder)
    cumulative_events = []
    # Same utterance as the existing SileroSegmenter would yield: two growing
    # cumulative previews, then the complete final slice.
    for kind, slice_ in (("partial", sig[:6400]), ("partial", sig[:9600]), ("final", sig[:9600])):
        cumulative_events += vad.feed(kind, slice_)
    assert [u.text for u in cumulative_events] == [u.text for u in delta_events]
    assert [u.is_final for u in cumulative_events] == [u.is_final for u in delta_events]
    assert cumulative_model.audio_lengths == delta_model.audio_lengths == [6400, 9600, 9600]
    assert cumulative_events[-1].is_final and cumulative_events[-1].text
    assert not vad.active


class _EarlyClosingDecoder(RecordingDecoder):
    """Fake endpoint-like backend: every non-empty non-final feed auto-finalises."""

    def feed(self, audio, *, final=False):
        arr = S._to_audio(audio)
        self.fed.append(arr.copy())
        self.final_flags.append(bool(final))
        self.active = False
        return [S.AsrUpdate("", "", True)]


def test_growing_slice_does_not_emit_phantom_final_after_backend_already_closed():
    dec = _EarlyClosingDecoder()
    vad = S.GrowingSliceFeed(dec)
    song = np.arange(12, dtype=np.float32)
    first = vad.feed("partial", song[:8])
    assert len(first) == 1 and first[0].is_final
    # Adapter's own VAD utterance is still open; final carries no new samples.
    assert vad.feed("final", song[:8]) == []
    assert len(dec.fed) == 1
    assert dec.final_flags == [False]
    assert not vad.active


# ----------------------------------------------------------------- sherpa factory

def test_sherpa_factory_adapter_local_files_and_from_model_dir(monkeypatch, tmp_path):
    for name in ("enc.onnx", "dec.onnx", "join.onnx", "vocab.txt"):
        (tmp_path / name).write_bytes(b"fake local model metadata only")
    captured = {}
    sentinel = object()

    class FakeOnlineRecognizerFactory:
        @staticmethod
        def from_transducer(**kwargs):
            captured.update(kwargs)
            return sentinel

    fake_module = SimpleNamespace(OnlineRecognizer=FakeOnlineRecognizerFactory)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_module)
    rec = S.build_sherpa_online_recognizer(
        tmp_path, encoder="enc.onnx", decoder="dec.onnx", joiner="join.onnx", tokens="vocab.txt",
        num_threads=3, feature_dim=64, enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.0, rule2_min_trailing_silence=0.9,
        rule3_min_utterance_length=15.0, provider="cpu",
    )
    assert rec is sentinel
    assert captured["encoder"] == str(tmp_path / "enc.onnx")
    assert captured["decoder"] == str(tmp_path / "dec.onnx")
    assert captured["joiner"] == str(tmp_path / "join.onnx")
    assert captured["tokens"] == str(tmp_path / "vocab.txt")
    assert captured["num_threads"] == 3 and captured["feature_dim"] == 64
    assert captured["sample_rate"] == 16000
    assert captured["enable_endpoint_detection"] is True
    assert captured["rule1_min_trailing_silence"] == 2.0
    assert captured["rule2_min_trailing_silence"] == 0.9
    assert captured["rule3_min_utterance_length"] == 15.0
    assert captured["decoding_method"] == "greedy_search"

    d = S.SherpaOnline.from_model_dir(
        tmp_path, encoder="enc.onnx", decoder="dec.onnx", joiner="join.onnx", tokens="vocab.txt"
    )
    assert isinstance(d, S.SherpaOnline)
    assert d.recognizer is sentinel and d.stable_text == ""
    # File validation happens before importing sherpa_onnx; no download/build.
    with pytest.raises(FileNotFoundError, match="missing sherpa online model files"):
        S.build_sherpa_online_recognizer(tmp_path, encoder="absent.onnx")
    with pytest.raises(FileNotFoundError, match="model directory not found"):
        S.build_sherpa_online_recognizer(tmp_path / "absent-dir")


def test_sherpa_factory_uses_real_wrapper_signatures_and_stream_api(monkeypatch, tmp_path):
    """Exercise installed sherpa_onnx's real Python wrapper without any weights.

    Only the low-level C++ recognizer constructor is replaced.  The real
    ``OnlineRecognizer.from_transducer`` and wrapper methods are called, so an
    unsupported keyword or a wrong stream/result API raises ``TypeError`` /
    ``AttributeError`` here instead of in production.
    """
    sherpa = pytest.importorskip("sherpa_onnx")
    from sherpa_onnx import online_recognizer as online_mod

    for name in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
        (tmp_path / name).write_bytes(b"unit-test metadata only; never loaded")

    backend = FakeOnlineRecognizer([["hello", "hello world"]])
    created = {}

    class LowLevelRecognizer:
        def __init__(self, config):
            created["config"] = config
            created["instance"] = self

        def create_stream(self):
            return backend.create_stream()

        def is_ready(self, stream):
            return backend.is_ready(stream)

        def decode_stream(self, stream):
            return backend.decode_stream(stream)

        def get_result(self, stream):
            return SimpleNamespace(text=backend.get_result(stream))

        def is_endpoint(self, stream):
            return backend.is_endpoint(stream)

    monkeypatch.setattr(online_mod, "_Recognizer", LowLevelRecognizer)
    d = S.SherpaOnline.from_model_dir(tmp_path)
    assert isinstance(d.recognizer, sherpa.OnlineRecognizer)
    assert isinstance(d.recognizer, online_mod.OnlineRecognizer)
    assert "instance" in created and "config" in created

    updates = d.feed(np.full(2 * 320, 0.1, np.float32))
    assert [(u.stable_text, u.provisional_text, u.committed_len, u.is_final) for u in updates] == [
        ("", "hello", 0, False),
        ("hello", " world", len("hello"), False),
    ]
    assert all(u.text == u.stable_text + u.provisional_text for u in updates)
    assert len(backend.streams) == 1 and backend.decode_calls == 2
    stream = backend.streams[0]
    assert stream.decoded_count == 2 and stream.text == "hello world"

    finals = d.feed(None, final=True)
    assert len(finals) == 1 and finals[0].is_final
    assert finals[0].stable_text == finals[0].text == "hello world"
    assert finals[0].provisional_text == ""
    assert finals[0].committed_len == len(finals[0].stable_text)
    assert stream.finished and backend.finished == [stream] and backend.decode_calls == 3
    assert d.stable_text == "" and d.streams_created == 1 and d.decode_steps == 3


def test_public_constructors_do_not_import_heavy_backends():
    # stream_asr itself uses lazy imports.  Re-importing in a clean subprocess
    # and checking sys.modules gives direct evidence, independent of test order.
    import subprocess

    script = (
        "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
        "import stream_asr; "
        "assert 'asr' not in sys.modules and 'sherpa_onnx' not in sys.modules "
        "and 'faster_whisper' not in sys.modules; print('lazy-import-ok')"
    )
    got = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20)
    assert got.returncode == 0, got.stderr
    assert got.stdout.strip() == "lazy-import-ok"
