"""Integration boundaries that the individual streaming/library suites cannot see."""
from __future__ import annotations

import queue
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from LANlisten import Pipeline  # noqa: E402
from live_features import LiveFeatures  # noqa: E402
from live_features import stream_step_s
import stream_asr  # noqa: E402


def _bare_pipeline():
    return object.__new__(Pipeline)


class _Entry:
    def __init__(self, model):
        self.impl = types.SimpleNamespace(model=model)
        self.busy = 0


class _Router:
    def __init__(self):
        self.lang = "en"
        self._lock = threading.RLock()
        self._engines = {"whisper": _Entry(object())}

    def pick(self):
        return "whisper" if self.lang != "zh" else "sensevoice"


def test_decoder_pin_is_released_and_follows_direct_language_switch(monkeypatch):
    built = []

    class FakeDecoder:
        def __init__(self, model, lang=None, **kwargs):
            self.model = model
            self.lang = lang
            self.detected_lang = lang
            self.kwargs = kwargs
            built.append((model, lang))

    class FakeFeed:
        def __init__(self, decoder):
            self.decoder = decoder

        def feed(self, kind, audio):
            return [types.SimpleNamespace(text="draft")]

    monkeypatch.setattr(stream_asr, "WhisperLocalAgreement", FakeDecoder)
    monkeypatch.setattr(stream_asr, "GrowingSliceFeed", FakeFeed)
    router = _Router()
    entry = router._engines["whisper"]
    f = LiveFeatures({"streaming_asr": "whisper"}, log=lambda *a, **k: None)
    f.warm(router)
    assert f.enabled and entry.busy == 1
    assert f.feed("partial", object())[0].text == "draft"

    # A direct router change is noticed even before any caller invokes warm().
    router.lang = "zh"
    assert f.feed("partial", object()) is None
    assert entry.busy == 0 and f._decoder is None and not f.enabled

    router.lang = "en"
    assert f.feed("partial", object()) is not None
    assert entry.busy == 1
    f.close()
    assert entry.busy == 0 and f._decoder is None and f._feed is None
    assert [lang for _, lang in built] == ["en", "en"]


def test_pause_epoch_discards_an_already_running_recognition():
    p = _bare_pipeline()
    p._asr_epoch = 0
    p.dropped = 0
    p.asr_q = queue.Queue(maxsize=3)
    Pipeline._submit(p, "final", [1, 2, 3])
    assert p.asr_q.queue[0][-1] == 0
    Pipeline._drop_all_queued_asr(p)
    assert p._asr_epoch == 1 and p.dropped == 1

    called = []
    p._consume_asr = lambda *a: called.append(a)
    p.asr = types.SimpleNamespace(
        transcribe=lambda audio, partial=False: (
            called.append(("decode", partial)) or {"text": "old", "ms": 1.0}
        )
    )
    p.features = types.SimpleNamespace(mode="off")
    # This worker dequeued its audio before the pause, and finishes afterwards.
    Pipeline._handle(p, "final", [1], 0.0, epoch=0)
    assert called == [("decode", False)]


def test_stream_step_scales_with_model_and_respects_explicit_override():
    assert stream_step_s({"asr_model": "small"}) == 0.25
    assert stream_step_s({"asr_model": "medium"}) == 0.5
    assert stream_step_s({"asr_model": "turbo"}) == 0.5
    assert stream_step_s({"asr_model": "large-v3"}) == 0.75
    assert stream_step_s({"asr_model": "large-v3", "streaming_step_ms": 1000}) == 1.0
    assert stream_step_s({"asr_model": "large-v3", "streaming_step_ms": 1}) == 0.25
    assert stream_step_s({"asr_model": "large-v3", "streaming_step_ms": "bad"}) == 0.75


def test_streaming_final_is_a_draft_and_whole_slice_offline_text_is_authoritative():
    p = _bare_pipeline()
    p._asr_epoch = 0
    update = types.SimpleNamespace(
        text="greedy draft", stable_text="greedyXYZ", committed_len=6, is_final=True
    )
    p.features = types.SimpleNamespace(
        mode="whisper",
        detected_lang="en",
        feed=lambda kind, audio: [update],
    )
    calls = []
    p.asr = types.SimpleNamespace(
        transcribe=lambda audio, partial=False: (
            calls.append(partial) or
            {"text": "authoritative beam", "lang": "en", "ms": 12.0}
        )
    )
    consumed = []
    p._consume_asr = lambda kind, audio, t_recv, res: consumed.append((kind, res))

    Pipeline._handle(p, "final", [1] * 1600, 0.0)

    assert calls == [False]
    assert [(kind, res["text"]) for kind, res in consumed] == [
        ("partial", "greedy draft"),
        ("final", "authoritative beam"),
    ]
    assert consumed[0][1]["_stable"] == "greedy"

    # A rolling-window auto-final on a non-final VAD slice is only a draft too.
    calls.clear()
    consumed.clear()
    Pipeline._handle(p, "partial", [1] * 1600, 0.0)
    assert calls == []
    assert [(kind, res["text"]) for kind, res in consumed] == [
        ("partial", "greedy draft"),
    ]


def test_stop_flushes_the_open_sentence_before_releasing_the_decoder():
    p = _bare_pipeline()
    order = []
    p.cfg = {"exit_drain_s": 0.05}
    p._stop = threading.Event()
    p._closing = False
    p.paused = False
    p.cap = types.SimpleNamespace(stop=lambda: order.append("capture.stop"))
    p._feeder = None
    p.seg = types.SimpleNamespace(
        flush=lambda: (order.append("seg.flush") or [1] * 1600)
    )
    p._asr_done = threading.Event()
    p._asr_epoch = 0
    p.asr_q = queue.Queue(maxsize=3)
    p.dropped = 0
    p._pend_lock = threading.Lock()
    p._pending = None
    p._cur_task = None
    p._cur_item = None
    p.mt_loop = None
    p._mt_drained = threading.Event()
    p.overlay = types.SimpleNamespace(clear=lambda: order.append("overlay.clear"))
    p.stats = {"seg": 0, "asr": [], "e2e": [], "mt": [], "partial": [], "partial_gap": []}
    p.replacer = types.SimpleNamespace(active=False)
    p._reused = 0
    p.asr = types.SimpleNamespace(
        transcribe=lambda audio, partial=False: (
            order.append(("offline.final", len(audio))) or
            {"text": "tail", "ms": 3.0}
        ),
        unload_all=lambda: order.append("asr.unload_all"),
    )
    p.features = types.SimpleNamespace(
        mode="off",
        close=lambda: order.append("features.close"),
    )

    def consume(kind, audio, t_recv, res):
        order.append(("consume", kind, res["text"]))

    p._consume_asr = consume
    p._asr_thread = threading.Thread(
        target=Pipeline._asr_worker, args=(p,), daemon=True
    )
    p._asr_thread.start()
    try:
        # Also ensure the worker was already polling before stop's epoch check.
        time.sleep(0.03)
        Pipeline.stop(p)
    finally:
        p._asr_thread.join(timeout=2)

    assert not p._asr_thread.is_alive()
    assert ("offline.final", 1600) in order
    assert ("consume", "final", "tail") in order
    assert p._mt_drained.is_set()
    # Unload only after the streaming decoder dropped its own model reference.
    assert order.index("features.close") < order.index("asr.unload_all")
    assert "asr.unload_all" in order and p.asr is None


def test_holdback_moving_bright_prefix_repaints_same_draft_without_duplicate_stats():
    p = _bare_pipeline()
    painted = []
    p.cfg = {"subtitle_mode": "both", "translate_partial": False}
    p.overlay = types.SimpleNamespace(
        set_subtitle=lambda text, placeholder="", provisional=False, committed_len=0: painted.append(
            (text, placeholder, provisional, committed_len)
        )
    )
    p.replacer = types.SimpleNamespace(active=False)
    p.normalize_numbers = False
    p.ja_punctuate = False
    p.min_partial_chars = 0
    p.last_partial_src = ""
    p.last_final_src = ""
    p._utt_committed = ""
    p._utt_last_hyp = ""
    p._last_out = ""
    p._last_partial_emit = 0.0
    p.stats = {"partial": [], "partial_gap": []}
    p.obs_state = types.SimpleNamespace(push=lambda *args: None)
    p.mt_loop = types.SimpleNamespace(call_soon_threadsafe=lambda *args: pytest.fail("draft was translated"))

    # Same complete draft text; only the bright prefix advances from empty to "hello".
    p._consume_asr("partial", [0.0], 0.0, {"text": "hello world", "_stable": "", "ms": 1.0})
    p._consume_asr("partial", [0.0], 0.0, {"text": "hello world", "_stable": "hello", "ms": 1.0})
    assert [(t, n) for t, _, provisional, n in painted if provisional] == [
        ("hello world", 0),
        ("hello world", 5),
    ]
    assert len(p.stats["partial"]) == 2
    # An update that does not advance either text or brightness is a no-op.
    p._consume_asr("partial", [0.0], 0.0, {"text": "hello world", "_stable": "hello", "ms": 1.0})
    assert len(painted) == 2 and len(p.stats["partial"]) == 2


def test_two_translations_land_in_independent_library_slots(tmp_path):
    cfg = {
        "streaming_asr": "off",
        "subtitle_library": True,
        "subtitle_library_path": str(tmp_path / "subs.db"),
        "save_transcript": True,
        "target_langs": ["zh", "ja"],
    }
    logs = []
    f = LiveFeatures(cfg, log=lambda *a, **k: logs.append(str(a)))
    try:
        f.record_final(1, str(tmp_path / "session"), "en", "Hello", "你好\nこんにちは",
                       1.0, 1.0)
        rows = f._lib.list_segments(f._sid)
        assert len(rows) == 1, logs
        row = rows[0]
        assert row["translation"] == "你好"
        assert row["translation_2"] == "こんにちは"
        assert row["target_code"] == "zh"
        assert row["target_code_2"] == "ja"
        assert [(e["target"], e["text"]) for e in row["translations"]] == [
            ("zh", "你好"), ("ja", "こんにちは"),
        ]
    finally:
        f.close()


def test_translation_slots_keep_unparseable_reply_as_primary_only():
    f = LiveFeatures({"target_langs": ["zh", "ja"]}, log=lambda *a, **k: None)
    # A two-target reply with three lines cannot be attributed honestly.
    assert f._translation_slots("first\nsecond\nthird") == {
        "zh": "first\nsecond\nthird"
    }
    assert f._translation_slots("first\nsecond") == {"zh": "first", "ja": "second"}
