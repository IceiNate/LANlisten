"""Exit-path tests: nothing recognised should be lost because the window closed.

These cover the three teardown gaps:
  * the last sentence was never written when its translation had not come back yet
  * the ASR engines were never explicitly released
  * the local model was left in VRAM for 24 h after the app had quit
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mt  # noqa: E402
from LANlisten import Pipeline  # noqa: E402


class _FakeOverlay:
    def __init__(self):
        self.cleared = 0

    def clear(self):
        self.cleared += 1

    def set_subtitle(self, *a, **k):
        pass


def _bare_pipeline(**cfg):
    """A Pipeline without booting audio/ASR: only the fields teardown touches."""
    p = object.__new__(Pipeline)
    p.cfg = {"exit_drain_s": 0.05, "save_transcript": False, **cfg}
    p._pend_lock = __import__("threading").Lock()
    p._pending = None
    p._cur_task = None
    p._cur_item = None
    p.overlay = _FakeOverlay()
    p.emitted = []
    p._emit_final = lambda *a, **k: p.emitted.append(a)
    return p


# --------------------------------------------------------------- drain on exit


def test_leftover_sentence_is_written_without_translation():
    p = _bare_pipeline()
    p._pending = ("final", "マイクを持ってもらって", "ja", 0.0, 42.0, 1.5)

    p._drain_pending()

    assert len(p.emitted) == 1, "a recognised sentence must not vanish because it was untranslated"
    text, out = p.emitted[0][0], p.emitted[0][1]
    assert text == "マイクを持ってもらって"
    assert out == ""


def test_nothing_pending_means_no_extra_line():
    p = _bare_pipeline()
    p._drain_pending()
    assert p.emitted == []


def test_drain_waits_for_in_flight_translation_then_leaves_it_alone():
    """When the in-flight task finishes inside the grace period, the consumer emits it itself."""
    p = _bare_pipeline(exit_drain_s=0.5)
    done = __import__("threading").Event()

    class _Task:
        def done(self):
            return done.is_set()

    p._cur_task = _Task()
    import threading

    threading.Timer(0.05, lambda: (done.set(), setattr(p, "_cur_task", None))).start()

    p._drain_pending()

    assert p.emitted == [], "the consumer writes it; drain must not write a second copy"


def test_pending_partial_is_not_written_as_a_final_line():
    """A stale draft must not become a subtitle line at exit."""
    p = _bare_pipeline()
    p._pending = ("partial", "マイクを", "ja", 0.0, 10.0, 0.0)

    p._drain_pending()

    # Whatever is left is recorded once, but a draft is not a sentence: it was already
    # superseded by the final one, so writing it would duplicate the line on screen.
    assert p.emitted == []


# ------------------------------------------------------------------ model unload


class _Resp:
    def __init__(self, code=200):
        self.status_code = code
        self.text = ""


class _FakeClient:
    def __init__(self, code=200):
        self.calls = []
        self.code = code

    async def post(self, url, json=None, **k):
        self.calls.append((url, json))
        return _Resp(self.code)


def test_unload_is_a_noop_when_the_model_was_never_used():
    t = mt.LocalTranslator()
    t._client = _FakeClient()

    assert asyncio.run(t.unload()) is False
    assert t._client.calls == [], "must not evict a model that belongs to another app"


def test_unload_asks_for_keep_alive_zero_after_use():
    t = mt.LocalTranslator(model="qwen3.5:9b")
    t._client = _FakeClient()
    t.used = True

    assert asyncio.run(t.unload()) is True
    url, body = t._client.calls[0]
    assert url.endswith("/api/generate")
    assert body["keep_alive"] == 0
    assert body["model"] == "qwen3.5:9b"


def test_unload_survives_a_dead_service():
    t = mt.LocalTranslator()
    t.used = True

    class _Boom:
        async def post(self, *a, **k):
            raise ConnectionError("ollama 挂了")

    t._client = _Boom()
    assert asyncio.run(t.unload()) is False


# ------------------------------------------------------------------ warm on switch


def test_request_warm_is_ignored_when_already_warm():
    p = _bare_pipeline()
    p._warmed = True
    called = []
    p.mt_loop = type("L", (), {"call_soon_threadsafe": lambda self, fn: called.append(fn)})()
    p.translator = object()

    p._request_warm()

    assert called == [], "warming twice would reload the model"


def test_request_warm_is_safe_before_the_translation_thread_exists():
    p = _bare_pipeline()
    p._warmed = False
    p.mt_loop = None
    p.translator = None

    p._request_warm()  # must not raise


def test_stop_releases_the_translation_thread():
    """The runner waits on this event; if stop() never sets it, exit blocks for 8 s."""
    p = _bare_pipeline()
    p._stop = __import__("threading").Event()
    p.cap = None
    p._feeder = None
    p._mt_drained = __import__("threading").Event()
    p.stats = {"seg": 0, "asr": [], "e2e": [], "mt": [], "partial": [], "partial_gap": []}
    p.replacer = type("R", (), {"active": False})()
    p._reused = 0
    p.dropped = 0
    p.asr = None

    p.stop()

    assert p._mt_drained.is_set()
    assert p._stop.is_set()


# ------------------------------------- untranslated lines still reach the screen


class _NoneTranslator:
    async def translate(self, *a, **k):
        return None


def _pipeline_for_translate():
    p = _bare_pipeline()
    p.translator = None
    p._mt_err_notified = False
    p.states = []
    p._state = lambda kind, msg: p.states.append((kind, msg))
    p.ctx = None
    p.dropped = 0
    p._last_mt = None
    p._target_langs = lambda: None
    p._obs = []
    p._obs_push = lambda *a: p._obs.append(a)
    return p


def test_final_without_translation_still_reaches_the_overlay():
    """ollama 没起（translator is None）时，以前整句被 return 掉：不显示也不落盘。"""
    p = _pipeline_for_translate()

    asyncio.run(p._do_translate("final", "大家好。", "zh", 0.0, 120.0, 0.0))

    assert p.emitted, "a recognised sentence must not vanish when translation is unavailable"
    assert p.emitted[0][0] == "大家好。"
    assert p.emitted[0][1] == "", "no translation: the original is shown on its own"


def test_failed_translation_falls_back_to_the_original():
    p = _pipeline_for_translate()
    p.translator = _NoneTranslator()

    asyncio.run(p._do_translate("final", "测试一下。", "zh", 0.0, 120.0, 0.0))

    assert [e[0] for e in p.emitted] == ["测试一下。"]
    assert p.states and p.states[0][0] == "error", "the user is told why only the source is shown"


def test_partial_without_translation_still_updates_the_subtitle():
    p = _pipeline_for_translate()
    seen = []
    p.overlay.set_subtitle = lambda *a, **k: seen.append(a)

    asyncio.run(p._do_translate("partial", "半句", "zh", 0.0, 80.0, 0.0))

    assert seen and seen[0][0] == "半句"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
