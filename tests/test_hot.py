"""Hotword dictionary + post-ASR replacement: unit and pipeline-level tests.

    python tests\test_hot.py

Pure functions need no audio and no models; the pipeline tests drive the real
``Pipeline._handle`` through the real overlay code path with the models stubbed out,
so they check what the user sees, the archive and the MT input — not just a helper.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
for key in ("APPDATA", "USERPROFILE"):
    if not os.environ.get(key):
        os.environ[key] = str(Path.home())

import hot  # noqa: E402
import LANlisten as L  # noqa: E402  (imports cuda_dlls etc., same as the app)
from hot import Replacer, is_superseded, parse_line  # noqa: E402

FAILS = []


def eq(actual, expected, name):
    if actual != expected:
        FAILS.append(f"{name}: expected {expected!r}, got {actual!r}")


def ok(cond, name):
    if not cond:
        FAILS.append(name)


# ---------------------------------------------------------------- parsing
def test_parse_line():
    eq(parse_line("ハイタン=ハイタイ"), ("rule", ("ハイタン", "ハイタイ")), "rule basic")
    eq(parse_line("肽坦=>泰坦"), ("rule", ("肽坦", "泰坦")), "rule arrow")
    eq(parse_line("  a -> b "), ("rule", ("a", "b")), "rule ascii arrow")
    eq(parse_line("Tycoon -> 大富豪"), ("rule", ("Tycoon", "大富豪")), "rule latin")
    eq(parse_line("ワンピース"), ("word", "ワンピース"), "bare line is a hotword")
    eq(parse_line("# 注释"), None, "comment")
    eq(parse_line("   "), None, "blank")
    eq(parse_line("a=b=c"), ("rule", ("a", "b=c")), "only the first separator splits")
    eq(parse_line("same=same"), None, "no-op rule dropped")
    eq(parse_line("empty="), None, "empty right side dropped")


# ---------------------------------------------------------------- applying
def test_apply_basic():
    r = Replacer([], [["肽坦", "泰坦"]])
    eq(r.apply("We saw the 肽坦 today"), "We saw the 泰坦 today", "simple replace")
    r = Replacer([], [["A", "B"], ["AB", "X"]])
    eq(r.apply("AB"), "X", "longest rule wins")
    r = Replacer([], [["泰坦", "泰坦尼克"]])
    eq(r.apply("泰坦"), "泰坦尼克", "output is never reprocessed")
    eq(Replacer([], {"错": "对"}).apply("这是错的"), "这是对的", "dict rules")
    eq(Replacer([], [("错", "对")]).apply("错的"), "对的", "tuple rules")
    eq(Replacer([], [{"错": "对"}]).apply("这是错的"), "这是对的", "list of one-key dicts")
    eq(r.hits.get("泰坦"), 1, "hit counter")
    eq(Replacer([], [["错", "对"]]).summary(), "未命中", "no hit, no summary")


def test_replaces_once_and_from_the_left():
    r = Replacer([], [["aa", "b"]])
    eq(r.apply("aaaa"), "bb", "adjacent matches both apply")
    r = Replacer([], [["あいう", "か"]])
    eq(r.apply("あいうあいう"), "かか", "repeated source text")
    eq(r.log, [("あいう", "か", "替换"), ("あいう", "か", "替换")], "log records each change")


def test_boundaries():
    r = Replacer([], [["あ", "い"]])
    eq(r.apply("あ あ"), "い い", "rules fire after a space")
    eq(r.apply("。あ"), "。あ", "a rule never starts after sentence punctuation")
    eq(r.apply("「あ」"), "「い」", "a rule may follow an opening bracket")
    r = Replacer([], [["AB", "XY"]])
    eq(r.apply("AB-CD"), "XY-CD", "a hyphen is not a boundary by itself")
    eq(Replacer([], [["Wi-Fi", "WiFi"]]).apply("on the Wi-Fi!"), "on the WiFi!",
       "a rule may contain punctuation")
    eq(Replacer([], [["ハイタン", "ハイタイ"]]).apply("ハイタンだ"), "ハイタイだ",
       "Japanese chunk replaced")
    eq(Replacer([], [["ハイタン", "ハイタイ"]]).apply("ハイタンだと"), "ハイタイだと",
       "a Japanese rule may end its chunk in the middle of the next morpheme")


def test_rule_count_and_truncation():
    rules = [[f"r{i:03d}", f"x{i:03d}"] for i in range(hot.MAX_RULES + 20)]
    r = Replacer([], rules)
    eq(len(r.keys), hot.MAX_RULES, "rule count capped")
    ok(r.truncated is True, "truncated flag")


def test_marks_match_apply():
    """marks() must agree with apply() — the draft alignment depends on it."""
    rules = [["ハイタン", "ハイタイ"], ["ウィスキー", "ウイスキー"]]
    words = ["フォートナイト", "ワンピース"]
    r = Replacer(words, rules)
    text = "ハイタンのウィスキーとフォートナイト"
    built, pos = [], 0
    for start, end, _src, dst in r.marks(text):
        built.append(text[pos:start])
        built.append(dst)
        pos = end
    built.append(text[pos:])
    eq("".join(built), r.apply(text), "marks() == apply()")
    eq(len(r.mapping(text)), len(r.apply(text)), "mapping covers the output")


def test_fuzzy_hotword():
    """A hotword repairs a one-character mishearing, and nothing else moves."""
    r = Replacer(["ハイタイ"])
    eq(r.apply("ハイタンだ"), "ハイタイだ", "fuzzy repair 1/3 kana")
    eq(r.fuzzy_hits.get("ハイタイ"), 1, "fuzzy hit counter")
    eq(r.apply("ハイタイだ"), "ハイタイだ", "an already correct word is left alone")
    eq(r.apply("也许明天会下雨"), "也许明天会下雨", "unrelated text untouched")
    eq(Replacer(["ハイタイ"], allow_fuzzy=False).apply("ハイタンだ"), "ハイタンだ",
       "fuzzy off")
    eq(Replacer(["ハイタ"]).apply("ハイタンだ"), "ハイタンだ", "2-char hotword is exact only")


def test_fuzzy_is_kana_only():
    """Chinese kanji never repair: one character is a whole syllable, so use a rule."""
    r = Replacer(["泰坦尼克号"])
    eq(r.apply("泰坦尼可号"), "泰坦尼可号", "kanji mishearing is not repaired")
    r = Replacer(["泰坦尼克号"], [["泰坦尼可号", "泰坦尼克号"]])
    eq(r.apply("泰坦尼可号"), "泰坦尼克号", "the rule form does repair it")
    r = Replacer(["タイタニック"])
    eq(r.apply("タイタニクは"), "タイタニックは", "longer repair keeps the particle")
    eq(r.apply("タイタニックス"), "タイタニックス", "a word that already ends right is kept")
    eq(r.apply("フォートナイトだ"), "フォートナイトだ", "no spurious extra kana")
    r = Replacer(["イーロン・マスク"])
    eq(r.apply("イーロンマスクが"), "イーロン・マスクが", "a dropped middle dot is repaired")


def test_rule_and_hotword_together():
    r = Replacer(["フォートナイト"], [["フォートナイ", "フォートナイト"]])
    eq(r.apply("フォートナイだ"), "フォートナイトだ", "rule + hotword in one pass")
    r = Replacer(["eスポーツ"])
    eq(r.apply("eスポツ"), "eスポーツ", "a missing long-vowel mark is repaired")

def test_fold_duplicates():
    r = Replacer(["Tycoon", "tycoon", "ＴＹＣＯＯＮ", "", "ab"], [])
    eq(len(r.fuzzy), 1, "folded duplicates merged, short words ignored")


def test_valid_utf8():
    for path in (ROOT / "hot.py", ROOT / "tests" / "test_hot.py"):
        try:
            open(path, "rb").read().decode("utf-8")
        except UnicodeDecodeError as exc:
            FAILS.append(f"{path.name} is not valid UTF-8: {exc}")


def test_file_roundtrip():
    td = Path(__file__).resolve().parent / "tmp_test_hot"
    td.mkdir(exist_ok=True)   # a fixed dir: creating temp dirs is blocked in the dev sandbox
    path = Path(td) / "hotwords.txt"
    hot.write_file(["フォートナイト"], [("ハイタン", "ハイタイ")], str(path))
    raw = path.read_bytes()
    ok(not raw.startswith(b"\xef\xbb\xbf"), "file has no BOM")
    words, rules = hot.read_file(str(path))
    eq(words, ["フォートナイト"], "file hotwords")
    eq(rules, [("ハイタン", "ハイタイ")], "file rules")
    cfg = {"hotwords": [], "replace_rules": {}, "hotword_fuzzy": True}
    r = Replacer.from_config(cfg, path=str(path))
    eq(r.apply("ハイタンだ"), "ハイタイだ", "from_config reads the file")
    eq(hot.read_file(str(Path(td) / "nope.txt")), ([], []), "a missing file is empty")


# ---------------------------------------------------------------- LCP
def _commit(committed, hyp):
    """Replica of the pipeline's committed-prefix rule (grow only, never shrink)."""
    if not committed or hyp.startswith(committed):
        return hyp                      # the confirmed prefix only grows
    if committed.startswith(hyp):
        return committed                # a shorter hypothesis must not retract it
    return L._lcp(committed, hyp)


def test_committed_prefix_with_rules():
    """Rules change length; the confirmed prefix must stay a prefix of the text."""
    r = Replacer([], [["ハイタン", "ハイタイ"]])
    committed = ""
    for raw in ("ハイタン", "ハイタンだ", "ハイタンだと", "ハイタンだと思"):
        text = r.apply(raw)
        committed = _commit(committed, text)
        ok(text.startswith(committed), f"committed is still a prefix ({text})")
    eq(committed, "ハイタイだと思", "prefix content survives a shortened replacement")

    r = Replacer([], [["ペン", "パン"]])
    new = r.apply("ペンを食べる")
    eq(new, "パンを食べる", "length-preserving replace")
    ok(new.startswith(_commit("パンを", new)), "the confirmed prefix stays a prefix")
    eq(len(r.marks("ペンを食べる")), 1, "one mark for a length-preserving rule")
    eq(r.marks("ペンを食べる")[0][:2], (0, 2), "mark span matches the rule length")


def test_is_superseded():
    r = Replacer([], [["ペン", "パン"]])
    ok(is_superseded("ペンを", "ペンを食べた", 2, r), "rewrite inside the prefix -> resend")
    ok(not is_superseded("ペンを", "ペンを食べた", 1, r), "rewrite after the prefix -> reuse")
    ok(not is_superseded("", "abc", 0, r), "empty short text")
    ok(not is_superseded("abc", "xyz", 1, r), "not a prefix")
    ok(not is_superseded("abc", "abc", 3, None), "no replacer")
    ok(not is_superseded("そのまま", "そのままです", 4, Replacer([])), "no rules -> reuse")


# ---------------------------------------------------------------- pipeline
class _StubAsr:
    lang = None

    def __init__(self, text):
        self.text = text

    def transcribe(self, audio, partial=False):
        return {"text": self.text, "lang": "ja", "prob": 1.0, "dur": 1.0, "ms": 1.0,
                "partial": partial}

    def set_lang(self, v):
        self.lang = v


class _StubMt:
    def __init__(self):
        self.seen = []

    async def translate(self, text, lang, ctx, targets=None):
        self.seen.append(text)
        return "译:" + text


class _Overlay:
    """Records what would be drawn; keeps every attribute the pipeline touches."""

    def __init__(self):
        self.calls = []
        self.history = []

    def set_subtitle(self, o, t="", provisional=False, committed_len=0, **kw):
        self.calls.append((o, t, bool(provisional), int(committed_len)))

    def push_history(self, o, t=""):
        self.history.append((o, t))

    def clear(self):
        self.calls.append(("", "", False, 0))

    def apply_cfg(self, *a, **k):
        pass


class _Live:
    def __init__(self):
        self.turns = []

    def add(self, lang, src, dst=None, t=None):
        self.turns.append((lang, src, dst))


def _pipeline(cfg, overlay):
    p = L.Pipeline(cfg, overlay)
    for attr in ("seg", "_idle_watch"):
        try:
            delattr(p, attr)
        except AttributeError:
            pass
    p.seg = type("Seg", (), {"feed": lambda self, f: [], "flush": lambda self: [],
                             "reset": lambda self: None,
                             "set_params": lambda self, **k: None})()
    p.translator = _StubMt()

    class _InlineLoop:
        """Runs the enqueue callback inline, then drains the parked item normally."""

        def call_soon_threadsafe(self, fn, *a):
            fn(*a)
            item = getattr(p, "_pending", None)
            if item is not None:
                p._pending = None
                import asyncio
                asyncio.run(p._do_translate(*item))

    p.mt_loop = _InlineLoop()
    p.live = _Live()
    p.session_dir = Path(tempfile.gettempdir()) / "lanlisten_hot_test"
    p.session_dir.mkdir(exist_ok=True)
    p.cfg["save_transcript"] = False
    p.cfg["save_subtitle_file"] = False
    p._save_transcript = lambda *a, **k: None
    p._save_cues = lambda *a, **k: None
    return p


def test_pipeline_applies_rules_everywhere():
    cfg = dict(L.C.load())
    cfg.update({"replace_rules": [["ハイタン", "ハイタイ"]], "hotwords": ["フォートナイト"],
                "lang": "ja", "mt_backend": "local", "ja_punctuate": False})
    ov = _Overlay()
    p = _pipeline(cfg, ov)
    p.asr = _StubAsr("ハイタンだ フォートナイド")
    p._handle("partial", None, 0.0)
    eq(ov.calls[-1][0], "ハイタイだ フォートナイト", "partial draft is replaced")
    p._handle("final", None, 0.0)
    final = [c for c in ov.calls if c[2] is False][-1]
    eq(final[0], "ハイタイだ フォートナイト", "final on screen is replaced")
    eq(p._last_src, "ハイタイだ フォートナイト", "archive text is replaced")
    ok(p.translator.seen and p.translator.seen[-1] == "ハイタイだ フォートナイト",
       "MT input is replaced")
    eq(p.replacer.hits.get("ハイタン"), 2, "rule counted for both passes")


def test_pipeline_without_rules_is_unchanged():
    cfg = dict(L.C.load())
    cfg.update({"replace_rules": {}, "hotwords": [], "lang": "ja", "ja_punctuate": False})
    ov = _Overlay()
    p = _pipeline(cfg, ov)
    p.asr = _StubAsr("そのままの文です")
    p._handle("partial", None, 0.0)
    eq(ov.calls[-1][0], "そのままの文です", "no rules: text untouched")


def test_hotwords_reload_on_settings():
    cfg = dict(L.C.load())
    cfg.update({"replace_rules": {}})
    ov = _Overlay()
    p = _pipeline(cfg, ov)
    eq(p.replacer.active, False, "starts inactive")
    p.apply_settings({"replace_rules": [["ポテチ", "ポテトチップス"]]})
    ok(p.replacer.active, "replacer rebuilt from settings")
    eq(p.replacer.apply("ポテチだ"), "ポテトチップスだ", "new rule is live")


def test_config_defaults_present():
    import config as C
    for k in ("hotwords", "replace_rules", "hotword_fuzzy", "hotword_fuzzy_sim"):
        ok(k in C.DEFAULTS, f"config default {k}")
    eq(C.DEFAULTS["hotword_fuzzy_sim"], hot.DEFAULT_FUZZY_SIM, "config uses the module default")


def main():
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                FAILS.append(f"{fn.__name__} raised {type(e).__name__}: {e}")
    if FAILS:
        print(f"FAIL {len(FAILS)}")
        for f in FAILS:
            print("  -", f)
        return 1
    print("OK test_hot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
