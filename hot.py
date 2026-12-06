"""Hotword dictionary and post-ASR replacements.

Two mechanisms, because an ASR model is wrong in two different ways:

* **replace_rules** — exact, deterministic rewrites applied to the final text
  (「兰里森」 -> 「LANlisten」, 「泰坦尼可号」 -> 「泰坦尼克号」). This is what a user usually
  means by "hotword": the model keeps getting one specific thing wrong.
* **hotwords** — words that matter, used to *repair near-misses* (「ハイタン」 -> 「ハイタイ」,
  「タイタニクは」 -> 「タイタニックは」). The repair is deliberately narrow: kana only, kana
  runs only, at most two characters of difference.

Why not the usual "prompt the model with the hotword list"? Without sampling Whisper is
close to deterministic, so a prompt can only *add* tokens: a hotword that is not in the
audio turns into a hallucination on every quiet scene, and Whisper already invents loops
on silence. A repair that ships with the text is safer and measurable.

Rules only start at a word boundary, and a fuzzy repair is only made when both sides of
the edit are kana: in Chinese one character is a whole syllable, so 「泰坦尼可」 vs
「泰坦尼克」 is a different word and belongs in replace_rules instead.
"""

from __future__ import annotations

import os
import unicodedata
from difflib import SequenceMatcher

MAX_RULES = 500           # hard cap; keeps one left-to-right pass cheap
MAX_FUZZY_LEN = 24        # longer hotwords are matched exactly only
MIN_FUZZY_KEYS = 3        # fuzzy matching needs at least this many characters
MAX_EDITS = 2             # a repair may differ from the hotword by at most two kana
DEFAULT_FUZZY_SIM = 0.70  # kept for the config key; repairs are kana-limited, not ratio-limited
MIN_PREFIX = 3            # folded characters two kana runs may still share at the start

STRIP_CATEGORIES = ("P", "Z")

# Kana confusions ASR models make: n/ri, small ya/ya, the prolonged sound mark typed as
# an underscore. Folding these means 「ソフトウエア」/「ソフトウェア」 and
# 「ハイタ-」/「ハイター」 are treated as the same word. Folding never deletes a character:
# deleting the prolonged sound mark would make 「タイタニク」 as close to a *different*
# word as to the real one.
_FOLD_MAP = {
    "ン": "イ", "リ": "イ", "ゃ": "や", "ゅ": "ゆ", "ょ": "よ",
    "_": "", "・": "", "ー": "\ue000",
}
_PLACEHOLDER = "\ue000"

# Particles, the endings that close a sentence, and the kana that open words after them.
# A repair may end right before one of these (「タイタニク｜は」, 「ハイタン｜だ」) but never
# in the middle of another kana's word (「フォートナイ｜トだ」 would strand 「ト」).
_OPENERS = frozenset("はがをにでともへやのねよなかださぞぜわないくんつてたですますられませんっる")

HINT_HEADER = [
    "# LANlisten 热词表 —— 每行一条，UTF-8 编码，改完保存即可生效",
    "#",
    "# 写法一（推荐，精确替换）：错=对",
    "#     兰里森=LANlisten",
    "#     泰坦尼可号=泰坦尼克号",
    "# 也可以写 => 或 ->：兰里森=>LANlisten",
    "# 不带等号的行是「热词」：不做替换，只用来修正日语的近似听错（ハイタン→ハイタイ）",
    "# 热词只修假名：汉字的同音错字请用「错=对」写死",
    "# 以 # 开头的行是注释。替换从左到右执行、每条只生效一次。",
    "",
]


def hotwords_path(cfg=None) -> str:
    """Where the user edits the dictionary: %APPDATA%\\LANlisten\\hotwords.txt."""
    path = (cfg or {}).get("hotwords_file")
    if path:
        return str(path)
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    return os.path.join(base, "LANlisten", "hotwords.txt")


def _fold(s: str) -> str:
    """Case/width/punctuation-insensitive form, plus the kana mistakes ASR makes."""
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(_FOLD_MAP.get(ch, ch) for ch in s)
    return "".join(ch for ch in s if unicodedata.category(ch)[0] not in STRIP_CATEGORIES)


def _fold_char(ch: str) -> str:
    """``_fold`` of one character (may be empty, as for spaces and punctuation)."""
    ch = unicodedata.normalize("NFKC", ch).lower()
    return _FOLD_MAP.get(ch, ch)


def _count_folded(text: str, start: int, n: int) -> int:
    """Index just past the ``n``-th folded character of text[start:], mapped back.

    Rules and repairs match on the folded text but have to replace the original, so
    every offset in the folded view needs a way back to the raw string.
    """
    j, seen = start, 0
    while j < len(text) and seen < n:
        folded = _fold_char(text[j])
        if folded and unicodedata.category(folded[-1])[0] not in STRIP_CATEGORIES:
            seen += len(folded)
        j += 1
    return j


def _kana(ch: str) -> bool:
    """Japanese phonograms: what 「ハイタン」 and 「ハイタイ」 have in common."""
    return "\u3041" <= ch <= "\u30ff" or ch == _PLACEHOLDER


def _kana_run_count(a: str, b: str) -> int:
    """Separate kana runs in which ``a`` and ``b`` differ (99: a meaningful char changed)."""
    runs, in_run = 0, False
    for tag, a0, a1, b0, b1 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            in_run = False
            continue
        if not all(_kana(ch) for ch in a[a0:a1] + b[b0:b1]):
            return 99
        if not in_run:
            runs += 1
        in_run = True
    return runs


def _shared(a: str, b: str) -> int:
    """Length of the common prefix of two folded strings."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _dead(ch: str) -> bool:
    """Spaces and punctuation split text into chunks; symbols ("¥", "ﾞ") do not."""
    if not ch:
        return True
    return ch.isspace() or unicodedata.category(ch)[0] == "P"


def _chunk_end(text: str, start: int) -> int:
    """Index of the first space/punctuation at or after ``start`` (the chunk's end)."""
    j = start
    while j < len(text) and not _dead(text[j]):
        j += 1
    return j


def _chunks(text: str) -> list[tuple[int, int, str]]:
    """Runs of characters with nothing between them: (start, end, folded).

    Space and punctuation split chunks; a rule may still *contain* them (「Wi-Fi」), because
    CJK transcripts usually have no spaces while Latin ones do. Chunking alone does not
    decide where a repair may end: see ``Replacer._repair_at``, which also accepts a cut
    just before a particle (「タイタニク｜は」).
    """
    out, start = [], None
    for i, ch in enumerate(text):
        if _dead(ch):
            if start is not None:
                out.append((start, i, _fold(text[start:i])))
                start = None
        elif start is None:
            start = i
    if start is not None:
        out.append((start, len(text), _fold(text[start:])))
    return out


def _first_char_ok(text: str, i: int, c_start: int) -> bool:
    """At a chunk start a rule may follow a space or an opening bracket, never 「。」."""
    if i != c_start or i <= 0:
        return True
    prev = text[i - 1]
    return prev.isspace() or unicodedata.category(prev) in ("Ps", "Pi", "Pf")


def _longest(text: str, table: dict, lo: int, hi: int) -> str | None:
    """The longest key of ``table`` spelled inside text[lo:hi]."""
    best = None
    for key in table:
        end = lo + len(key)
        if end > hi or (best is not None and len(key) <= len(best)):
            continue
        if text.startswith(key, lo) and not _dead(text[end - 1]):
            best = key
    return best


class Replacer:
    """Applies exact rewrites and fuzzy hotword repairs in one left-to-right pass."""

    def __init__(self, hotwords=(), rules=(), fuzzy_sim: float = DEFAULT_FUZZY_SIM,
                 verbose: bool = False, allow_fuzzy: bool = True):
        if isinstance(rules, dict):
            rules = [[k, v] for k, v in rules.items()]
        exact: dict[str, str] = {}
        for a, b in [self._pair(r) for r in rules]:
            if a is not None:
                exact.setdefault(a, b)
        ordered = sorted(exact.items(), key=lambda kv: -len(kv[0]))
        self.truncated = len(ordered) > MAX_RULES
        self.exact = dict(ordered[:MAX_RULES])

        spelled = dict(self.exact)
        dedup: dict[str, str] = {}
        if allow_fuzzy:
            for w in hotwords:
                w = str(w or "").strip()
                folded = _fold(w)
                if MIN_FUZZY_KEYS <= len(w) <= MAX_FUZZY_LEN and len(folded) >= MIN_FUZZY_KEYS:
                    dedup.setdefault(folded, w)
                    spelled.setdefault(w, w)
        self.fuzzy: dict[str, str] = dedup          # folded -> the word as written
        self.spelled = spelled                      # a word already spelled right
        self.fuzzy_sim = float(fuzzy_sim)
        self.verbose = verbose
        self.hits: dict[str, int] = {}
        self.fuzzy_hits: dict[str, int] = {}
        self.log: list[tuple[str, str, str]] = []

    @staticmethod
    def _pair(item):
        """Normalise one rule: {"a": "b"} | ["a", "b"] | ("a", "b") -> (a, b) or (None, None)."""
        if isinstance(item, dict):
            if len(item) != 1:
                return (None, None)
            a, b = next(iter(item.items()))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            a, b = item[0], item[1]
        else:
            return (None, None)
        if a is None or b is None:
            return (None, None)
        a, b = str(a), str(b)
        return (a, b) if a and a != b else (None, None)

    @classmethod
    def from_config(cls, cfg: dict, verbose: bool = False,
                    path: str | None = None) -> "Replacer":
        file_words, file_rules = read_file(path or hotwords_path(cfg))
        cfg_rules = cfg.get("replace_rules") or []
        if isinstance(cfg_rules, dict):
            cfg_rules = [[k, v] for k, v in cfg_rules.items()]
        words = list(file_words) + [str(w) for w in (cfg.get("hotwords") or [])]
        rules = list(file_rules) + list(cfg_rules)
        sim = float(cfg.get("hotword_fuzzy_sim") or DEFAULT_FUZZY_SIM)
        return cls(words, rules, fuzzy_sim=sim, verbose=verbose,
                   allow_fuzzy=bool(cfg.get("hotword_fuzzy", True)))

    @property
    def active(self) -> bool:
        return bool(self.exact or self.fuzzy)

    def __len__(self):
        return len(self.exact) + len(self.fuzzy)

    # -- introspection (log lines, settings page, draft alignment) --------
    @property
    def keys(self):
        """The rule table's left-hand sides (size is capped at MAX_RULES)."""
        return self.exact.keys()

    @property
    def hotwords(self) -> list[str]:
        """Hotwords that can take part in fuzzy repair, deduplicated the way matching sees them."""
        return list(self.fuzzy.values())

    def mapping(self, text: str, upto: int | None = None) -> list[int]:
        """For every output character, the index it occupies in ``text``.

        Drafts re-anchor a already-shown prefix on the finished sentence; a replaced
        span keeps its start so the two stay comparable even when lengths differ.
        """
        limit = len(text) if upto is None else max(0, min(int(upto), len(text)))
        out: list[int] = []
        pos = 0
        for start, end, _src, dst in self.marks(text, upto=limit):
            while pos < start:
                out.append(pos)
                pos += 1
            span = max(1, end - start)
            for k in range(len(dst)):
                out.append(start + min(k, span - 1))
            pos = max(pos, end)
        while pos < limit:
            out.append(pos)
            pos += 1
        return out

    # -- matching -------------------------------------------------------
    def _exact_at(self, text: str, i: int, c_start: int, c_end: int):
        """Longest rule or already-correct hotword at i: (src, dst, replaced) or None."""
        if not _first_char_ok(text, i, c_start):
            return None
        picks = []
        for table, replaced in ((self.exact, True), (self.spelled, False)):
            key = _longest(text, table, i, len(text))
            if key is not None:
                picks.append((len(key), key, table[key], replaced))
        if not picks:
            return None
        _n, key, dst, replaced = max(picks, key=lambda p: (p[0], p[3]))
        return key, dst, replaced

    def _repair_at(self, text: str, i: int, c_start: int):
        """Best repair starting at i: (word, src, score, hit_end) or None.

        The window runs to the chunk end and every cut is tried from the furthest back,
        keeping the longest repair that may end there. A repair ends at the chunk end or
        right before a particle (「タイタニク｜は」 -> 「タイタニックは」); it may also stop
        short of a kana that can open a word of its own (「フォートナイ｜トだ」 stays as it
        is). It may start inside a chunk only right after kana (「それは｜イロンマスク」) and
        never on a hotword that is already spelled right (「タイタニック」 has nothing to
        repair at its tail).
        """
        if not self.fuzzy or not _first_char_ok(text, i, c_start):
            return None
        if i > c_start and not _kana(text[i - 1]):
            return None
        if i > c_start and self._spells(text, i):
            return None
        best = None
        for cut in range(_chunk_end(text, i), i + MIN_FUZZY_KEYS - 1, -1):
            if text[cut - 1] in _OPENERS:
                # Ending the window on a particle would let the matcher spend the
                # particle as the hotword's last kana (「タイタニクは」 -> 「タイタニック」).
                # One character earlier the same repair fires and keeps it.
                continue
            got = self._fuzzy_at(text, i, cut)
            if got is None or got[3] <= i:
                continue
            _word, _src, _score, hit_end = got
            keeps_particle = (hit_end < len(text) and text[hit_end] in _OPENERS
                              and hit_end + 1 == cut)
            if hit_end >= cut or keeps_particle:
                if best is None or got[3] > best[3]:
                    best = got
        return best

    def _spells(self, text: str, i: int) -> bool:
        """True when a rule or hotword is spelled exactly at text[i:]."""
        for key in self.exact:
            if text.startswith(key, i):
                return True
        for key in self.fuzzy.values():
            if text.startswith(key, i):
                return True
        return False

    def _fuzzy_at(self, text: str, i: int, end: int):
        """Best hotword reading of text[i:end] as (word, src, score, hit_end) or None.

        Both sides are folded first (n/ri, small kana, the prolonged sound mark written as
        an underscore), then repaired if they differ by at most two kana in one or two
        runs: ハイタン/ハイタイ and タイタニク/タイタニック are mishearings of one word,
        フォートナイト/フォートナイトト is not. Chinese kanji never repair — one character
        is a whole syllable, so 「泰坦尼可」 is a different word and belongs in rules.
        """
        if not self.fuzzy or end <= i:
            return None
        head = _fold(text[i:end])
        n = len(head)
        if n < MIN_FUZZY_KEYS:
            return None
        cands = []
        for folded, word in self.fuzzy.items():
            size = len(folded)
            if size > n + MAX_EDITS or size < n - MAX_EDITS:
                continue
            if not (_kana_run_count(head, folded) <= MAX_EDITS
                    and _shared(head, folded) >= min(MIN_PREFIX, n, size)):
                continue
            score = round(SequenceMatcher(None, head, folded, autojunk=False).ratio(), 3)
            if size == n and head == folded:
                score = 1.0
            elif score < self.fuzzy_sim:
                continue
            extra = max(0, size - n)            # characters the transcript never wrote
            hit_end = _count_folded(text, i, min(n, size))
            if hit_end > i:
                cands.append(((-extra, n, score), word, hit_end))
        if not cands:
            return None
        cands.sort(key=lambda item: item[0], reverse=True)
        rank, word, hit_end = cands[0]
        return word, text[i:hit_end], rank[2], hit_end

    def _scan(self, text: str):
        """Yield (start, end, src, dst, replaced) for every application, in order.

        Every step moves ``i`` forward, by the match length or by one character, so a
        pass over any text always ends.
        """
        for c_start, c_end, _folded in _chunks(text):
            i = c_start
            while i < c_end:
                hit = self._exact_at(text, i, c_start, c_end)
                if hit is not None:
                    src, dst, replaced = hit
                    yield (i, i + len(src), src, dst, replaced)
                    i += len(src)
                    continue
                got = self._repair_at(text, i, c_start)
                if got is not None:
                    word, src, _score, hit_end = got
                    yield (i, hit_end, src, word, False)
                    i = max(hit_end, i + 1)
                    continue
                i += 1

    def apply(self, text: str) -> str:
        """Text with every rule applied once; each change is recorded in self.log."""
        if not text or not self.active:
            return text
        out: list[str] = []
        pos = 0
        for start, end, src, dst, exact in self._scan(text):
            out.append(text[pos:start])
            out.append(dst)
            pos = end
            if exact:
                self.hits[src] = self.hits.get(src, 0) + 1
            else:
                self.fuzzy_hits[dst] = self.fuzzy_hits.get(dst, 0) + 1
            self.log.append((src, dst, "替换" if exact else "热词修正"))
            if self.verbose:
                print(f"[hot] {src} -> {dst}  ({'替换' if exact else '热词修正'})", flush=True)
            if len(self.log) > 4000:
                del self.log[:2000]
        out.append(text[pos:])
        return "".join(out)

    def marks(self, text: str, upto: int | None = None) -> list[tuple[int, int, str, str]]:
        """Non-mutating scan: every application as (start, end, src, dst)."""
        text = text if upto is None else text[:upto]
        return [(s, e, src, dst) for s, e, src, dst, _x in self._scan(text)]

    # -- diagnostics ----------------------------------------------------
    def summary(self) -> str:
        parts = []
        exact = {k: v for k, v in self.hits.items() if v}
        if exact:
            parts.append("替换 " + ", ".join(f"{k}×{v}" for k, v in sorted(exact.items())))
        if self.fuzzy_hits:
            parts.append("热词修正 "
                         + ", ".join(f"{k}×{v}" for k, v in sorted(self.fuzzy_hits.items())))
        return "；".join(parts) or "未命中"


def is_superseded(short: str, long: str, committed_len: int,
                  replacer: "Replacer | None") -> bool:
    """Would the finished sentence be translated from materially different text?

    A draft translation is reused for the final when ``long`` starts with ``short``.
    That reuse is invalid when a rule rewrites characters inside the *confirmed* prefix
    the draft was built from: the reader was already shown that text, and the final will
    correct it (e.g. rules only fire once the following particle arrives). The retained
    prefix then differs in content, so the translation has to be redone.
    """
    if not short or not long or replacer is None or not long.startswith(short):
        return False
    limit = max(0, min(int(committed_len or 0), len(short)))
    for start, _end, _src, _dst in replacer.marks(short, upto=limit):
        if start < limit:      # a rewrite inside what the reader was shown as confirmed
            return True
    return False


# -- the file on disk ---------------------------------------------------
def parse_line(line: str):
    """One line of hotwords.txt -> ("rule", (wrong, right)) | ("word", word) | None."""
    line = (line or "").strip()
    if not line or line.startswith("#"):
        return None
    for sep in ("=>", "->", "=", "＝"):
        if sep in line:
            a, b = line.split(sep, 1)
            a, b = a.strip(), b.strip()
            if a and b and a != b:
                return ("rule", (a, b))
            return None
    return ("word", line)


def read_file(path: str | None = None) -> tuple[list[str], list[tuple[str, str]]]:
    """(hotwords, rules) from the dictionary file; a missing file is simply empty."""
    path = path or hotwords_path()
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return [], []
    words, rules = [], []
    for line in lines:
        item = parse_line(line)
        if item is None:
            continue
        kind, value = item
        if kind == "rule":
            rules.append(value)
        else:
            words.append(value)
    return words, rules


def write_file(words, rules, path: str | None = None) -> str:
    """Write the dictionary (UTF-8, no BOM) and return the path."""
    path = path or hotwords_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = list(HINT_HEADER)
    for a, b in rules:
        lines.append(f"{a}={b}")
    for w in words:
        lines.append(str(w))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path
