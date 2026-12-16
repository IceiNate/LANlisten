"""User-maintained names and terminology for subtitle translation.

The editable file is ``%APPDATA%\\LANlisten\\terms.txt`` (override it with
``glossary_file`` in settings.json).  It is deliberately separate from the
hotword dictionary: hotwords repair the recognized source text, while a term
maps a source word to the spelling the translation should use.

Only entries whose source actually occurs in the current subtitle are placed in
that subtitle's prompt.  A large dictionary therefore costs nothing until one
of its names is on screen.  Each backend gets the same small term block, so the
local model and the optional cloud fallback no longer have to guess spellings.

File syntax::

    # comments
    アリス=艾莉丝                    applies to every active target
    [en] アリス=Alice                only when English is a target
    [zh,en] 桐生=桐生 / Kiryu        only for the listed targets
    [zh] 魔術=>魔术                  =, =>, -> and → are accepted

The file is re-read when its timestamp or size changes; no restart is needed.
A missing or malformed file is ignored, never allowed to break translation.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from threading import Lock

# Keep the per-request addition bounded.  Twenty-four real names plus punctuation
# fits comfortably here; a document full of accidental matches does not bloat the
# prompt or evict much of the model's context.
MAX_TERMS = 24
MAX_CHARS = 800

HINT_HEADER = [
    "# LANlisten 术语表 —— 一行一条，UTF-8 编码，保存后下一条字幕生效",
    "#",
    "# 写法：原文=指定译名，例：アリス=艾莉丝 / 魔術=魔术",
    "# 也可以写 =>、-> 或 →：桐生=>桐生一马",
    "# 不加标签：对所有目标语言生效；只用于某种译文就加目标代码：",
    "#     [en] アリス=Alice",
    "#     [zh,en] 桐生=Kiryu / 桐生",
    "# 以 # 开头的行是注释。只有本句里出现的术语才会发给翻译模型。",
    "# 修听错读音是热词表的职责，这里不改变识别出的原文。",
    "",
]

_TAG_RE = re.compile(r"^\s*\[([^\]]*)\]\s*(.*)$")
_SEP_RE = re.compile(r"\s*(?:=>|->|→|⇒|＝|=)\s*")
_TAG_SPLIT_RE = re.compile(r"[,;，；\s]+")


@dataclass(frozen=True)
class Term:
    source: str
    target: str
    targets: tuple[str, ...] = ()       # empty = all active target languages


def terms_path(cfg: dict | None = None) -> str:
    """Editable glossary path; mirrors hot.hotwords_path()."""
    path = (cfg or {}).get("glossary_file")
    if path:
        return str(path)
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    return os.path.join(base, "LANlisten", "terms.txt")


def parse_line(line: str) -> Term | None:
    """Parse one entry; comments, blank and malformed lines return None."""
    s = (line or "").replace("\ufeff", "").strip()
    if not s or s.startswith("#"):
        return None
    targets: tuple[str, ...] = ()
    m = _TAG_RE.match(s)
    if m:
        # Tags are language codes such as en / zh / ja; deduplicate while preserving order.
        raw_tags = [x.lower() for x in _TAG_SPLIT_RE.split(m.group(1)) if x.strip()]
        targets = tuple(dict.fromkeys(raw_tags))
        s = m.group(2).strip()
    parts = _SEP_RE.split(s, maxsplit=1)
    if len(parts) != 2:
        return None
    source, target = parts[0].strip(), parts[1].strip()
    if not source or not target:
        return None
    return Term(source, target, targets)


def parse_text(text: str) -> tuple[list[Term], int]:
    """Return (valid terms, number of non-comment lines that could not be parsed)."""
    terms: list[Term] = []
    bad = 0
    for line in (text or "").replace("\ufeff", "").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        term = parse_line(s)
        if term is None:
            bad += 1
        else:
            terms.append(term)
    return terms, bad


def read_file(path: str | None = None) -> list[Term]:
    """Read terms; a missing or unreadable file is an empty dictionary."""
    path = path or terms_path()
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            text = fh.read()
    except (OSError, UnicodeError):
        return []
    return parse_text(text)[0]


def write_file(entries: list[Term], path: str | None = None) -> str:
    """Write the canonical editable file (UTF-8, no BOM) and return its path."""
    path = path or terms_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = list(HINT_HEADER)
    for t in entries:
        tag = f"[{','.join(t.targets)}] " if t.targets else ""
        lines.append(f"{tag}{t.source}={t.target}")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def _ascii_word(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _found(source: str, text: str) -> bool:
    """Whether source occurs in text, without matching inside an ASCII word.

    Japanese/Chinese names can be adjacent to particles or other characters, so
    only ASCII letters/digits impose word boundaries (``AI`` must not match the
    tail of ``said``, but ``Alice`` can precede Chinese text without a space).
    """
    if not source or not text:
        return False
    for m in re.finditer(re.escape(source), text, flags=re.IGNORECASE):
        if _ascii_word(source[0]) and m.start() > 0 and _ascii_word(text[m.start() - 1]):
            continue
        if _ascii_word(source[-1]) and m.end() < len(text) and _ascii_word(text[m.end()]):
            continue
        return True
    return False


def _mapping_for(entries: list[Term], target: str) -> dict[str, str]:
    """Global entries overlaid with target-specific entries (specific wins)."""
    merged: dict[str, str] = {}
    for t in entries:
        if not t.targets:
            merged[t.source] = t.target
    for t in entries:
        if target in t.targets:
            merged[t.source] = t.target
    return merged


def render_terms(entries: list[Term], text: str, targets: list[str] | None = None) -> str:
    """Return only glossary entries relevant to this sentence, or an empty string.

    Output lines carry the target code because the same file can hold different
    spellings for Chinese and English, for example. The caller adds the heading.
    """
    tgts = [str(t).strip().lower() for t in (targets or ["zh"]) if str(t).strip()]
    tgts = list(dict.fromkeys(tgts)) or ["zh"]
    lines: list[str] = []
    used = 0
    for tgt in tgts:
        mapping = _mapping_for(entries, tgt)
        for source, target in mapping.items():
            if used >= MAX_TERMS:
                return "\n".join(lines)
            if not _found(source, text or ""):
                continue
            line = f"{tgt} | {source} => {target}"
            if len("\n".join(lines + [line])) > MAX_CHARS:
                return "\n".join(lines)
            lines.append(line)
            used += 1
    return "\n".join(lines)


class Glossary:
    """Lazy mtime-cached glossary shared by one translator (and its fallback)."""

    def __init__(self, path: str | None = None):
        self.path = path or terms_path()
        self._stamp: tuple[int, int] | None = None
        self._entries: list[Term] = []
        self._loaded = False
        self._lock = Lock()

    def _stat(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self.path)
            return (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return None

    def invalidate(self) -> None:
        """Forget the cache so the next sentence reads the file again."""
        with self._lock:
            self._loaded = False

    def entries(self) -> list[Term]:
        stamp = self._stat()
        with self._lock:
            if not self._loaded or stamp != self._stamp:
                # Keep the last good dictionary if a file is unreadable; if it was
                # deleted, an empty list is the honest result.
                self._entries = read_file(self.path) if stamp is not None else []
                self._stamp = stamp
                self._loaded = True
            return list(self._entries)

    def render(self, text: str, targets: list[str] | None = None) -> str:
        entries = self.entries()
        if not entries:
            return ""
        return render_terms(entries, text, targets)
