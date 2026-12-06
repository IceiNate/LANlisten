"""Post-ASR text tidying: number normalisation (zh/ja) and Japanese punctuation.

Both features are *presentation* rules that run between ``clean_out()`` and everything
else (overlay / history / file write / MT input), so the screen, the transcript and the
translator all see the same string.

Why not just let the ASR model do it?  The local models return kanji numerals in Chinese
(「三百二十五」) and almost no punctuation in Japanese, which makes both reading and
translation worse.  Rule-based rewriting is deterministic, testable and costs microseconds.

Both rules are deliberately conservative:

* A numeral run is only rewritten when it is a real number: something that has a
  magnitude character (十百千万亿) or at least two digits, and it either stands alone or
  is followed by a measure word / unit.  「一流」「万一」「十分」 and friends are in a
  protection list and never change.
* Japanese punctuation is only *added* at the end of a sentence-like tail and after a
  leading conjunction; existing punctuation is never moved or removed.
"""
from __future__ import annotations

import re
from typing import Iterable

# ---------------------------------------------------------------- numbers

DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
MAGNITUDES = {"十": 10, "百": 100, "千": 1000}
BIG_MAGNITUDES = {"万": 10_000, "萬": 10_000, "亿": 100_000_000, "億": 100_000_000}

NUM_CHARS = "".join(DIGITS) + "".join(MAGNITUDES) + "".join(BIG_MAGNITUDES) + "点點"
NUM_RUN = re.compile(f"[{NUM_CHARS}]+")
# Private-use placeholder that stands in for 「百分之」 while numerals are rewritten.
MASK = "\ue000"

# Measure words / units that make a bare digit safe to turn into a numeral.
UNITS = set(
    "个個只隻次人位名天日号號年月分秒点點元块塊角毛斤两兩米克吨噸度岁歲届屆份条件條张張台"
    "件本辆輛间間层層杯瓶包袋盒箱页頁章课課集句字节節課"
    "％%℃°期批组組局场場轮輪趟倍成折"
)

# Idioms and words where the kanji numeral is part of the spelling, not a quantity.
PROTECTED = (
    "一切", "一样", "一樣", "一般", "一起", "一直", "一定", "一旦", "一些", "一向",
    "一边", "一邊", "一度", "一心", "一流", "一味", "一贯", "一連", "一并", "一带",
    "一致", "一律", "一番", "一并", "一同", "一向", "一时", "一時", "一体", "一套",
    "三思", "三三两两", "十全十美", "万一", "萬一", "千万", "千萬", "万万", "十足",
    "十分", "百般", "千方百计", "半斤八两", "乱七八糟", "七上八下", "九牛一毛",
    "一言九鼎", "四面八方", "五花八门", "十字路口", "二胡", "三明治", "一五一十",
    "唯一", "第一流", "独一无二", "不一", "不二", "无双", "两全", "两全其美",
    "一筹莫展", "一鼓作气", "百发百中", "九九归一", "三十而立", "三心二意",
)
_PROTECTED_RX = re.compile("|".join(sorted(map(re.escape, PROTECTED), key=len, reverse=True)))


def _parse_small(chars: str) -> int | None:
    """Parse a run without 万/亿: 三百二十五 -> 325, 十五 -> 15, 二三 -> 23, 一千零五 -> 1005."""
    if not chars:
        return None
    if not any(c in MAGNITUDES for c in chars):
        # no magnitudes: positional notation, 二三 -> 23
        if all(c in DIGITS for c in chars):
            return int("".join(str(DIGITS[c]) for c in chars))
        return None
    total = 0
    digit = None
    for ch in chars:
        if ch in DIGITS:
            d = DIGITS[ch]
            # 零 in 一千零五 is a placeholder: it must not shift 五 into the tens column
            digit = d if digit is None else (digit * 10 + d if d else digit)
        elif ch in MAGNITUDES:
            m = MAGNITUDES[ch]
            total += (1 if digit is None else digit) * m   # 十五 -> 15
            digit = None
        else:
            return None
    return total + (digit or 0)


def _parse_int(chars: str) -> int | None:
    """Parse a full run including 万/亿 segments, e.g. 十二万三千 -> 123000."""
    if not chars:
        return None
    for big in ("亿", "億", "万", "萬"):
        if big in chars:
            left, _, right = chars.partition(big)
            lv = _parse_int(left) if left else 1
            rv = _parse_int(right) if right else 0
            if lv is None or rv is None:
                return None
            return lv * BIG_MAGNITUDES[big] + rv
    return _parse_small(chars)


def to_number(run: str) -> str | None:
    """Kanji numeral run -> Arabic digits, or None when it is not a number."""
    if not run:
        return None
    # decimals: 三点五 / 三点零五
    for dot in ("点", "點"):
        if dot in run:
            whole, _, frac = run.partition(dot)
            iw = _parse_int(whole) if whole else 0
            if iw is None or not frac or any(c not in DIGITS for c in frac):
                return None
            return f"{iw}." + "".join(str(DIGITS[c]) for c in frac)
    val = _parse_int(run)
    if val is None:
        return None
    return str(val)


def _looks_like_number(run: str, whole_text: str, start: int, end: int) -> bool:
    """Only rewrite runs that are unambiguously quantities."""
    # 百分之三十 -> 30% is handled separately; don't touch the numeral here
    if start >= 3 and whole_text[start - 3:start] == "百分之":
        return False
    if any(c in ("点", "點") for c in run):
        # A decimal such as 三点五 / 二十三点零六
        whole, _, frac = run.partition("点" if "点" in run else "點")
        return bool(frac) and all(c in DIGITS for c in frac)
    if any(m in run for m in MAGNITUDES) or any(m in run for m in BIG_MAGNITUDES):
        return True
    # plain digits: 一二三 (positional) or a single digit in front of a unit
    if len(run) >= 2 and all(c in DIGITS for c in run):
        return True
    nxt = whole_text[end:end + 1]
    return len(run) == 1 and nxt in UNITS


def normalize(text: str, lang: str = "") -> str:
    """Rewrite kanji numerals as Arabic digits (zh/ja only). Idempotent on ASCII text."""
    if not text:
        return text
    # 「百分之」 is a fixed unit prefix, not the number 100: mask it while the numeral
    # runs are rewritten, then restore it before the percent pass.
    masked = text.replace("百分之", MASK + "分之")
    protected_spans = [m.span() for m in _PROTECTED_RX.finditer(masked)]

    def repl(m: re.Match) -> str:
        run, start, end = m.group(0), m.start(), m.end()
        # 「十分」 is protected (very), but 「十分钟」/「十分之」 are quantities
        duration = masked[end:end + 2] in ("分钟", "分之")
        if any(s <= start and end <= e for s, e in protected_spans) and not duration:
            return run
        if not _looks_like_number(run, masked, start, end):
            return run
        num = to_number(run)
        return num if num is not None else run

    out = NUM_RUN.sub(repl, masked).replace(MASK + "分之", "百分之")
    # 百分之三十 -> 30%（loose reading, but this is what viewers expect to see）
    out = re.sub(r"百分之\s*([0-9]+(?:\.[0-9]+)?)", r"\1%", out)
    out = re.sub(r"百分之\s*([零〇一二两兩三四五六七八九十百千万萬亿億]+)",
                 lambda m: (to_number(m.group(1)) or m.group(1)) + "%", out)
    return out


# ---------------------------------------------------------------- Japanese punctuation

# Sentence-final shapes: adding a full stop after these reads naturally.
_JA_END = re.compile(
    r"(?:です|ます|でした|ました|ません|でしょう|ましょう|ください|ですね|ますね|ますよ|ですよ|"
    r"ですか|ますか|ですかね|かしら|だろう|だった|である|"
    r"た|だ|か|ね|よ|わ|の|さ|な|ぞ|ぜ)$"
)
_JA_HAS_END = re.compile(r"[。．.！!？?…、,，]$")
# Leading conjunctions that take a comma in written Japanese.
_JA_CONJ = re.compile(
    r"^(そして|しかし|また|でも|だから|それで|ところで|ちなみに|つまり|たとえば|例えば|なお|ただ|"
    r"ただし|一方|さらに|ちなみに|要するに|結果的に)(?![、,。])"
)


def punctuate(text: str) -> str:
    """Add a trailing 。 and a comma after a leading conjunction. Never removes anything."""
    if not text:
        return text
    out = text.rstrip()
    if not out:
        return text

    m = _JA_CONJ.match(out)
    if m and len(out) > len(m.group(1)) + 1:
        out = m.group(1) + "、" + out[len(m.group(1)):]

    if not _JA_HAS_END.search(out) and _JA_END.search(out):
        out += "。"
    return out


# ---------------------------------------------------------------- entry point

def apply(text: str, lang: str = "", numbers: bool = True, punctuate_ja: bool = True) -> str:
    """Run the enabled rules. ``lang`` is the detected/produced language ("ja"/"zh"/...)."""
    if not text:
        return text
    lang = (lang or "").lower()
    if numbers and lang in ("zh", "ja", "ko", ""):
        text = normalize(text, lang)
    if punctuate_ja and lang == "ja":
        text = punctuate(text)
    return text
