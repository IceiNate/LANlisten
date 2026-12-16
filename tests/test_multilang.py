"""独立验证 6c 多语言并显：译文解析（mt.parse_multi）、分行预算（overlay._trans_lines）、
配置读取（Pipeline._target_langs）。

（tests/ 被 .gitignore 忽略，本文件不进提交。）
"""
import pytest

import mt
import overlay


# ---------------------------------------------------------------- _target_langs
class _Fake:
    def __init__(self, cfg):
        self.cfg = cfg

    _target_langs = None


def _targets(cfg):
    from LANlisten import Pipeline
    return Pipeline._target_langs(_Fake(cfg))


def test_targets_default_is_empty_meaning_chinese():
    assert _targets({}) == []
    assert _targets({"target_langs": []}) == []
    assert _targets({"target_langs": None}) == []


def test_targets_are_lowercased_and_deduplicated():
    assert _targets({"target_langs": ["ZH", "en", "zh"]}) == ["zh", "en"]


def test_targets_accept_a_string_form():
    assert _targets({"target_langs": "ja, en;ko"}) == ["ja", "en"]
    assert _targets({"target_langs": "zh en"}) == ["zh", "en"]


def test_targets_cap_at_two_and_ignore_blanks():
    assert _targets({"target_langs": ["zh", "en", "ja"]}) == ["zh", "en"]
    assert _targets({"target_langs": ["zh", "  ", ""]}) == ["zh"]


# ---------------------------------------------------------------- parse_multi
def test_single_target_passes_through_untouched():
    assert mt.parse_multi("你好", ["zh"]) == "你好"
    assert mt.parse_multi("hello", []) == "hello"


def test_labelled_reply_is_ordered_by_targets_not_by_model():
    out = "en: Hello there\nzh: 你好呀"
    assert mt.parse_multi(out, ["zh", "en"]) == "你好呀\nHello there"


def test_labels_are_stripped_and_quotes_trimmed():
    out = 'zh：「你好」\nen: "Hello"'
    assert mt.parse_multi(out, ["zh", "en"]) == "你好\nHello"


def test_chinese_labels_normalise_to_codes():
    out = "中文：你好\n英语: Hello"
    assert mt.parse_multi(out, ["zh", "en"]) == "你好\nHello"


def test_bullet_and_dash_prefixes_are_tolerated():
    out = "- zh: 你好\n• en: Hello"
    assert mt.parse_multi(out, ["zh", "en"]) == "你好\nHello"


def test_partial_labelling_keeps_only_the_trusted_line():
    out = "zh: 你好\nHello"
    assert mt.parse_multi(out, ["zh", "en"]) == "你好"


def test_positional_fallback_when_no_labels_at_all():
    out = "你好\nHello"
    assert mt.parse_multi(out, ["zh", "en"]) == "你好\nHello"


def test_unparsable_reply_degrades_to_one_translation():
    out = "这是一整段没有分行也没有标签的译文"
    got = mt.parse_multi(out, ["zh", "en"])
    assert got.strip() == out.strip()      # 宁可只显示一版，也不编造第二版
    assert "\n" not in got


def test_first_occurrence_of_a_label_wins():
    out = "zh: 第一次\nzh: 第二次\nen: Hello"
    assert mt.parse_multi(out, ["zh", "en"]) == "第一次\nHello"


# ---------------------------------------------------------------- _trans_lines
PX = 32
NARROW = 260.0          # 窄到必须换行，宽到一行能放几个词
WIDE = 1300.0           # 默认 1920 屏、width_ratio 0.80 再乘 0.92 的等效宽度
DEF_PX = 28             # config.py 里 font_scale=1.0 对应的默认译文行高


def _joined(paras):
    return "\n".join(paras)


def test_single_language_keeps_the_old_wrapping():
    text = "这是一句很长很长的中文译文，长到必须换行才能放下，而且还要再多几个字以保证超过一行"
    lines = overlay._trans_lines(text, PX, NARROW, 3)
    assert len(lines) >= 2
    assert overlay._trans_lines(text, PX, NARROW, 3) == overlay._wrap(text, PX, NARROW)


def test_two_languages_share_the_line_budget_evenly():
    """每种语言分到的行数 = max_lines // 语言数；`_trans_lines` 本身仍是硬裁。"""
    text = _joined(["中文译文", "English translation"])
    lines = overlay._trans_lines(text, PX, NARROW, 2)
    assert lines == ["中文译文", "English"]


LONG_ZH = "他说今天天气不错，所以我们决定出去走走，顺便去那家新开的咖啡馆看看"
LONG_EN = ("He said the weather was nice today, so we decided to go out for a walk "
           "and also check out that newly opened cafe on the corner")


def test_fit_trans_shrinks_instead_of_cutting_two_languages():
    """两语言放不下时先缩字号：整句都要在，尾部不能消失。"""
    px, lines = overlay._fit_trans(_joined([LONG_ZH, LONG_EN]), DEF_PX, WIDE, 2)
    assert px < DEF_PX, "应该靠缩字号解决，而不是直接裁"
    joined = "".join(lines)
    assert "corner" in joined
    for w in LONG_EN.split():
        assert w in joined, f"丢了 {w}"
    assert "咖啡馆" in joined
    assert len(lines) == 2, "两种语言各占一行"


def test_fit_trans_single_language_keeps_full_size_when_two_lines_are_enough():
    px, lines = overlay._fit_trans(LONG_EN, DEF_PX, WIDE, 2)
    assert px == DEF_PX
    assert lines == overlay._wrap(LONG_EN, DEF_PX, WIDE)


def test_fit_trans_cuts_only_as_a_last_resort():
    """缩到 0.72 仍然放不下才裁，且缩到下限为止。"""
    huge = _joined([LONG_ZH * 6, LONG_EN * 6])
    px, lines = overlay._fit_trans(huge, DEF_PX, WIDE, 2)
    assert px == max(16, int(DEF_PX * 0.72))
    assert len(lines) <= 2
    assert len("".join(lines)) < len(huge)


def test_a_long_first_translation_cannot_erase_the_second_language():
    long_zh = "这是一段非常长的中文译文" * 4
    text = _joined([long_zh, "English"])
    lines = overlay._trans_lines(text, PX, NARROW, 2)
    assert "English" in lines                     # 第二语言必须还在
    assert len(lines) == 2                        # 每种语言各一行


def test_budget_four_gives_two_lines_each():
    long_zh = "这是一段非常长的中文译文" * 4
    long_en = "a fairly long english translation that must wrap somewhere"
    text = _joined([long_zh, long_en])
    lines = overlay._trans_lines(text, PX, NARROW, 4)
    assert len(lines) == 4
    assert len([ln for ln in lines if any("\u4e00" <= c <= "\u9fff" for c in ln)]) == 2
    assert len([ln for ln in lines if not any("\u4e00" <= c <= "\u9fff" for c in ln)]) == 2


def test_blank_paragraphs_are_ignored():
    text = "中文\n\n\nEnglish"
    assert overlay._trans_lines(text, PX, NARROW, 2) == ["中文", "English"]


def test_empty_text_yields_no_lines():
    assert overlay._trans_lines("", PX, NARROW, 2) == []


def test_line_cap_of_one_returns_one_line_per_language():
    """max_lines=1 时 off-trans 仍返回两行（每种语言一行），由调用方按 max_lines 裁剪，
    也就是**第二种语言最终会被裁掉**。这是已知边界，单独钉住以免悄悄变化。"""
    text = _joined(["中文", "English"])
    lines = overlay._trans_lines(text, PX, NARROW, 1)
    assert lines == ["中文", "English"]
    assert lines[:1] == ["中文"]     # 调用方 overlay.py:736-737 的裁剪结果
