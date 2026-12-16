"""数字规范化 + 日语句读：纯函数单测（不需要任何模型/设备）。"""
import pytest

import norm


@pytest.mark.parametrize("src,want", [
    ("三百二十五", "325"),
    ("一千零五", "1005"),
    ("两千零二十六年", "2026年"),
    ("十五分钟", "15分钟"),
    ("十分钟", "10分钟"),
    ("十二万三千", "123000"),
    ("一亿二千万", "120000000"),
    ("三点五", "3.5"),
    ("二十三点零六", "23.06"),
    ("百分之三十", "30%"),
    ("百分之十二点五", "12.5%"),
    ("第三课", "第3课"),
    ("一个人", "1个人"),
    ("三百円", "300円"),
])
def test_numbers_convert(src, want):
    assert norm.normalize(src) == want


@pytest.mark.parametrize("src", [
    "他十分高兴",        # 十分 = very
    "一流的技术",        # idiom
    "万一你迟到",        # idiom
    "一下就好",          # 一下 is not a quantity
    "21世纪",
    "abc 123 def",
])
def test_numbers_untouched(src):
    assert norm.normalize(src) == src


def test_idempotent():
    for s in ("三百二十五", "百分之三十", "三点五", "十分钟"):
        once = norm.normalize(s)
        assert norm.normalize(once) == once


@pytest.mark.parametrize("src,want", [
    ("今日はいい天気ですね", "今日はいい天気ですね。"),
    ("そうは思いません", "そうは思いません。"),
    ("しかし、そうは思いません", "しかし、そうは思いません。"),
    ("しかしそうは思いません", "しかし、そうは思いません。"),
    ("もう終わりました。", "もう終わりました。"),   # 不重复加句号
    ("これはペンです", "これはペンです。"),
])
def test_ja_punctuation(src, want):
    assert norm.punctuate(src) == want


def test_apply_gates_by_language():
    assert norm.apply("三百二十五", "zh") == "325"
    assert norm.apply("三百二十五", "en") == "三百二十五"     # 英文不转换
    assert norm.apply("これはペンです", "ja") == "これはペンです。"
    assert norm.apply("これはペンです", "zh") == "これはペンです"  # 只有 ja 补句读
    assert norm.apply("三百二十五", "ja", numbers=False) == "三百二十五"


def test_apply_empty():
    assert norm.apply("") == ""
    assert norm.apply("", "ja") == ""
