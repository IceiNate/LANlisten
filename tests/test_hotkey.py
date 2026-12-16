"""全局热键解析单测（不需要真的注册，纯字符串 -> (mods, vk)）。"""
import pytest

import hotkey


def test_ctrl_alt_letter():
    mods, vk = hotkey.parse("ctrl+alt+p")
    assert mods & hotkey.MOD_CONTROL and mods & hotkey.MOD_ALT
    assert vk == ord("P")


def test_case_and_spaces():
    assert hotkey.parse(" Ctrl + Alt + P ") is not None
    assert hotkey.parse("CTRL+SHIFT+F5") is not None


def test_function_keys():
    mods, vk = hotkey.parse("ctrl+f12")
    assert vk == 0x70 + 12 - 1


def test_named_keys():
    assert hotkey.parse("alt+space") is not None
    assert hotkey.parse("ctrl+pageup") is not None


@pytest.mark.parametrize("bad", [
    "", "p", "ctrl", "ctrl+alt+", "ctrl+alt++", "ctrl+alt+pp", "ctrl+alt+f25",
    "hyper+x", "ctrl+alt+p+q",
])
def test_invalid(bad):
    assert hotkey.parse(bad) is None


def test_no_modifier_rejected():
    # 单键热键会抢走正常输入，必须拒绝
    assert hotkey.parse("f9") is None
    assert hotkey.parse("space") is None


def test_manager_collects_config():
    m = hotkey.HotkeyManager()
    m.bind("pause", lambda: None)
    m.add_config({"ctrl+alt+p": "pause", "": "x", "ctrl+alt+z": ""})
    assert len(m._want) == 1
