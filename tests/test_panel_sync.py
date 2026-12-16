# -*- coding: utf-8 -*-
"""设置面板：程序内部同步重填控件时，不能把设置写回配置。

用户报过「打开设置面板之后，字幕框只剩原文」：面板每次 sync 都会把控件重填一遍
（托盘切显示模式、改热词、调历史行数都会触发），而 Tk 的 Radiobutton 在
`variable.set()` 时照样调用 command。旧的 `_emit` 只看 `_loading`，而它只在 tk 线程
的 _poll 里短暂为真——从别的线程顺手 sync 一下，就会把自己的值当成用户选择再写
回配置。这里锁住三件事：重填不下发、用户真点了才下发、值没变不下发。
"""
from __future__ import annotations

import queue
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import panel  # noqa: E402


def _make(monkeypatch):
    """不建 Tk 窗口，只拿一个对象来试 _emit 的放行条件。"""
    got = []

    def on_change(patch):
        got.append(patch)

    obj = panel.Panel.__new__(panel.Panel)
    obj.q = queue.Queue()
    obj._loading = False
    obj._ui = False
    obj._mode_sent = "both"
    obj.on_change = on_change
    return obj, got


def test_sync_refill_does_not_emit(monkeypatch):
    obj, got = _make(monkeypatch)
    obj._loading = True
    obj._ui = True                 # 上一次用户操作没走完，残留
    obj._emit(subtitle_mode="orig")
    obj._loading = False
    assert got == []


def test_emit_without_user_touch_is_dropped(monkeypatch):
    """tk 线程的 _loading 早就复位了，这时控件回调只可能是程序自己重填的。"""
    obj, got = _make(monkeypatch)
    obj._emit(mic_mode="off")
    obj._emit(max_lines=3)
    assert got == []


def test_real_click_passes_through_once(monkeypatch):
    obj, got = _make(monkeypatch)
    obj._touch()
    obj._emit(subtitle_mode="trans")
    obj._emit(subtitle_mode="trans")     # 同一次点击的回声不再下发
    assert got == [{"subtitle_mode": "trans"}]


def test_touch_ignored_while_loading(monkeypatch):
    obj, got = _make(monkeypatch)
    obj._loading = True
    obj._touch()
    obj._loading = False
    obj._emit(font_scale=1.2)
    assert got == []


class _FakeVar:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def test_mode_change_reports_only_on_real_change(monkeypatch):
    obj, got = _make(monkeypatch)
    obj.mode_var = _FakeVar("both")
    obj._touch()
    obj._on_mode()                        # 值没变：重填的回声
    assert got == []
    obj.mode_var.set("orig")
    obj._touch()
    obj._on_mode()
    assert got == [{"subtitle_mode": "orig"}]
    assert obj._mode_sent == "orig"
