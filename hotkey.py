"""Global hotkeys without a keyboard hook: Win32 ``RegisterHotKey`` + a message thread.

Why ``RegisterHotKey`` and not ``SetWindowsHookEx``/``keyboard``?

* RegisterHotKey is per-process and does not need a low-level hook, so it cannot trip
  anti-cheat/anti-macro software and costs nothing while idle, and only the combinations
  you configure are consumed — typing Alt-Tab or Ctrl-C in another app still works.
* It needs a message loop in the *same* thread that registers, hence the thread below.

Config shape::

    "hotkeys": {
        "ctrl+alt+p": "pause",
        "ctrl+alt+o": "mode",
        "ctrl+alt+h": "hist",
        "ctrl+alt+c": "clear",
        "ctrl+alt+q": "quit"
    }

Actions are names registered by the app (see :meth:`HotkeyManager.bind`); an unknown
action is reported and ignored instead of killing the app.
"""
from __future__ import annotations

import ctypes
import sys
import threading
from ctypes import wintypes

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_NAMED = {
    "space": 0x20, "tab": 0x09, "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B,
    "backspace": 0x08, "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pagedown": 0x22, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "plus": 0xBB, "minus": 0xBD, "comma": 0xBC, "period": 0xBE, "slash": 0xBF,
    "semicolon": 0xBA, "quote": 0xDE, "backtick": 0xC0, "bracketleft": 0xDB,
    "bracketright": 0xDD, "backslash": 0xDC,
}
_MODS = {
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL,
    "alt": MOD_ALT, "shift": MOD_SHIFT,
    "win": MOD_WIN, "meta": MOD_WIN, "super": MOD_WIN, "cmd": MOD_WIN,
}


def parse(spec: str) -> tuple[int, int] | None:
    """``"ctrl+alt+p"`` -> ``(modifiers, virtual_key)``; ``None`` when unusable."""
    if not spec:
        return None
    mods = 0
    key = None
    for raw in str(spec).replace(" ", "").split("+"):
        if not raw:
            continue
        low = raw.lower()
        if low in _MODS:
            mods |= _MODS[low]
            continue
        if key is not None:      # two real keys: not a hotkey
            return None
        if low in _NAMED:
            key = _NAMED[low]
        elif len(raw) == 1 and low.isalnum():
            key = ord(low.upper())
        elif low.startswith("f") and low[1:].isdigit() and 1 <= int(low[1:]) <= 24:
            key = 0x70 + int(low[1:]) - 1
        else:
            return None
    if key is None:
        return None
    # A bare letter would hijack ordinary typing, so require at least one modifier
    if not mods:
        return None
    return mods | MOD_NOREPEAT, key


class HotkeyManager:
    """Registers hotkeys on a dedicated thread and runs the matching callbacks there."""

    def __init__(self) -> None:
        self._actions: dict[str, object] = {}
        self._want: list[tuple[str, str]] = []      # (spec, action)
        self._failed: list[str] = []
        self._thread: threading.Thread | None = None
        self._tid = 0
        self._started = threading.Event()
        self.ok: list[str] = []

    # ---- configuration ----
    def bind(self, name: str, fn) -> None:
        self._actions[name] = fn

    def add_config(self, mapping: dict | None) -> None:
        for spec, action in (mapping or {}).items():
            name = str(action or "").strip()
            text = str(spec or "").strip()
            if text and name:
                self._want.append((text, name))

    @property
    def failed(self) -> list[str]:
        return list(self._failed)

    # ---- lifecycle ----
    def start(self, wait: float = 2.0) -> bool:
        if sys.platform != "win32" or not self._want:
            return False
        if self._thread is not None:
            return True
        self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)
        self._thread.start()
        self._started.wait(wait)
        return bool(self.ok)

    def stop(self) -> None:
        if not self._tid:
            return
        try:
            ctypes.windll.user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)
        except Exception:  # noqa: BLE001
            pass

    # ---- thread body ----
    def _run(self) -> None:
        user32 = ctypes.windll.user32
        self._tid = _get_tid()
        combo: dict[int, str] = {}
        for i, (spec, action) in enumerate(self._want, start=1):
            parsed = parse(spec)
            if parsed is None:
                self._failed.append(f"{spec}: 语法不对（例：ctrl+alt+p）")
                continue
            if action not in self._actions:
                self._failed.append(f"{spec}: 未知动作 {action}")
                continue
            mods, vk = parsed
            if not user32.RegisterHotKey(None, i, mods, vk):
                self._failed.append(f"{spec}: 已被其他程序占用或系统保留")
                continue
            combo[i] = action
            self.ok.append(spec)
        self._started.set()
        if not combo:
            return

        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message != WM_HOTKEY:
                continue
            action = combo.get(int(msg.wParam))
            fn = self._actions.get(action)
            if not fn:
                continue
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                print(f"[hotkey] 动作 {action} 失败: {e}", flush=True)
        for i in combo:
            try:
                user32.UnregisterHotKey(None, i)
            except Exception:  # noqa: BLE001
                pass


def _get_tid() -> int:
    try:
        import ctypes

        return int(ctypes.windll.kernel32.GetCurrentThreadId())
    except Exception:  # noqa: BLE001
        return 0
