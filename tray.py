"""LANlisten system tray.

Icon color is the state: green = listening, yellow = paused, red = error,
gray = starting / stopped. The "Adjust subtitle box" entry is checkable, and
"Display content" is a radio group (source + translation / source only /
translation only). "Clear log" truncates the log in place; an error state that
carries a message also raises one tray balloon (backends without balloons just
skip it silently).
"""
from __future__ import annotations

import threading

# pystray 0.19.5 calls ChangeWindowMessageFilterEx on its message-only window.
# This process is not elevated, so that call returns WinError 5 and kills the tray
# thread; substitute a no-op here.
try:
    from pystray._util import win32 as _pystray_win32

    def _noop_change_filter(*args, **kwargs):
        return True

    _pystray_win32.ChangeWindowMessageFilterEx = _noop_change_filter
except Exception:  # noqa: BLE001
    pass

import pystray
from PIL import Image, ImageDraw

APP = "LANlisten"

COLORS = {
    "running": (52, 199, 89, 255),
    "paused": (255, 179, 0, 255),
    "error": (255, 59, 48, 255),
    "boot": (142, 142, 147, 255),
}

STATE_TEXT = {
    "running": "监听中",
    "paused": "已暂停",
    "error": "出错",
    "boot": "启动中",
}

MODE_TEXT = {"both": "原文 + 译文", "orig": "仅原文", "trans": "仅译文"}


def make_icon(state: str, size: int = 64) -> Image.Image:
    color = COLORS.get(state, COLORS["boot"])
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = size // 12
    d.rounded_rectangle([pad, pad, size - pad, size - pad],
                        radius=size // 5, fill=color)
    # Draw two "subtitle bars" in the middle
    c = size // 2
    w1 = size * 0.30
    h = max(2, size // 12)
    d.rounded_rectangle([c - w1, c - size * 0.13, c + w1, c - size * 0.13 + h],
                        radius=h // 2, fill=(255, 255, 255, 240))
    if state == "paused":
        d.rounded_rectangle([c - size * 0.08, c, c + size * 0.08, c + h],
                            radius=h // 2, fill=(255, 255, 255, 240))
    elif state != "error":
        d.rounded_rectangle([c - size * 0.18, c, c + size * 0.18, c + h],
                            radius=h // 2, fill=(255, 255, 255, 240))
    else:
        d.line([c - size * 0.16, c + h, c + size * 0.16, c + h],
               fill=(255, 255, 255, 240), width=h)
    return img


class Tray:
    def __init__(self, on_toggle, on_clear, on_quit, on_adjust, on_orig,
                 on_settings, on_open_log, on_open_dir, state="boot", on_hist=None,
                 on_transcripts=None, on_live=None, on_mode=None, on_hotwords=None,
                 on_obs=None, on_clear_log=None, on_library=None, on_setup=None):
        self.on_hist = on_hist or (lambda: None)
        self.on_transcripts = on_transcripts or (lambda: None)
        self.on_live = on_live or (lambda: None)
        self.on_hotwords = on_hotwords or (lambda: None)
        self.on_obs = on_obs or (lambda: None)
        self.on_clear_log = on_clear_log or (lambda: None)
        self.on_library = on_library or (lambda: None)
        self.on_setup = on_setup or (lambda: None)
        self.hist = True
        self.on_toggle = on_toggle
        self.on_clear = on_clear
        self.on_quit = on_quit
        self.on_adjust = on_adjust
        self.on_orig = on_orig
        self.on_mode = on_mode or (lambda mode: None)
        self.on_settings = on_settings
        self.on_open_log = on_open_log
        self.on_open_dir = on_open_dir

        self.state = state
        self.paused = False
        self.count = 0
        self.adjust = False
        self.mode = "both"
        self.show_orig = True
        # Last error text: it goes into the tooltip, and the same text is never ballooned twice in a row
        self.err_msg = ""
        self._notified = ""
        self._started = threading.Event()
        self.icon = pystray.Icon(APP, make_icon(state), self._title(),
                                 menu=self._build_menu())

    def _title(self) -> str:
        base = STATE_TEXT.get(self.state, "启动中")
        if self.state == "error" and self.err_msg:
            why = self.err_msg if len(self.err_msg) <= 40 else self.err_msg[:39] + "…"
            return f"{APP} · {base} · {why}"
        if self.count and self.state == "running":
            return f"{APP} · {base} · 已识别 {self.count} 句"
        return f"{APP} · {base}"

    # ---- Menu ----
    def _build_menu(self):
        return pystray.Menu(
            pystray.MenuItem(lambda i: self._title(), None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(lambda i: "继续监听" if self.paused else "暂停监听",
                             self._toggle, default=True),
            pystray.MenuItem("清空字幕", lambda i, it: self.on_clear()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("调整字幕框", lambda i, it: self.on_adjust(),
                             checked=lambda i: self.adjust),
            pystray.MenuItem("显示内容", pystray.Menu(
                pystray.MenuItem("原文 + 译文", lambda i, it: self._choose_mode("both"),
                                 checked=lambda i: self.mode == "both", radio=True),
                pystray.MenuItem("仅原文", lambda i, it: self._choose_mode("orig"),
                                 checked=lambda i: self.mode == "orig", radio=True),
                pystray.MenuItem("仅译文", lambda i, it: self._choose_mode("trans"),
                                 checked=lambda i: self.mode == "trans", radio=True),
            )),
            pystray.MenuItem("保留历史字幕", lambda i, it: self.on_hist(),
                             checked=lambda i: self.hist),
            pystray.MenuItem("设置…", lambda i, it: self.on_settings()),
            pystray.MenuItem("编辑热词", lambda i, it: self.on_hotwords()),
            pystray.MenuItem("字幕库…", lambda i, it: self.on_library()),
            pystray.MenuItem("硬件与模型…", lambda i, it: self.on_setup()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("打开日志", lambda i, it: self.on_open_log()),
            pystray.MenuItem("清空日志", lambda i, it: self._clear_log()),
            pystray.MenuItem("打开配置文件夹", lambda i, it: self.on_open_dir()),
            pystray.MenuItem("打开字幕文件夹", lambda i, it: self.on_transcripts()),
            pystray.MenuItem("实时全文（Markdown）", lambda i, it: self.on_live()),
            pystray.MenuItem("复制 OBS 源地址", lambda i, it: self.on_obs()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(f"退出 {APP}", lambda i, it: self.on_quit()),
        )

    def _toggle(self, icon=None, item=None):
        self.paused = not self.paused
        self.set_state("paused" if self.paused else "running")
        self.on_toggle(self.paused)

    # ---- External calls ----
    def set_state(self, state: str, msg=None):
        """Switch the icon (red for "error") and, for a new error, raise one tray balloon.

        ``msg`` goes into the tooltip; the balloon is sent only when the text differs from
        the last one we announced, so a polling caller cannot spam the user.
        """
        if state not in COLORS:
            state = "boot"
        self.state = state
        if state == "error":
            self.err_msg = str(msg or "").strip()
        else:
            self.err_msg = ""
        try:
            self.icon.icon = make_icon(state)
            self.icon.title = self._title()
            self.icon.update_menu()
        except Exception:  # noqa: BLE001
            pass
        if state == "error" and self.err_msg:
            if self.err_msg != self._notified:
                self._notified = self.err_msg
                self.notify(self.err_msg, f"{APP} · 出错")
        else:
            self._notified = ""

    def _clear_log(self, icon=None, item=None):
        """Tray entry: let the app truncate the log; a missing callback is simply a no-op."""
        fn = self.on_clear_log
        if not callable(fn):
            return
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"[tray] 清空日志失败: {e}", flush=True)

    def set_count(self, n: int):
        self.count = n
        try:
            self.icon.title = self._title()
        except Exception:  # noqa: BLE001
            pass

    def set_adjust(self, on: bool):
        self.adjust = bool(on)
        try:
            self.icon.update_menu()
        except Exception:  # noqa: BLE001
            pass

    def _choose_mode(self, mode: str):
        try:
            self.on_mode(mode)
        except Exception:  # noqa: BLE001
            pass
        self.set_mode(mode)

    def set_mode(self, mode: str):
        self.mode = mode if mode in MODE_TEXT else "both"
        self.show_orig = self.mode in ("both", "orig")
        try:
            self.icon.update_menu()
        except Exception:  # noqa: BLE001
            pass

    def set_show_orig(self, on: bool):
        self.set_mode("both" if on else "trans")

    def set_hist(self, on: bool):
        self.hist = bool(on)
        try:
            self.icon.update_menu()
        except Exception:  # noqa: BLE001
            pass

    def notify(self, msg: str, title: str = APP):
        try:
            self.icon.notify(msg, title)
        except Exception:  # noqa: BLE001
            pass

    def start(self, timeout: float = 6.0):
        self.icon.run_detached()
        self._started.wait(timeout)

    def stop(self):
        self._running = False
        try:
            self.icon.stop()
        except Exception:  # noqa: BLE001
            pass
