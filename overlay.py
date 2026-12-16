"""LANlisten subtitle overlay: always-on-top, click-through, draggable and resizable.

Per-pixel alpha via a Win32 layered window (UpdateLayeredWindow); rendering via Pillow.
Normally it swallows no mouse events at all; in "adjust mode" it can be dragged,
zoomed with the wheel, and locked with a right click.
"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes as wt
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------- DPI ----------
try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:  # noqa: BLE001
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        pass

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

# ---------- Constants ----------
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
WS_POPUP = 0x80000000
ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
BI_RGB = 0
DIB_RGB_COLORS = 0
SW_HIDE = 0
SW_SHOWNOACTIVATE = 4
WM_DESTROY = 0x0002
WM_CLOSE = 0x0010
WM_TIMER = 0x0113
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_MOUSEWHEEL = 0x020A
WM_SETCURSOR = 0x0020
WM_APP_RENDER = 0x8000 + 1
GWL_EXSTYLE = -20
IDC_SIZEALL = 32646

SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN = 76, 77
SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN = 78, 79

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.UINT), ("style", wt.UINT), ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
        ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON), ("hCursor", wt.HANDLE),
        ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR),
        ("lpszClassName", wt.LPCWSTR), ("hIconSm", wt.HICON),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
        ("biPlanes", wt.WORD), ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wt.DWORD),
        ("biClrImportant", wt.DWORD),
    ]


class RGBQUAD(ctypes.Structure):
    _fields_ = [("rgbBlue", ctypes.c_ubyte), ("rgbGreen", ctypes.c_ubyte),
                ("rgbRed", ctypes.c_ubyte), ("rgbReserved", ctypes.c_ubyte)]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", RGBQUAD * 1)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


user32.UpdateLayeredWindow.argtypes = [
    wt.HWND, wt.HDC, ctypes.POINTER(wt.POINT), ctypes.POINTER(SIZE),
    wt.HDC, ctypes.POINTER(wt.POINT), wt.COLORREF, ctypes.POINTER(BLENDFUNCTION), wt.DWORD,
]
user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.RegisterClassExW.restype = wt.WORD
user32.CreateWindowExW.argtypes = [
    wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
]
user32.CreateWindowExW.restype = wt.HWND
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
user32.ShowWindow.restype = wt.BOOL
user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.PostMessageW.restype = wt.BOOL
user32.SetTimer.argtypes = [wt.HWND, ctypes.c_size_t, wt.UINT, wt.LPVOID]
user32.SetTimer.restype = ctypes.c_size_t
user32.KillTimer.argtypes = [wt.HWND, ctypes.c_size_t]
user32.KillTimer.restype = wt.BOOL
user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
user32.GetMessageW.restype = wt.BOOL
user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
user32.DispatchMessageW.restype = LRESULT
user32.PostQuitMessage.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int
user32.GetWindowLongW.argtypes = [wt.HWND, ctypes.c_int]
user32.GetWindowLongW.restype = ctypes.c_long
user32.SetWindowLongW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_long]
user32.SetWindowLongW.restype = ctypes.c_long
user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
user32.GetCursorPos.restype = wt.BOOL
user32.SetCapture.argtypes = [wt.HWND]
user32.SetCapture.restype = wt.HWND
user32.ReleaseCapture.argtypes = []
user32.ReleaseCapture.restype = wt.BOOL
user32.SetCursor.argtypes = [wt.HANDLE]

gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.DeleteDC.argtypes = [wt.HDC]
gdi32.DeleteDC.restype = wt.BOOL
gdi32.SelectObject.argtypes = [wt.HDC, wt.HANDLE]
gdi32.SelectObject.restype = wt.HANDLE
gdi32.DeleteObject.argtypes = [wt.HANDLE]
gdi32.DeleteObject.restype = wt.BOOL
gdi32.CreateDIBSection.argtypes = [
    wt.HDC, ctypes.POINTER(BITMAPINFO), wt.UINT,
    ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD,
]
gdi32.CreateDIBSection.restype = wt.HBITMAP

kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
kernel32.GetModuleHandleW.restype = wt.HINSTANCE

# ---------- Fonts ----------
FONT_DIR = r"C:\Windows\Fonts"
CJK_CANDIDATES = ["msyhbd.ttc", "msyh.ttc", "simhei.ttf", "Deng.ttf"]
KO_CANDIDATES = ["malgunbd.ttf", "malgun.ttf", "gulim.ttc", "batang.ttc"]


def _first_existing(names) -> str | None:
    import os
    for n in names:
        p = os.path.join(FONT_DIR, n)
        if os.path.exists(p):
            return p
    return None


CJK = _first_existing(CJK_CANDIDATES)
KO = _first_existing(KO_CANDIDATES) or CJK


@lru_cache(maxsize=96)
def _font(path: str, px: int):
    return ImageFont.truetype(path, px)


def _is_hangul(ch: str) -> bool:
    o = ord(ch)
    return (0xAC00 <= o <= 0xD7A3) or (0x1100 <= o <= 0x11FF) or (0x3130 <= o <= 0x318F)


def _runs(text: str):
    out, cur, curko = [], "", None
    for ch in text:
        ko = _is_hangul(ch)
        if curko is None or ko == curko:
            cur += ch
            curko = ko
        else:
            out.append((cur, KO if curko else CJK))
            cur, curko = ch, ko
    if cur:
        out.append((cur, KO if curko else CJK))
    return out


def _line_width(text: str, px: int) -> float:
    return sum(_font(path, px).getlength(seg) for seg, path in _runs(text))


def _fade(img: Image.Image, f: float) -> Image.Image:
    """Lower alpha across the whole image (per-line fade-out for history subtitles)."""
    f = max(0.0, min(1.0, float(f)))
    if f >= 0.999:
        return img
    r, g, b, a = img.split()
    a = a.point(lambda v: int(v * f))
    return Image.merge("RGBA", (r, g, b, a))


def _wrap(text: str, px: int, max_w: float) -> list[str]:
    if not text:
        return []
    if "\n" in text:
        # Explicit paragraphs: multi-language captions put one language per line and
        # each must wrap on its own, never reflow into the other language's text.
        out: list[str] = []
        for part in text.split("\n"):
            out.extend(_wrap(part, px, max_w))
        return out
    if _line_width(text, px) <= max_w:
        return [text]
    tokens, buf = [], ""
    for ch in text:
        if ch == " ":
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(" ")
        elif _is_hangul(ch) or "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff":
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
        else:
            buf += ch
    if buf:
        tokens.append(buf)

    lines, cur = [], ""
    for tok in tokens:
        trial = cur + tok
        if _line_width(trial, px) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur.rstrip())
            cur = "" if tok == " " else tok
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def _trans_lines(text: str, px: int, max_w: float, max_lines: int) -> list[str]:
    """Wrap translated text, keeping one line per language when several are shown.

    A single language keeps the old behaviour (the caller shrinks the font until it
    fits). With two languages the total cap `max_lines` is split evenly, so a long
    first translation can never push the second language off the screen entirely.
    """
    parts = [p for p in (text or "").split("\n") if p.strip()]
    if len(parts) <= 1:
        return _wrap(text, px, max_w)
    per = max(1, max_lines // len(parts))
    out: list[str] = []
    for p in parts:
        out.extend(_wrap(p, px, max_w)[:per])
    return out


def _fit_trans(trans: str, base_zh: int, max_w: float,
               max_lines: int) -> tuple[int, list[str]]:
    """Shrink the translation font until every language fits its own share of lines.

    ``_trans_lines`` hands each language ``max_lines // n`` lines, so measuring the total
    is useless: in two-language mode the total is always ``<= max_lines`` and the loop
    would stop on the first pass, silently cutting the tail of a long translation
    instead of shrinking it. Returns ``(px, lines)``.
    """
    text = trans or ""
    parts = [p for p in text.split("\n") if p.strip()]
    per = max(1, max_lines // len(parts)) if len(parts) > 1 else max_lines

    def _fits(px: int) -> bool:
        if len(parts) <= 1:
            return len(_wrap(text, px, max_w)) <= max_lines
        return all(len(_wrap(p, px, max_w)) <= per for p in parts)

    px = base_zh
    for shrink in (1.0, 0.92, 0.85, 0.78, 0.72):
        px = max(16, int(base_zh * shrink))
        if _fits(px):
            break
    lines = _trans_lines(text, px, max_w, max_lines)
    if len(lines) > max_lines:
        lines = lines[:max_lines]        # 缩到底仍然放不下：这才裁
    return px, lines


def _text_layer(lines: list[str], px: int, color, line_gap: float = 1.22,
                crop: bool = True) -> Image.Image:
    if not lines:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    asc, desc = _font(CJK, px).getmetrics()
    line_h = int((asc + desc) * line_gap)
    pad = int(px * 0.35)
    w = int(max(_line_width(ln, px) for ln in lines)) + pad * 2
    h = line_h * len(lines) + pad * 2
    img = Image.new("RGBA", (max(w, 2), max(h, 2)), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        x = pad
        y = pad + i * line_h
        for seg, path in _runs(ln):
            f = _font(path, px)
            d.text((x, y), seg, font=f, fill=color, anchor="la")
            x += f.getlength(seg)
    if not crop:
        return img
    return img.crop(img.getbbox() or (0, 0, 1, 1))


def display_mode(cfg: dict) -> str:
    """Which layers to draw: "both" | "orig" | "trans". Old show_original still honored."""
    m = str(cfg.get("subtitle_mode") or "").strip().lower()
    if m in ("both", "orig", "trans"):
        return m
    return "both" if cfg.get("show_original", True) else "trans"


class SubtitleOverlay:
    """cfg is owned externally (dict); call apply_cfg after changing it to take effect."""

    def __init__(self, cfg: dict, save_cb=None, on_adjust_change=None):
        self.cfg = cfg
        self.save_cb = save_cb
        self.on_adjust_change = on_adjust_change

        self._lock = threading.Lock()
        # Rendering runs on the window thread (wm_timer / wndproc) *and* on the
        # caller's thread, and _create_dib frees the previous DIB whenever the
        # composed height changes. Without this lock one thread can memmove into
        # a buffer another thread has just deleted (access violation writing 0x...).
        self._rlock = threading.RLock()
        self._orig = ""
        self._trans = ""
        self._speaker = ""
        self._prov = False
        self._committed = 0
        self._history: list[tuple[str, str]] = []
        self._hist_anim = 0.0       # 0..1 scroll animation progress (1 = settled in place)
        self._dirty = True
        self._alpha_target = 0.0
        self._alpha = 0.0
        self._adjust = False
        self._drag: dict | None = None

        self.hwnd = None
        self._thread: threading.Thread | None = None
        self._thread_ident: int | None = None
        self._ready = threading.Event()
        self._wndproc_ref = None
        self._dib = None
        self._dib_bits = None
        self._memdc = None
        self._img_size = (1, 1)
        self._composed = None
        self._box = (0, 0, 2, 2)

        self._dpi_aware()
        self.mons = self._enum_monitors()
        self.mon_idx = 0
        self.mon = (0, 0, 1920, 1080)
        self.vx, self.vy, self.vw, self.vh = self._virtual_screen()
        self.screen_w, self.screen_h = self._primary()
        self._pick_monitor()

    # ---------- Public API ----------
    def start(self, timeout: float = 5.0):
        # Start at most once: a second call builds another window and the first one is
        # never reclaimed (两个 LANlistenOverlay，其中一个永远停在 16x16 隐藏).
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="overlay", daemon=True)
        self._thread.start()
        self._ready.wait(timeout)

    def stop(self):
        if self.hwnd:
            user32.PostMessageW(self.hwnd, WM_CLOSE, 0, 0)
        if self._thread:
            self._thread.join(timeout=2.0)
        self._thread = None
        self.hwnd = None

    def set_subtitle(self, original: str, translation: str, provisional: bool = False,
                     committed_len: int = 0, speaker: str = ""):
        with self._lock:
            self._orig = original or ""
            self._trans = translation or ""
            self._speaker = speaker or ""
            self._prov = provisional
            # The first committed_len chars of the original are the "confirmed prefix": draw them
            # in a bright color, and they are not rewritten afterwards
            self._committed = max(0, min(int(committed_len or 0), len(self._orig)))
            self._dirty = True
        self._alpha_target = 1.0 if (self._trans or self._orig) else (1.0 if self._adjust else 0.0)
        self._poke()

    def clear(self):
        with self._lock:
            self._orig = ""
            self._trans = ""
            self._speaker = ""
            self._committed = 0
            self._dirty = True
        self._alpha_target = 1.0 if self._adjust else 0.0
        self._poke()

    def push_history(self, original: str, translation: str):
        """Push original/translation into the history stack once a line finishes playing."""
        if not (original or translation):
            return
        with self._lock:
            self._history.append((original or "", translation or ""))
            if len(self._history) > 24:
                del self._history[:-24]
            self._hist_anim = 1.0
            self._dirty = True
        self._poke()

    def clear_history(self):
        with self._lock:
            self._history.clear()
            self._dirty = True
        self._poke()

    @property
    def history_len(self) -> int:
        with self._lock:
            return len(self._history)

    def apply_cfg(self, patch: dict | None = None):
        if patch:
            self.cfg.update(patch)
            if "monitor" in patch:
                self._pick_monitor()
        self._dirty = True
        if self._adjust:
            self._alpha_target = 1.0
        self._poke()

    @property
    def adjust_mode(self) -> bool:
        return self._adjust

    def set_adjust_mode(self, on: bool):
        on = bool(on)
        if on == self._adjust:
            return
        self._adjust = on
        self._drag = None
        if self.hwnd:
            ex = user32.GetWindowLongW(self.hwnd, GWL_EXSTYLE)
            if on:
                ex &= ~(WS_EX_TRANSPARENT | WS_EX_NOACTIVATE)
            else:
                ex |= (WS_EX_TRANSPARENT | WS_EX_NOACTIVATE)
            user32.SetWindowLongW(self.hwnd, GWL_EXSTYLE, ex)
        self._alpha_target = 1.0 if on else self._alpha_target
        self._dirty = True
        self._poke()
        if self.on_adjust_change:
            try:
                self.on_adjust_change(on)
            except Exception:  # noqa: BLE001
                pass

    def toggle_adjust_mode(self):
        self.set_adjust_mode(not self._adjust)

    def reset_position(self):
        self.cfg["anchor_x"] = 0.5
        self.cfg["anchor_y"] = 0.915
        self.cfg["font_scale"] = 1.0
        self.apply_cfg()
        self._save()

    # ---------- Internals ----------
    def _save(self):
        if self.save_cb:
            try:
                self.save_cb()
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _virtual_screen():
        try:
            return (user32.GetSystemMetrics(SM_XVIRTUALSCREEN),
                    user32.GetSystemMetrics(SM_YVIRTUALSCREEN),
                    user32.GetSystemMetrics(SM_CXVIRTUALSCREEN),
                    user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        except Exception:  # noqa: BLE001
            return 0, 0, 1920, 1080

    @staticmethod
    def _primary():
        try:
            return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        except Exception:  # noqa: BLE001
            return 1920, 1080

    # ---------- Displays ----------
    @staticmethod
    def _dpi_aware():
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            return
        except Exception:  # noqa: BLE001
            pass
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
            return
        except Exception:  # noqa: BLE001
            pass
        try:
            user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _enum_monitors():
        out: list[tuple] = []

        class _RECT(ctypes.Structure):
            _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                        ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

        class _MI(ctypes.Structure):
            _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", _RECT),
                        ("rcWork", _RECT), ("dwFlags", wt.DWORD),
                        ("szDevice", ctypes.c_wchar * 32)]

        proc = ctypes.WINFUNCTYPE(ctypes.c_int, wt.HMONITOR, wt.HDC,
                                  ctypes.POINTER(_RECT), ctypes.c_double)

        def _cb(hmon, hdc, lprc, data):
            mi = _MI()
            mi.cbSize = ctypes.sizeof(_MI)
            user32.GetMonitorInfoW(hmon, ctypes.byref(mi))
            r = mi.rcMonitor
            out.append((mi.szDevice, r.left, r.top, r.right - r.left,
                        r.bottom - r.top, bool(mi.dwFlags & 1)))
            return 1

        try:
            user32.EnumDisplayMonitors(None, None, proc(_cb), 0)
        except Exception:  # noqa: BLE001
            pass
        if not out:
            w, h = SubtitleOverlay._primary()
            out = [("", 0, 0, w, h, True)]
        out.sort(key=lambda m: (not m[5], m[1]))
        return out

    def _pick_monitor(self):
        try:
            idx = int(self.cfg.get("monitor", -1))
        except Exception:  # noqa: BLE001
            idx = -1
        if not (0 <= idx < len(self.mons)):
            idx = next((i for i, m in enumerate(self.mons) if m[5]), 0)
        self._set_monitor(idx)

    def _set_monitor(self, idx: int):
        idx = max(0, min(int(idx), len(self.mons) - 1))
        self.mon_idx = idx
        self.cfg["monitor"] = idx
        _dev, l, t, w, h, _p = self.mons[idx]
        self.mon = (l, t, w, h)
        self.screen_w, self.screen_h = w, h

    def _monitor_at(self, px: int, py: int) -> int:
        for i, (_d, l, t, w, h, _p) in enumerate(self.mons):
            if l <= px < l + w and t <= py < t + h:
                return i
        return self.mon_idx

    def _poke(self):
        if self.hwnd:
            user32.PostMessageW(self.hwnd, WM_APP_RENDER, 0, 0)

    def _run(self):
        self._thread_ident = threading.get_ident()
        hinst = kernel32.GetModuleHandleW(None)
        cls = "LANlistenOverlay"
        self._wndproc_ref = WNDPROC(self._wndproc)
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.style = 0
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.hCursor = None
        wc.hbrBackground = None
        wc.lpszClassName = cls
        if not user32.RegisterClassExW(ctypes.byref(wc)):
            err = ctypes.get_last_error()
            if err != 1410:
                print(f"[overlay] RegisterClassExW 失败 err={err}", flush=True)

        ex = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        self.hwnd = user32.CreateWindowExW(
            ex, cls, "LANlisten", WS_POPUP, 0, 0, 16, 16, None, None, hinst, None
        )
        if not self.hwnd:
            print(f"[overlay] 创建窗口失败 err={ctypes.get_last_error()}", flush=True)
            self._ready.set()
            return

        try:
            self._create_dib(16, 16)
        except OSError as exc:
            print(f"[overlay] 初始化离屏位图失败: {exc}", flush=True)
        self._ready.set()

        msg = wt.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == WM_APP_RENDER:
            self._render()
            if abs(self._alpha - self._alpha_target) > 0.01:
                user32.SetTimer(self.hwnd, 1, 33, None)
            return 0
        if msg == WM_TIMER:
            self._tick_fade()
            return 0
        if msg == WM_SETCURSOR:
            if self._adjust:
                user32.SetCursor(user32.LoadCursorW(None, ctypes.c_void_p(IDC_SIZEALL)))
                return 1
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)
        if msg == WM_LBUTTONDOWN and self._adjust:
            pt = wt.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            bx, by, bw, bh = self._box
            self._drag = {"sx": pt.x, "sy": pt.y, "wx": bx, "wy": by,
                          "W": bw, "H": bh}
            user32.SetCapture(self.hwnd)
            return 0
        if msg == WM_MOUSEMOVE and self._drag:
            pt = wt.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            self._drag_to(pt.x, pt.y)
            return 0
        if msg == WM_LBUTTONUP and self._drag:
            user32.ReleaseCapture()
            self._drag = None
            self._save()
            return 0
        if msg == WM_MOUSEWHEEL and self._adjust:
            raw = (wparam >> 16) & 0xFFFF
            if raw > 32767:
                raw -= 65536
            f = 1.06 if raw > 0 else 1 / 1.06
            self.cfg["font_scale"] = _clamp(float(self.cfg.get("font_scale", 1.0)) * f, 0.5, 2.6)
            self._dirty = True
            self._render()
            self._save()
            return 0
        if msg == WM_RBUTTONDOWN and self._adjust:
            self.set_adjust_mode(False)
            return 0
        if msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _create_dib(self, w: int, h: int):
        """Build the new memory DC and DIB section first, retire the old pair last.

        The old bitmap must never be deleted while it is still the DC's selected
        object: creating the replacement up front and deleting the old DC (which
        deselects the old bitmap) before DeleteObject keeps GDI's bookkeeping sane
        even when a repaint is already in flight.
        """
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        bits = ctypes.c_void_p()
        memdc = gdi32.CreateCompatibleDC(None)
        dib = gdi32.CreateDIBSection(
            memdc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits), None, 0
        ) if memdc else None
        if not (memdc and dib and bits):
            if dib:
                gdi32.DeleteObject(dib)
            if memdc:
                gdi32.DeleteDC(memdc)
            raise OSError(f"离屏位图创建失败 {w}x{h}")

        gdi32.SelectObject(memdc, dib)
        old_dc, old_dib = self._memdc, self._dib
        self._memdc, self._dib, self._dib_bits = memdc, dib, bits
        self._img_size = (w, h)
        if old_dc:
            gdi32.DeleteDC(old_dc)      # deselects old_dib
        if old_dib:
            gdi32.DeleteObject(old_dib)

    def _drop_dib(self):
        """Forget the off-screen bitmap; the next paint rebuilds it from scratch."""
        dc, dib = self._memdc, self._dib
        self._memdc = None
        self._dib = None
        self._dib_bits = None
        self._img_size = (1, 1)
        if dc:
            gdi32.DeleteDC(dc)
        if dib:
            gdi32.DeleteObject(dib)

    def _note_render_error(self, exc: BaseException):
        now = time.monotonic()
        if now - getattr(self, "_last_render_err", -1e9) < 5.0:
            return
        self._last_render_err = now
        print(f"[overlay] 渲染异常，已重建离屏位图: {type(exc).__name__}: {exc}", flush=True)

    # ---------- Rendering ----------
    def _base_px(self):
        fs = float(self.cfg.get("font_scale", 1.0))
        zh = max(22, int(self.screen_h * 0.0315 * fs))
        orig = max(14, int(self.screen_h * 0.0205 * fs))
        return zh, orig

    def _compose(self) -> Image.Image:
        with self._lock:
            orig, trans, prov = self._orig, self._trans, self._prov
            committed = self._committed
            speaker = self._speaker
        if not prov:
            committed = len(orig)      # for a final line, all original text counts as confirmed

        adjust = self._adjust
        mode = display_mode(self.cfg)
        want_orig = mode in ("both", "orig")
        want_trans = mode in ("both", "trans")
        if speaker and orig and want_orig and not prov:
            prefix = f"{speaker}  "
            orig = prefix + orig
            committed = len(orig)
        if not orig and not trans:
            if not adjust:
                return Image.new("RGBA", (2, 2), (0, 0, 0, 0))
            hint = "拖动移动 · 滚轮缩放 · 右键锁定"
            orig, trans, prov = (hint, "", True) if want_orig else ("", hint, True)

        max_w = int(self.screen_w * float(self.cfg.get("width_ratio", 0.80)))
        base_zh, base_orig = self._base_px()
        height_ratio = max(0.30, min(0.95,
                                    float(self.cfg.get("max_height_ratio", 0.72) or 0.72)))
        max_lines = max(1, min(12, int(self.cfg.get("max_lines") or 2)))
        # Stay inside the height ceiling, or the box would be pushed off-screen
        budget = max(1, int((self.screen_h * height_ratio) / max(1, int(base_zh * 1.42))))
        max_lines = min(max_lines, budget)
        gap = int(self.screen_h * 0.006)
        pad_x, pad_y = int(base_zh * 0.85), int(base_zh * 0.42)
        cap_h = int(self.screen_h * height_ratio)

        # History stack, oldest to newest; older lines fade more (like danmaku scrolling up)
        hist_layers: list[tuple[Image.Image, int]] = []
        hist_n = max(0, min(8, int(self.cfg.get("history_count") or 0)))
        if hist_n and not self._adjust:
            with self._lock:
                hist = list(self._history)[-hist_n:]
            if hist:
                hpx = max(14, int(base_zh * 0.78))
                for k, (o, t) in enumerate(hist):
                    if mode == "orig":
                        txt = o.strip()
                    elif mode == "trans":
                        txt = t.strip()
                    else:
                        txt = (t or o).strip()
                    if not txt:
                        continue
                    hlines = _wrap(txt, hpx, max_w * 0.86)
                    if len(hlines) > 2:
                        hlines = hlines[:2]
                    depth = len(hist) - 1 - k          # newest has depth=0
                    fade = max(0.15, 0.68 - 0.17 * depth)
                    himg = _fade(_text_layer(hlines, hpx, (216, 222, 232, 255), crop=False), fade)
                    hist_layers.append((himg, 0))
                if hist_layers:
                    hist_layers.append(
                        (Image.new("RGBA", (1, int(base_zh * 0.38)), (0, 0, 0, 0)), 0))

        zh_lines: list[str] = []
        zh_px = base_zh
        if trans and want_trans:
            zh_px, zh_lines = _fit_trans(trans, base_zh, max_w * 0.92, max_lines)

        orig_lines: list[str] = []
        if orig and want_orig:
            orig_lines = _wrap(orig, base_orig, max_w * 0.92)
            if len(orig_lines) > max_lines:
                orig_lines = orig_lines[:max_lines]

        zh_col = (232, 232, 232, 255) if prov else (255, 255, 255, 255)
        orig_col = (172, 176, 184, 255)

        def _build_layers(o_lines: list[str], z_lines: list[str]):
            ls: list[tuple[Image.Image, int]] = []
            if o_lines:
                # Two colors: draw the full string in dark gray first, then paint the
                # "confirmed prefix" in bright color over the same spot. The prefix is
                # always a prefix of the whole string and the wrap points match exactly,
                # so (0,0) alignment holds. Never crop either pass (top-left is the same
                # ink baseline origin), or the box would jump between states.
                oimg = _text_layer(o_lines, base_orig, orig_col, crop=False)
                if 0 < committed <= len(orig):
                    pre_lines = _wrap(orig[:committed], base_orig, max_w * 0.92)
                    if pre_lines:
                        bright = _text_layer(pre_lines[:len(o_lines)], base_orig,
                                             (243, 245, 250, 255), crop=False)
                        if bright.width <= oimg.width and bright.height <= oimg.height:
                            oimg = oimg.copy()
                            oimg.alpha_composite(bright, (0, 0))
                ls.append((oimg, int(base_orig * 0.30)))
            if z_lines:
                ls.append((_text_layer(z_lines, zh_px, zh_col), int(zh_px * 0.12)))
            return ls

        layers = _build_layers(orig_lines, zh_lines)
        # 高度上限由整框共享：原文与译文加起来不能超过 max_height_ratio，
        # 否则双语模式会各占一份预算，实际高度变成两倍。
        while layers and (sum(l.height for l, _ in layers)
                          + gap * (len(layers) - 1) + pad_y * 2) > cap_h:
            if len(zh_lines) >= len(orig_lines) and len(zh_lines) > 1:
                zh_lines = zh_lines[:-1]
            elif len(orig_lines) > 1:
                orig_lines = orig_lines[:-1]
            else:
                break
            layers = _build_layers(orig_lines, zh_lines)
        if hist_layers:
            # Too much history pushes the box off-screen: drop the oldest lines at the height cap
            while len(hist_layers) > 1:
                est = (sum(l.height for l, _ in hist_layers)
                       + sum(l.height for l, _ in layers)
                       + gap * (len(hist_layers) + len(layers)))
                if est <= cap_h:
                    break
                hist_layers.pop(0)
            layers = hist_layers + layers
        if not layers:
            # Nothing to draw in the selected display mode
            return Image.new("RGBA", (2, 2), (0, 0, 0, 0))

        content_w = max(l.width for l, _ in layers)
        content_h = sum(l.height for l, _ in layers) + gap * (len(layers) - 1)

        W = min(max_w, content_w + pad_x * 2)
        H = content_h + pad_y * 2
        W, H = max(W, 8), max(H, 8)

        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        opacity = float(self.cfg.get("bg_opacity", 0.58))

        def _bg():
            bg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            bd = ImageDraw.Draw(bg)
            r = min(int(base_zh * 0.55), H // 2)
            bd.rounded_rectangle([(0, 0), (W - 1, H - 1)], radius=r,
                                 fill=(6, 7, 10, int(255 * opacity)))
            return bg

        out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if opacity > 0:
            out = Image.alpha_composite(out, _bg())

        # Shadow
        shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        y = pad_y
        for layer, off in layers:
            x = (W - layer.width) // 2 + off
            shadow.paste((0, 0, 0, 235), (x + 2, y + 2), layer.split()[3])
            y += layer.height + gap
        shadow = shadow.filter(ImageFilter.GaussianBlur(max(1.2, base_zh * 0.10)))
        out = Image.alpha_composite(out, shadow)

        y = pad_y
        for layer, off in layers:
            x = (W - layer.width) // 2 + off
            out.paste(layer, (x, y), layer)
            y += layer.height + gap

        if adjust:
            out = self._decorate(out, base_zh)
        return out

    @staticmethod
    def _decorate(img: Image.Image, base_zh: int) -> Image.Image:
        """Adjust-mode appearance: outline plus corner handles."""
        W, H = img.size
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        r = min(int(base_zh * 0.55), H // 2)
        d.rounded_rectangle([(1, 1), (W - 2, H - 2)], radius=r,
                            outline=(110, 205, 255, 210), width=2)
        arm = max(10, int(base_zh * 0.45))
        th = 3
        col = (110, 205, 255, 245)
        for (cx, cy, dx, dy) in ((2, 2, 1, 1), (W - 3, 2, -1, 1),
                                 (2, H - 3, 1, -1), (W - 3, H - 3, -1, -1)):
            a = [cx, cy, cx + dx * arm, cy + dy * th]
            d.rectangle([min(a[0], a[2]), min(a[1], a[3]),
                         max(a[0], a[2]), max(a[1], a[3])], fill=col)
            b = [cx, cy, cx + dx * th, cy + dy * arm]
            d.rectangle([min(b[0], b[2]), min(b[1], b[3]),
                         max(b[0], b[2]), max(b[1], b[3])], fill=col)
        return Image.alpha_composite(img, ov)

    def _render(self):
        # Every GDI call (CreateDIBSection / memmove into the DIB / UpdateLayeredWindow)
        # has to happen on the thread that owns the window. Callers on the ASR thread
        # used to paint inline, which is how a repaint could write into a bitmap that
        # the window thread had just freed ("access violation writing 0x...").
        tid = self._thread_ident
        if tid is not None and threading.get_ident() != tid:
            self._poke()
            return
        with self._rlock:
            try:
                self._render_locked()
            except OSError as exc:
                # Never leave the overlay wedged: drop the broken GDI pair and repaint
                # once. If that fails too, the next change will simply try again.
                self._drop_dib()
                self._composed = None
                self._dirty = True
                self._note_render_error(exc)
                try:
                    self._render_locked()
                except OSError as exc2:
                    self._note_render_error(exc2)

    def _render_locked(self):
        if not self.hwnd:
            return
        with self._lock:
            need = self._dirty
            self._dirty = False
            empty = (not self._orig and not self._trans
                     and not (self._history and int(self.cfg.get("history_count") or 0) > 0))
        if empty and not self._adjust:
            user32.ShowWindow(self.hwnd, SW_HIDE)
            self._alpha = 0.0
            self._composed = None
            return

        if need or self._composed is None:
            self._composed = self._compose()
            if self._composed.width <= 2:
                user32.ShowWindow(self.hwnd, SW_HIDE)
                self._alpha = 0.0
                return

        if self._alpha <= 0.01:
            user32.ShowWindow(self.hwnd, SW_HIDE)
            return

        img = self._composed
        W, H = img.size
        if self._img_size != (W, H):
            self._create_dib(W, H)

        arr = np.array(img, dtype=np.uint8)
        alpha = self._alpha
        if alpha < 0.999:
            arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * alpha).astype(np.uint8)

        a = arr[:, :, 3].astype(np.float32) / 255.0
        bgra = np.empty((H, W, 4), dtype=np.uint8)
        bgra[:, :, 0] = (arr[:, :, 2].astype(np.float32) * a).astype(np.uint8)
        bgra[:, :, 1] = (arr[:, :, 1].astype(np.float32) * a).astype(np.uint8)
        bgra[:, :, 2] = (arr[:, :, 0].astype(np.float32) * a).astype(np.uint8)
        bgra[:, :, 3] = arr[:, :, 3]
        ctypes.memmove(self._dib_bits, bgra.ctypes.data, W * H * 4)

        x, y = self._place(W, H)
        self._box = (x, y, W, H)
        user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)

        pt_dst = wt.POINT(x, y)
        size = SIZE(W, H)
        pt_src = wt.POINT(0, 0)
        blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
        user32.UpdateLayeredWindow(
            self.hwnd, None, ctypes.byref(pt_dst), ctypes.byref(size),
            self._memdc, ctypes.byref(pt_src), 0, ctypes.byref(blend), ULW_ALPHA,
        )

    def _place(self, W: int, H: int):
        ax = _clamp(float(self.cfg.get("anchor_x", 0.5)), 0.0, 1.0)
        ay = _clamp(float(self.cfg.get("anchor_y", 0.915)), 0.0, 1.0)
        l, t, mw, mh = self.mon
        x = int(l + mw * ax - W / 2)
        y = int(t + mh * ay - H)
        x = min(max(x, l), max(l, l + mw - W))
        y = min(max(y, t), max(t, t + mh - H))
        return x, y

    def _drag_to(self, px: int, py: int):
        """Convert the mouse position (screen coordinates) into a new anchor.

        Switches to whichever monitor the cursor is on when crossing screens.
        """
        d = self._drag
        if not d:
            return
        W = max(int(d["W"]), 8)
        H = max(int(d["H"]), 8)
        wx = int(d["wx"]) + (int(px) - int(d["sx"]))
        wy = int(d["wy"]) + (int(py) - int(d["sy"]))
        cx = wx + W // 2
        cy = wy + H // 2
        idx = self._monitor_at(cx, cy)
        if idx != self.mon_idx:
            self._set_monitor(idx)
        l, t, mw, mh = self.mon
        self.cfg["anchor_x"] = _clamp((cx - l) / max(mw, 1), 0.0, 1.0)
        self.cfg["anchor_y"] = _clamp((wy + H - t) / max(mh, 1), 0.0, 1.0)
        self._dirty = True
        self._render()

    def _tick_fade(self):
        step = 0.18
        if abs(self._alpha - self._alpha_target) < 0.02:
            self._alpha = self._alpha_target
            user32.KillTimer(self.hwnd, 1)
            if self._alpha <= 0.01:
                user32.ShowWindow(self.hwnd, SW_HIDE)
            else:
                self._render()
            return
        self._alpha += step if self._alpha_target > self._alpha else -step
        self._alpha = min(max(self._alpha, 0.0), 1.0)
        self._render()


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def demo():
    cfg = {"anchor_x": 0.5, "anchor_y": 0.915, "font_scale": 1.0,
           "bg_opacity": 0.58, "width_ratio": 0.80, "show_original": True}
    ov = SubtitleOverlay(cfg)
    ov.start()
    print("overlay ready", ov.hwnd, "virtual", ov.vx, ov.vy, ov.vw, ov.vh, flush=True)
    script = [
        ("", "", False),
        ("そんなはずないだろ、俺はちゃんと見てたんだ。", "不可能，我可是亲眼看见的。", False),
        ("お前、何者だ？", "你到底是谁？", False),
        ("I never expected things to turn out this way.", "我没想到事情会变成这样。", False),
        ("지금 당장 여기서 나가야 해요.", "你现在必须马上离开这里。", False),
        ("", "", False),
    ]
    for o, t, p in script:
        ov.set_subtitle(o, t, p)
        time.sleep(1.6)
    ov.set_adjust_mode(True)
    print("adjust mode on - drag me", flush=True)
    time.sleep(8)
    ov.set_adjust_mode(False)
    ov.stop()


if __name__ == "__main__":
    demo()
