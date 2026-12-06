"""LANlisten settings panel (tkinter).

A persistent hidden Tk root window; all widget operations run on the tk thread,
and other threads post commands through a queue.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk

import hot

BG = "#16181D"
CARD = "#1E2128"
FG = "#E8EAEE"
SUB = "#8B93A1"
ACC = "#4C9AFF"

LANGS = [("自动识别", "auto"), ("日语", "ja"), ("英语", "en"), ("韩语", "ko"), ("中文", "zh")]
EXPORTS = [("跟随显示内容", "auto"), ("原文 + 译文", "both"), ("仅原文", "orig"), ("仅译文", "trans")]

HOT_HINT = ("一行一条：错=对         不带 = 的行是热词\n"
            "例：ハイタン=ハイタイ / 泰坦尼克 / フォートナイト\n"
            "保存后，下一条字幕就会按新规则显示；已上屏的字幕不会改。")


class Panel:
    def __init__(self, on_change, on_adjust, title="LANlisten 设置",
                 on_hotwords=None, hotwords_path=None):
        self.on_change = on_change
        self.on_adjust = on_adjust
        self.on_hotwords = on_hotwords or (lambda: None)
        self.hot_path = hotwords_path
        self.title = title
        self.q: queue.Queue = queue.Queue()
        self.root = None
        self.win = None
        self.editor = None
        self._loading = False
        self._built = False
        self._thread = None

    # ---------- Public interface ----------
    def start(self):
        self._thread = threading.Thread(target=self._run, name="panel", daemon=True)
        self._thread.start()

    def open(self):
        self.q.put(("open", None))

    def edit_hotwords(self):
        self.q.put(("hotwords", None))

    def stop(self):
        self.q.put(("quit", None))
        if self._thread:
            self._thread.join(timeout=2.0)

    def sync(self, cfg: dict):
        self.q.put(("sync", dict(cfg)))

    def set_adjust(self, on: bool):
        self.q.put(("adjust", bool(on)))

    # ---------- tk thread ----------
    def _run(self):
        try:
            self.root = tk.Tk()
        except Exception:  # noqa: BLE001
            return
        self.root.withdraw()
        try:
            self.root.title(self.title)
        except Exception:  # noqa: BLE001
            pass
        self._build()
        self._poll()
        try:
            self.root.mainloop()
        except Exception:  # noqa: BLE001
            pass

    def _build(self):
        r = self.root
        self.win = tk.Toplevel(r)
        self.win.title(self.title)
        self.win.configure(bg=BG)
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self._hide)
        try:
            self.win.attributes("-topmost", True)
        except Exception:  # noqa: BLE001
            pass

        W, H = 380, 700
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        self.win.geometry(f"{W}x{H}+{(sw - W) // 2}+{max(40, (sh - H) // 3)}")

        pad = 20
        wrap = tk.Frame(self.win, bg=BG)
        wrap.pack(fill="both", expand=True, padx=pad, pady=pad)

        tk.Label(wrap, text="LANlisten", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w")
        tk.Label(wrap, text="实时监听系统声音 · 原文 + 中文翻译",
                 bg=BG, fg=SUB, font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(2, 14))

        # Language
        row = tk.Frame(wrap, bg=BG)
        row.pack(fill="x", pady=(0, 12))
        tk.Label(row, text="识别语言", bg=BG, fg=FG, width=9, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.lang_var = tk.StringVar(value=LANGS[0][0])
        self.cmb = ttk.Combobox(row, textvariable=self.lang_var, state="readonly",
                                values=[n for n, _ in LANGS], width=18)
        self.cmb.pack(side="left")
        self.cmb.bind("<<ComboboxSelected>>", self._on_lang)

        self.scale_font = self._slider(wrap, "字号", 0.6, 2.4, 0.05, self._on_font)
        self.scale_opacity = self._slider(wrap, "背景", 0, 100, 1, self._on_opacity)
        self.scale_lines = self._slider(wrap, "行数", 1, 12, 1, self._on_lines)
        self.scale_width = self._slider(wrap, "宽度", 40, 100, 1, self._on_width)
        self.scale_height = self._slider(wrap, "高度", 30, 90, 1, self._on_height)

        row = tk.Frame(wrap, bg=BG)
        row.pack(fill="x", pady=(6, 12))
        tk.Label(row, text="显示内容", bg=BG, fg=FG, width=9, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.mode_var = tk.StringVar(value="both")
        for text, val in (("原文 + 译文", "both"), ("仅原文", "orig"), ("仅译文", "trans")):
            tk.Radiobutton(row, text=text, value=val, variable=self.mode_var,
                           command=self._on_mode, bg=BG, fg=FG, selectcolor=CARD,
                           activebackground=BG, activeforeground=FG,
                           font=("Microsoft YaHei UI", 9), anchor="w").pack(side="left")

        # What gets written to transcript.txt / .srt / live.html ("auto" follows the mode above)
        row = tk.Frame(wrap, bg=BG)
        row.pack(fill="x", pady=(0, 12))
        tk.Label(row, text="导出内容", bg=BG, fg=FG, width=9, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        self.exp_var = tk.StringVar(value=EXPORTS[0][0])
        self.cmb_exp = ttk.Combobox(row, textvariable=self.exp_var, state="readonly",
                                    values=[n for n, _ in EXPORTS], width=18)
        self.cmb_exp.pack(side="left")
        self.cmb_exp.bind("<<ComboboxSelected>>", self._on_export)

        # Hotword dictionary (hotwords.txt): simple text rules, no need to restart
        hotrow = tk.Frame(wrap, bg=BG)
        hotrow.pack(fill="x", pady=(0, 12))
        tk.Label(hotrow, text="热词替换", bg=BG, fg=FG, width=9, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        tk.Button(hotrow, text="编辑热词", command=self._show_editor, bg=CARD, fg=FG,
                  activebackground="#2A2F38", activeforeground=FG, relief="flat",
                  bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
            side="left", ipadx=10, ipady=3)

        # Adjust mode
        self.btn_adjust = tk.Button(wrap, text="调整字幕框位置", command=self._toggle_adjust,
                                    bg=CARD, fg=FG, activebackground="#2A2F38",
                                    activeforeground=FG, relief="flat", bd=0,
                                    font=("Microsoft YaHei UI", 9), cursor="hand2")
        self.btn_adjust.pack(fill="x", ipady=7, pady=(0, 8))

        tk.Label(wrap, text="调整模式下：拖动移动 · 滚轮缩放 · 右键锁定",
                 bg=BG, fg=SUB, font=("Microsoft YaHei UI", 8)).pack(anchor="w", pady=(0, 14))

        btns = tk.Frame(wrap, bg=BG)
        btns.pack(fill="x", side="bottom")
        tk.Button(btns, text="恢复默认", command=self._reset, bg=CARD, fg=FG,
                  activebackground="#2A2F38", activeforeground=FG, relief="flat",
                  bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
            side="left", expand=True, fill="x", ipady=7, padx=(0, 6))
        tk.Button(btns, text="关闭", command=self._hide, bg=ACC, fg="#FFFFFF",
                  activebackground="#3B82F6", activeforeground="#FFFFFF", relief="flat",
                  bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
            side="left", expand=True, fill="x", ipady=7, padx=(6, 0))

        self._built = True
        self.win.withdraw()

    def _slider(self, parent, label, lo, hi, step, cmd):
        box = tk.Frame(parent, bg=BG)
        box.pack(fill="x", pady=(0, 10))
        head = tk.Frame(box, bg=BG)
        head.pack(fill="x")
        tk.Label(head, text=label, bg=BG, fg=FG, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        val = tk.Label(head, text="", bg=BG, fg=SUB, anchor="e",
                       font=("Microsoft YaHei UI", 9))
        val.pack(side="right")
        s = tk.Scale(box, from_=lo, to=hi, resolution=step, orient="horizontal",
                     showvalue=False, command=cmd, bg=BG, fg=FG, troughcolor=CARD,
                     highlightthickness=0, bd=0, sliderrelief="flat",
                     activebackground=ACC, length=320)
        s.pack(fill="x")
        s._val_label = val
        return s

    # ---------- Events ----------
    def _guard(self):
        return self._loading

    def _emit(self, **patch):
        if self._loading:
            return
        try:
            self.on_change(patch)
        except Exception:  # noqa: BLE001
            pass

    def _on_lang(self, _e=None):
        name = self.lang_var.get()
        code = dict(LANGS).get(name, "auto")
        self._emit(lang=code)

    def _on_font(self, v):
        f = float(v)
        self.scale_font._val_label.config(text=f"{f:.2f}×")
        self._emit(font_scale=f)

    def _on_opacity(self, v):
        i = int(float(v))
        self.scale_opacity._val_label.config(text=f"{i}%")
        self._emit(bg_opacity=i / 100.0)

    def _on_width(self, v):
        i = int(float(v))
        self.scale_width._val_label.config(text=f"{i}%")
        self._emit(width_ratio=i / 100.0)

    def _on_height(self, v):
        i = int(float(v))
        self.scale_height._val_label.config(text=f"{i}%")
        self._emit(max_height_ratio=i / 100.0)

    def _on_lines(self, v):
        i = int(round(float(v)))
        self.scale_lines._val_label.config(text=f"{i} 行")
        self._emit(max_lines=i)

    def _on_mode(self):
        self._emit(subtitle_mode=str(self.mode_var.get()))

    def _on_export(self, _e=None):
        code = dict(EXPORTS).get(self.exp_var.get(), "auto")
        self._emit(export_mode=code)

    def _toggle_adjust(self):
        try:
            self.on_adjust()
        except Exception:  # noqa: BLE001
            pass

    def _reset(self):
        defaults = {"font_scale": 1.0, "bg_opacity": 0.58,
                    "width_ratio": 0.80, "max_height_ratio": 0.72,
                    "max_lines": 2, "subtitle_mode": "both", "export_mode": "auto",
                    "show_original": True,
                    "lang": "auto", "anchor_x": 0.5, "anchor_y": 0.915}
        self._loading = True
        self._set_widgets(defaults)
        self._loading = False
        self._emit(**defaults)

    def _hide(self):
        try:
            self.win.withdraw()
        except Exception:  # noqa: BLE001
            pass

    def _show(self):
        try:
            self.win.deiconify()
            self.win.lift()
            self.win.focus_force()
        except Exception:  # noqa: BLE001
            pass

    # ---------- Hotword editor ----------
    def _show_editor(self):
        """Open the dictionary editor on the tk thread (that is where we already are)."""
        if not self._built:
            return
        if self.editor is not None:
            try:
                self.editor.deiconify()
                self.editor.lift()
                self.editor.focus_force()
                return
            except Exception:  # noqa: BLE001
                self.editor = None
        try:
            self._build_editor()
        except Exception as e:  # noqa: BLE001
            print(f"[panel] 打开热词编辑器失败: {e}", flush=True)

    def _build_editor(self):
        path = self.hot_path or hot.hotwords_path()
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                body = f.read()
        except FileNotFoundError:
            body = "".join(f"# {ln}\n" for ln in hot.HINT_HEADER)
        except Exception as e:  # noqa: BLE001
            body = f"# 读取失败：{e}\n"

        ed = tk.Toplevel(self.root)
        ed.title("LANlisten 热词")
        ed.configure(bg=BG)
        ed.protocol("WM_DELETE_WINDOW", self._close_editor)
        ed.attributes("-topmost", True)
        W, H = 520, 460
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        ed.geometry(f"{W}x{H}+{(sw - W) // 2}+{max(40, (sh - H) // 3)}")

        tk.Label(ed, text="热词与替换规则", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w", padx=14, pady=(12, 2))
        tk.Label(ed, text=HOT_HINT, bg=BG, fg=SUB, justify="left",
                 font=("Microsoft YaHei UI", 8)).pack(anchor="w", padx=14)

        box = tk.Frame(ed, bg=BG)
        box.pack(fill="both", expand=True, padx=14, pady=(8, 8))
        txt = tk.Text(box, bg=CARD, fg=FG, insertbackground=FG, relief="flat", bd=0,
                      wrap="word", font=("Cascadia Mono", 10), undo=True,
                      padx=8, pady=8, height=14)
        sb = tk.Scrollbar(box, command=txt.yview, bg=CARD, troughcolor=BG,
                          relief="flat", bd=0, width=10)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(side="left", fill="both", expand=True)
        txt.insert("1.0", body)

        status = tk.Label(ed, text=f"{path}", bg=BG, fg=SUB, anchor="w",
                          font=("Microsoft YaHei UI", 8))
        status.pack(fill="x", padx=14)

        btns = tk.Frame(ed, bg=BG)
        btns.pack(fill="x", padx=14, pady=(4, 12))

        def save():
            text = txt.get("1.0", "end")
            words, rules = [], []
            for line in text.splitlines():
                got = hot.parse_line(line)
                if got is None:
                    continue
                if got[0] == "rule":
                    rules.append(got[1])
                else:
                    words.append(got[1])
            try:
                hot.write_file(words, rules, path)
            except Exception as e:  # noqa: BLE001
                status.config(text=f"保存失败：{e}", fg="#FF7A7A")
                return
            status.config(text=f"已保存 {len(rules)} 条替换、{len(words)} 个热词 → {path}", fg="#5AD18A")
            # The pipeline reloads the file and the next subtitle uses the new rules
            try:
                self.on_hotwords()
            except Exception:  # noqa: BLE001
                pass

        tk.Button(btns, text="保存", command=save, bg=ACC, fg="#FFFFFF",
                  activebackground="#3B82F6", activeforeground="#FFFFFF", relief="flat",
                  bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
            side="right", ipadx=18, ipady=5)
        tk.Button(btns, text="取消", command=self._close_editor, bg=CARD, fg=FG,
                  activebackground="#2A2F38", activeforeground=FG, relief="flat",
                  bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
            side="right", ipadx=14, ipady=5, padx=(0, 8))
        ed.bind("<Control-s>", lambda _e: save())
        ed.after(120, lambda: txt.focus_force())
        self.editor = ed
        self._editor_text = txt

    def _close_editor(self):
        try:
            if self.editor is not None:
                self.editor.destroy()
        except Exception:  # noqa: BLE001
            pass
        self.editor = None

    # ---------- Sync ----------
    def _set_widgets(self, cfg: dict):
        if not self._built:
            return
        if "lang" in cfg:
            code = cfg["lang"] or "auto"
            name = {v: k for k, v in LANGS}.get(code, LANGS[0][0])
            self.lang_var.set(name)
        if "font_scale" in cfg:
            self.scale_font.set(float(cfg["font_scale"]))
            self.scale_font._val_label.config(text=f"{float(cfg['font_scale']):.2f}×")
        if "bg_opacity" in cfg:
            i = int(round(float(cfg["bg_opacity"]) * 100))
            self.scale_opacity.set(i)
            self.scale_opacity._val_label.config(text=f"{i}%")
        if "width_ratio" in cfg:
            i = int(round(float(cfg["width_ratio"]) * 100))
            self.scale_width.set(i)
            self.scale_width._val_label.config(text=f"{i}%")
        if "max_height_ratio" in cfg:
            i = int(round(float(cfg["max_height_ratio"]) * 100))
            self.scale_height.set(i)
            self.scale_height._val_label.config(text=f"{i}%")
        if "max_lines" in cfg:
            n = max(1, min(12, int(cfg.get("max_lines") or 2)))
            self.scale_lines.set(n)
            self.scale_lines._val_label.config(text=f"{n} 行")
        if "subtitle_mode" in cfg:
            m = str(cfg.get("subtitle_mode") or "both")
            self.mode_var.set(m if m in ("both", "orig", "trans") else "both")
        elif "show_original" in cfg:
            self.mode_var.set("both" if cfg.get("show_original", True) else "trans")
        if "export_mode" in cfg:
            code = str(cfg.get("export_mode") or "auto")
            name = {v: k for k, v in EXPORTS}.get(code, EXPORTS[0][0])
            self.exp_var.set(name)

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "open":
                    self._loading = True
                    self._set_widgets(val or {})
                    self._loading = False
                    self._show()
                elif kind == "sync":
                    self._loading = True
                    self._set_widgets(val or {})
                    self._loading = False
                elif kind == "adjust":
                    self.btn_adjust.config(text="锁定字幕框" if val else "调整字幕框位置",
                                           bg="#2D4A6B" if val else CARD)
                elif kind == "hotwords":
                    self._show_editor()
                elif kind == "quit":
                    self._close_editor()
                    self._hide()
                    self.root.quit()
                    return
        except queue.Empty:
            pass
        except Exception:  # noqa: BLE001
            pass
        try:
            self.root.after(80, self._poll)
        except Exception:  # noqa: BLE001
            pass
