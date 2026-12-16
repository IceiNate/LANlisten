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
import terms as glossary

BG = "#16181D"
CARD = "#1E2128"
FG = "#E8EAEE"
SUB = "#8B93A1"
ACC = "#4C9AFF"

LANGS = [("自动识别", "auto"), ("日语", "ja"), ("英语", "en"), ("韩语", "ko"), ("中文", "zh")]
EXPORTS = [("跟随显示内容", "auto"), ("原文 + 译文", "both"), ("仅原文", "orig"), ("仅译文", "trans")]
ENGINES = [("自动", "auto"), ("sherpa", "sherpa"), ("whisper", "whisper")]
DEVICES = [("自动", "auto"), ("CUDA", "cuda"), ("CPU", "cpu")]
MICS = [("不录音", "off"), ("混音", "mix"), ("只听麦克风", "only")]

HOT_HINT = ("一行一条：错=对         不带 = 的行是热词\n"
            "例：ハイタン=ハイタイ / 泰坦尼克 / フォートナイト\n"
            "保存后，下一条字幕就会按新规则显示；已上屏的字幕不会改。")

TERMS_HINT = ("一行一条：原文=指定译名（也可写 =>），只影响译文，不改识别原文\n"
              "例：アリス=艾莉丝        需要区分目标语言时：[en] アリス=Alice\n"
              "保存后，下一条包含该词的译文立即按新术语发送；已上屏的字幕不会改。")


class Panel:
    def __init__(self, on_change, on_adjust, title="LANlisten 设置",
                 on_hotwords=None, hotwords_path=None, cfg=None,
                 terms_path=None, on_terms=None, on_library=None, on_setup=None):
        self.on_change = on_change
        self.on_adjust = on_adjust
        self.on_hotwords = on_hotwords or (lambda: None)
        self.hot_path = hotwords_path
        self.terms_path = terms_path
        self.on_terms = on_terms or (lambda: None)
        self.on_library = on_library or (lambda: None)
        self.on_setup = on_setup or (lambda: None)
        self._editor_kind = None
        self.title = title
        # First fill: the caller's cfg seeds every widget before the window is shown
        self._cfg = dict(cfg or {})
        self.q: queue.Queue = queue.Queue()
        self.root = None
        self.win = None
        self.editor = None
        # Scrollable body (see _build): the settings outgrew one screen
        self._wrap = None
        self.body = None
        self._body_win = None
        self.canvas = None
        self.sb = None
        self._sb_pending = False
        self._sb_shown = False
        self._fitted = False
        self._w = 380
        self._pad = 20
        self._loading = False
        self._ui = False           # 这一次控件回调来自真实用户操作
        self._mode_sent = "both"   # 上一次真正下发的显示模式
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
        cfg = dict(cfg)
        self._cfg = cfg
        self.q.put(("sync", cfg))

    def set_adjust(self, on: bool):
        self.q.put(("adjust", bool(on)))

    def post(self, callback):
        """Run a callback on the panel's Tk thread (never call Tk from another thread)."""
        self.q.put(("call", callback))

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
        outer = tk.Frame(self.win, bg=BG)
        outer.pack(fill="both", expand=True, padx=pad, pady=pad)
        self._wrap = outer
        self._pad = pad

        tk.Label(outer, text="LANlisten", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 14, "bold")).pack(anchor="w")
        tk.Label(outer, text="实时监听系统声音 · 原文 + 中文翻译",
                 bg=BG, fg=SUB, font=("Microsoft YaHei UI", 9)).pack(anchor="w", pady=(2, 14))

        # Buttons are packed before the body: the body scrolls, so it can never squeeze them out
        btns = tk.Frame(outer, bg=BG)
        btns.pack(fill="x", side="bottom")
        tk.Button(btns, text="恢复默认", command=self._reset, bg=CARD, fg=FG,
                  activebackground="#2A2F38", activeforeground=FG, relief="flat",
                  bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
            side="left", expand=True, fill="x", ipady=7, padx=(0, 6))
        tk.Button(btns, text="关闭", command=self._hide, bg=ACC, fg="#FFFFFF",
                  activebackground="#3B82F6", activeforeground="#FFFFFF", relief="flat",
                  bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
            side="left", expand=True, fill="x", ipady=7, padx=(6, 0))

        # Scrollable body: "引擎与设备" pushed the panel past one screen
        holder = tk.Frame(outer, bg=BG)
        holder.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(holder, bg=BG, highlightthickness=0, bd=0,
                                width=1, height=1, yscrollincrement=24)
        self.sb = tk.Scrollbar(holder, orient="vertical", command=self.canvas.yview,
                               bg=CARD, troughcolor=BG, activebackground=SUB,
                               relief="flat", bd=0, width=8)
        self.canvas.configure(yscrollcommand=self.sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        wrap = tk.Frame(self.canvas, bg=BG)
        self.body = wrap
        self._body_win = self.canvas.create_window((0, 0), window=wrap, anchor="nw")
        wrap.bind("<Configure>", self._on_body_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.win.bind("<MouseWheel>", self._on_wheel)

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
            rb = tk.Radiobutton(row, text=text, value=val, variable=self.mode_var,
                                command=self._on_mode, bg=BG, fg=FG, selectcolor=CARD,
                                activebackground=BG, activeforeground=FG,
                                font=("Microsoft YaHei UI", 9), anchor="w")
            rb.bind("<Button-1>", self._touch, add="+")
            rb.pack(side="left")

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

        # Translation glossary (terms.txt): names/spellings for the MT prompt, not ASR
        termsrow = tk.Frame(wrap, bg=BG)
        termsrow.pack(fill="x", pady=(0, 12))
        tk.Label(termsrow, text="术语译名", bg=BG, fg=FG, width=9, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        tk.Button(termsrow, text="编辑术语表", command=self._show_terms_editor, bg=CARD, fg=FG,
                  activebackground="#2A2F38", activeforeground=FG, relief="flat",
                  bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
            side="left", ipadx=10, ipady=3)

        # 引擎与设备：启动时读一次，改完要重启；麦克风模式例外，改完立即重建采集设备
        self._section(wrap, "引擎与设备")

        row = self._row(wrap, "识别引擎")
        self.engine_var = tk.StringVar(value=ENGINES[0][0])
        self.cmb_engine = ttk.Combobox(row, textvariable=self.engine_var, state="readonly",
                                       values=[n for n, _ in ENGINES], width=13)
        self.cmb_engine.pack(side="left")
        self.cmb_engine.bind("<<ComboboxSelected>>", self._on_engine)
        self._hint(row, "重启后生效")

        row = self._row(wrap, "模型目录")
        self.ent_model = self._entry(row, "留空自动查找", "model_dir")
        self._hint(row, "重启后生效")

        row = self._row(wrap, "计算设备")
        self.dev_var = tk.StringVar(value=DEVICES[0][0])
        self.cmb_dev = ttk.Combobox(row, textvariable=self.dev_var, state="readonly",
                                    values=[n for n, _ in DEVICES], width=13)
        self.cmb_dev.pack(side="left")
        self.cmb_dev.bind("<<ComboboxSelected>>", self._on_device)
        self._hint(row, "重启后生效")

        row = self._row(wrap, "翻译模型")
        self.ent_ollama = self._entry(row, "Ollama 模型名", "ollama_model")
        self._hint(row, "重启后生效")

        row = self._row(wrap, "麦克风")
        self.mic_var = tk.StringVar(value=MICS[0][0])
        self.cmb_mic = ttk.Combobox(row, textvariable=self.mic_var, state="readonly",
                                    values=[n for n, _ in MICS], width=13)
        self.cmb_mic.pack(side="left")
        self.cmb_mic.bind("<<ComboboxSelected>>", self._on_mic_mode)
        self._hint(row, "改完立即生效")

        self.scale_mic = self._slider(wrap, "麦克风增益", 0.5, 3.0, 0.1, self._on_mic_gain)

        # Adjust mode
        self.btn_adjust = tk.Button(wrap, text="调整字幕框位置", command=self._toggle_adjust,
                                    bg=CARD, fg=FG, activebackground="#2A2F38",
                                    activeforeground=FG, relief="flat", bd=0,
                                    font=("Microsoft YaHei UI", 9), cursor="hand2")
        self.btn_adjust.pack(fill="x", ipady=7, pady=(0, 8))

        tk.Label(wrap, text="调整模式下：拖动移动 · 滚轮缩放 · 右键锁定",
                 bg=BG, fg=SUB, font=("Microsoft YaHei UI", 8)).pack(anchor="w", pady=(0, 14))

        extras = tk.Frame(wrap, bg=BG)
        extras.pack(fill="x", pady=(0, 12))
        for text, command in (("字幕库…", self.on_library), ("硬件与模型…", self.on_setup)):
            tk.Button(extras, text=text, command=command, bg=CARD, fg=FG,
                      activebackground="#2A2F38", activeforeground=FG, relief="flat",
                      bd=0, font=("Microsoft YaHei UI", 9), cursor="hand2").pack(
                side="left", expand=True, fill="x", ipady=7, padx=(0, 6) if text == "字幕库…" else (6, 0))

        self._built = True
        # 用调用方给的 cfg 先把控件填好，窗口第一次显示时就是真实状态
        if self._cfg:
            self._loading = True
            try:
                self._set_widgets(self._cfg)
            finally:
                self._loading = False
        self._apply_mic_state()
        self._fit_window()
        self._update_scrollbar()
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

    def _section(self, parent, text):
        """分组标题 + 一条细线，颜色沿用面板其余部分。"""
        box = tk.Frame(parent, bg=BG)
        box.pack(fill="x", pady=(8, 8))
        tk.Label(box, text=text, bg=BG, fg=SUB, anchor="w",
                 font=("Microsoft YaHei UI", 9, "bold")).pack(side="left")
        tk.Frame(box, bg=CARD, height=1).pack(side="left", fill="x", expand=True,
                                             padx=(10, 0), pady=(7, 0))

    def _row(self, parent, label):
        """标签列 + 控件行，标签宽度与上面几行一致（9 个字宽）。"""
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", pady=(0, 10))
        tk.Label(row, text=label, bg=BG, fg=FG, width=9, anchor="w",
                 font=("Microsoft YaHei UI", 9)).pack(side="left")
        return row

    def _hint(self, parent, text):
        tk.Label(parent, text=text, bg=BG, fg=SUB, anchor="e",
                 font=("Microsoft YaHei UI", 8)).pack(side="right")

    def _entry(self, parent, hint, key):
        """单行输入：回车或失焦才提交，绝不按键提交。

        tkinter 没有 placeholder，空的时候塞灰色提示字，聚焦时清掉、失焦再放回。
        """
        var = tk.StringVar(value="")
        ent = tk.Entry(parent, textvariable=var, bg=CARD, fg=FG, insertbackground=FG,
                       relief="flat", bd=0, width=12, font=("Microsoft YaHei UI", 9),
                       highlightthickness=0, disabledbackground=CARD,
                       selectbackground=ACC, selectforeground="#FFFFFF")
        ent.pack(side="left", fill="x", expand=True, ipady=3, padx=(0, 8))
        ent._ph_text = hint
        ent._ph_shown = False
        ent._key = key
        ent._last = None

        def on_out(_e=None):
            self._commit_entry(ent)
            self._ph_sync(ent)

        def on_ret(_e=None):
            self._commit_entry(ent)
            return "break"

        ent.bind("<FocusIn>", lambda _e=None: self._ph_hide(ent))
        ent.bind("<FocusOut>", on_out)
        ent.bind("<Return>", on_ret)
        ent.bind("<KP_Enter>", on_ret)
        self._ph_show(ent)
        return ent

    def _ph_show(self, ent):
        text = getattr(ent, "_ph_text", "")
        if not text or getattr(ent, "_ph_shown", False):
            return
        ent._ph_shown = True
        ent.delete(0, "end")
        ent.insert(0, text)
        ent.config(fg=SUB)

    def _ph_hide(self, ent):
        if not getattr(ent, "_ph_shown", False):
            return
        ent._ph_shown = False
        ent.delete(0, "end")
        ent.config(fg=FG)

    def _ph_sync(self, ent):
        if not getattr(ent, "_ph_shown", False) and not ent.get().strip():
            self._ph_show(ent)

    def _entry_value(self, ent):
        return "" if getattr(ent, "_ph_shown", False) else ent.get().strip()

    def _commit_entry(self, ent):
        """失焦 / 回车：文本真的变了才下发，避免每敲一个字就写配置。"""
        if not self._built or self._loading:
            return
        key = getattr(ent, "_key", "")
        if not key:
            return
        val = self._entry_value(ent)
        if val == getattr(ent, "_last", None):
            return
        ent._last = val
        self._emit(**{key: val})

    def _set_entry(self, ent, value):
        val = "" if value is None else str(value).strip()
        try:
            if ent is self.win.focus_get():
                return  # 正在编辑：让用户输入的文字赢
        except Exception:  # noqa: BLE001
            pass
        self._ph_hide(ent)
        ent.delete(0, "end")
        if val:
            ent.insert(0, val)
        else:
            self._ph_show(ent)
        ent._last = val

    # ---------- 主体滚动 ----------
    def _on_body_configure(self, _e=None):
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        except Exception:  # noqa: BLE001
            return
        self._queue_scrollbar()

    def _on_canvas_configure(self, e):
        try:
            self.canvas.itemconfigure(self._body_win, width=e.width)
        except Exception:  # noqa: BLE001
            pass
        self._queue_scrollbar()

    def _queue_scrollbar(self):
        if self._sb_pending:
            return
        self._sb_pending = True
        try:
            self.win.after_idle(self._update_scrollbar)
        except Exception:  # noqa: BLE001
            self._sb_pending = False

    def _update_scrollbar(self):
        """只有内容真的超过视口时才显示滚动条。"""
        self._sb_pending = False
        try:
            need = self.body.winfo_reqheight() > self.canvas.winfo_height() + 2
        except Exception:  # noqa: BLE001
            return
        try:
            if need and not self._sb_shown:
                self.sb.pack(side="right", fill="y")
                self._sb_shown = True
            elif not need and self._sb_shown:
                self.sb.pack_forget()
                self._sb_shown = False
        except Exception:  # noqa: BLE001
            pass

    def _on_wheel(self, e):
        try:
            first, last = self.canvas.yview()
            if first <= 0.0 and last >= 1.0:
                return
            self.canvas.yview_scroll(-1 if getattr(e, "delta", 0) > 0 else 1, "units")
        except Exception:  # noqa: BLE001
            pass

    def _fit_window(self):
        """按内容长高，最多到屏幕高度，超出的部分滚动。"""
        try:
            self.win.update_idletasks()
            content = self.body.winfo_reqheight()
            chrome = self._wrap.winfo_reqheight() - self.canvas.winfo_reqheight()
            need = chrome + content + 2 * self._pad
            sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
            h = max(700, min(need, sh - 120))
            self.win.geometry(f"{self._w}x{h}+{(sw - self._w) // 2}+{max(24, (sh - h) // 3)}")
        except Exception:  # noqa: BLE001
            pass

    # ---------- Events ----------
    def _guard(self):
        return self._loading

    def _emit(self, **patch):
        # 只有用户真的动了控件才下发：程序内部的重填（sync）也会触发控件的
        # command，这里放行一次就被当成用户选择写回配置（见 _touch）。
        if self._loading or not self._ui:
            return
        self._ui = False
        try:
            self.on_change(patch)
        except Exception:  # noqa: BLE001
            pass

    def _touch(self, _e=None):
        """绑定在控件上：真实点击/滑动时才把 _ui 置真，随后那次 _emit 才放行。"""
        if not self._loading:
            self._ui = True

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
        # 下拉框没有 checked 状态：重填时也会回调，值没变就不下发
        mode = str(self.mode_var.get())
        if mode == self._mode_sent:
            return
        self._mode_sent = mode
        self._emit(subtitle_mode=mode)

    def _on_export(self, _e=None):
        code = dict(EXPORTS).get(self.exp_var.get(), "auto")
        self._emit(export_mode=code)

    def _on_engine(self, _e=None):
        self._emit(asr_engine=dict(ENGINES).get(self.engine_var.get(), "auto"))

    def _on_device(self, _e=None):
        self._emit(device=dict(DEVICES).get(self.dev_var.get(), "auto"))

    def _on_mic_mode(self, _e=None):
        self._emit(mic_mode=dict(MICS).get(self.mic_var.get(), "off"))
        self._apply_mic_state()

    def _on_mic_gain(self, v):
        f = round(float(v), 1)
        try:
            if str(self.scale_mic.cget("state")) != "disabled":
                self.scale_mic._val_label.config(text=f"{f:.1f}×")
        except Exception:  # noqa: BLE001
            pass
        self._emit(mic_gain=f)

    def _apply_mic_state(self):
        """不录音时麦克风增益没有意义，置灰并显示「未启用」。"""
        if not self._built:
            return
        on = dict(MICS).get(self.mic_var.get(), "off") != "off"
        try:
            self.scale_mic.config(state="normal" if on else "disabled")
        except Exception:  # noqa: BLE001
            pass
        try:
            if on:
                g = float(self.scale_mic.get())
                self.scale_mic._val_label.config(text=f"{g:.1f}×")
            else:
                self.scale_mic._val_label.config(text="未启用")
        except Exception:  # noqa: BLE001
            pass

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
            if not self._fitted:
                # 隐藏状态下 winfo 量出来的尺寸偏小，第一次真正显示后再量一次
                self._fitted = True
                self.win.after(30, self._fit_window)
        except Exception:  # noqa: BLE001
            pass

    # ---------- Hotword editor ----------
    def _show_editor(self):
        """Open the hotword editor on the tk thread (that is where we already are)."""
        self._open_editor("hot")

    def _show_terms_editor(self):
        """Open the translation glossary editor on the tk thread."""
        self._open_editor("terms")

    def _open_editor(self, kind="hot"):
        if not self._built:
            return
        if self.editor is not None:
            try:
                if self._editor_kind == kind:
                    self.editor.deiconify()
                    self.editor.lift()
                    self.editor.focus_force()
                    return
            except Exception:  # noqa: BLE001
                pass
            # Only one editor is open at a time; opening the other kind replaces it.
            self._close_editor()
        try:
            self._build_editor(kind)
        except Exception as e:  # noqa: BLE001
            print(f"[panel] 打开{'术语表' if kind == 'terms' else '热词'}编辑器失败: {e}", flush=True)

    def _build_editor(self, kind="hot"):
        is_terms = kind == "terms"
        if is_terms:
            path = self.terms_path or glossary.terms_path()
            editor_title = "LANlisten 术语表"
            heading = "术语表与指定译名"
            hint = TERMS_HINT
            # HINT_HEADER lines already carry their leading "#".
            missing_body = "\n".join(glossary.HINT_HEADER) + "\n"
        else:
            path = self.hot_path or hot.hotwords_path()
            editor_title = "LANlisten 热词"
            heading = "热词与替换规则"
            hint = HOT_HINT
            missing_body = "".join(f"# {ln}\n" for ln in hot.HINT_HEADER)
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                body = f.read()
        except FileNotFoundError:
            body = missing_body
        except Exception as e:  # noqa: BLE001
            body = f"# 读取失败：{e}\n"

        ed = tk.Toplevel(self.root)
        ed.title(editor_title)
        ed.configure(bg=BG)
        ed.protocol("WM_DELETE_WINDOW", self._close_editor)
        ed.attributes("-topmost", True)
        W, H = 520, 460
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        ed.geometry(f"{W}x{H}+{(sw - W) // 2}+{max(40, (sh - H) // 3)}")

        tk.Label(ed, text=heading, bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w", padx=14, pady=(12, 2))
        tk.Label(ed, text=hint, bg=BG, fg=SUB, justify="left",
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
            if is_terms:
                entries, bad = glossary.parse_text(text)
                try:
                    glossary.write_file(entries, path)
                except Exception as e:  # noqa: BLE001
                    status.config(text=f"保存失败：{e}", fg="#FF7A7A")
                    return
                skipped = f"，忽略 {bad} 行无效写法" if bad else ""
                status.config(text=f"已保存 {len(entries)} 条术语{skipped} → {path}", fg="#5AD18A")
                # Invalidate the running translator's cache and reread the file next sentence.
                try:
                    self.on_terms()
                except Exception:  # noqa: BLE001
                    pass
                return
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
        self._editor_kind = kind
        self._editor_text = txt

    def _close_editor(self):
        try:
            if self.editor is not None:
                self.editor.destroy()
        except Exception:  # noqa: BLE001
            pass
        self.editor = None
        self._editor_kind = None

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
            self._mode_sent = m if m in ("both", "orig", "trans") else "both"
        elif "show_original" in cfg:
            self._mode_sent = "both" if cfg.get("show_original", True) else "trans"
        self.mode_var.set(self._mode_sent)
        if "export_mode" in cfg:
            code = str(cfg.get("export_mode") or "auto")
            name = {v: k for k, v in EXPORTS}.get(code, EXPORTS[0][0])
            self.exp_var.set(name)
        if "asr_engine" in cfg:
            code = str(cfg.get("asr_engine") or "auto").lower()
            self.engine_var.set({v: k for k, v in ENGINES}.get(code, ENGINES[0][0]))
        if "device" in cfg:
            code = str(cfg.get("device") or "auto").lower()
            self.dev_var.set({v: k for k, v in DEVICES}.get(code, DEVICES[0][0]))
        if "model_dir" in cfg:
            self._set_entry(self.ent_model, cfg.get("model_dir"))
        if "ollama_model" in cfg:
            self._set_entry(self.ent_ollama, cfg.get("ollama_model"))
        if "mic_mode" in cfg:
            code = str(cfg.get("mic_mode") or "off").lower()
            self.mic_var.set({v: k for k, v in MICS}.get(code, MICS[0][0]))
        if "mic_gain" in cfg:
            try:
                g = max(0.5, min(3.0, float(cfg.get("mic_gain") or 1.0)))
            except (TypeError, ValueError):
                g = 1.0
            self.scale_mic.set(g)
            self.scale_mic._val_label.config(text=f"{g:.1f}×")
        self._apply_mic_state()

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
                elif kind == "call":
                    try:
                        val()
                    except Exception as exc:  # noqa: BLE001
                        print(f"[ui] 面板操作失败: {type(exc).__name__}: {exc}", flush=True)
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
