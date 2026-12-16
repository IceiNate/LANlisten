"""Tkinter review/edit window for the local subtitle library.

The UI is intentionally independent of LANlisten's pipeline/tray.  Use it in
the thread that owns ``root``::

    def on_change():
        panel.refresh_transcripts_from_library()

    frame = SubtitleLibraryFrame(parent, library, on_change=on_change)
    frame.pack(fill="both", expand=True)
    # or: win = open_library_window(root, library, on_change=on_change)

Only local stdlib calls are made; saving marks the row as manually edited,
which protects it from late automatic translation writes.  Nothing here sends
subtitle text over the network or writes it to stdout/logs.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, simpledialog, ttk
from typing import Any, Callable

try:
    from library_export import export_session as _export_session
except ImportError:  # package-style import (e.g. modules.library_ui)
    from .library_export import export_session as _export_session


PALETTE = {
    "bg": "#15181D",
    "panel": "#1E232B",
    "editor": "#111419",
    "fg": "#E7EBF0",
    "muted": "#8F9AAA",
    "accent": "#4C9AFF",
    "select": "#264F78",
    "border": "#323A46",
    "ok": "#7ED6A5",
    "warn": "#F2C66D",
}


def _clock(ms: Any) -> str:
    total = max(0, int(ms or 0))
    minutes, rem = divmod(total, 60_000)
    hours, minutes = divmod(minutes, 60)
    seconds, millis = divmod(rem, 1000)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}.{millis:03d}"
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"


def _short_date(value: Any) -> str:
    text = str(value or "").replace("T", " ")
    return text[:16]


def _flatten(text: Any, width: int = 100) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= width else value[: width - 1] + "…"


class SubtitleLibraryFrame(tk.Frame):
    """Reusable dark review/search/edit frame.

    Parameters
    ----------
    master:
        Parent Tk widget, in the caller's Tk thread.
    library:
        A :class:`subtitle_library.SubtitleLibrary` (already open).
    on_change:
        Optional zero-argument callback, invoked after a successful local edit
        or speaker rename so the main panel/tray can refresh.
    poll_ms:
        Optional periodic refresh of the session list (for new recordings).
        ``0`` disables polling; call :meth:`refresh` when convenient.
    """

    def __init__(
        self,
        master: tk.Misc,
        library: Any,
        *,
        on_change: Callable[[], Any] | None = None,
        poll_ms: int = 1200,
        confirm_changes: Callable[[str], str] | None = None,
        confirm_delete: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        super().__init__(master, bg=PALETTE["bg"])
        self.library = library
        self.on_change = on_change
        # Injectable, synchronous confirmation hooks (no modal dialog in tests):
        # confirm_changes(context) -> "save" | "discard" | "cancel"
        # confirm_delete(session_info) -> True (delete) | False (cancel)
        self.confirm_changes = confirm_changes
        self.confirm_delete = confirm_delete
        self._poll_ms = max(0, int(poll_ms or 0))
        self._poll_id: str | None = None
        self._shortcut_ids: list[tuple[str, str]] = []
        self._destroyed = False
        self._sessions: dict[int, dict[str, Any]] = {}
        self._rows: list[dict[str, Any]] = []
        self._current_session_id: int | None = None
        self._current_segment_id: int | None = None
        self._context: dict[str, Any] = {"current": None, "before": [], "after": []}
        self._global_results = False
        self._baseline: dict[str, str] | None = None
        self._dirty = False
        self._updating_dirty = False
        self._last_query = ""
        self._last_scoped = False
        self.status_var = tk.StringVar(value="选择场次查看字幕，或搜索任意原文/译文片段")
        self.search_var = tk.StringVar()
        self.scope_current_var = tk.BooleanVar(value=False)
        self.speaker_var = tk.StringVar()
        self._build_ui()
        self._speaker_trace = self.speaker_var.trace_add("write", self._on_speaker_changed)
        self.refresh_sessions()
        self._schedule_poll()

    # ------------------------------------------------------------------ UI build
    def _button(self, parent: tk.Misc, text: str, command: Callable[[], Any]) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=PALETTE["panel"],
            fg=PALETTE["fg"],
            activebackground=PALETTE["select"],
            activeforeground=PALETTE["fg"],
            disabledforeground=PALETTE["muted"],
            relief="flat",
            bd=0,
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            cursor="hand2",
            font=self.font_ui,
        )

    def _label(self, parent: tk.Misc, text: str, *, muted: bool = False, **kw: Any) -> tk.Label:
        return tk.Label(
            parent,
            text=text,
            bg=kw.pop("bg", PALETTE["bg"]),
            fg=kw.pop("fg", PALETTE["muted"] if muted else PALETTE["fg"]),
            font=kw.pop("font", self.font_ui),
            anchor=kw.pop("anchor", "w"),
            **kw,
        )

    def _text(self, parent: tk.Misc, *, height: int = 2, readonly: bool = False) -> tk.Text:
        widget = tk.Text(
            parent,
            height=height,
            wrap="word",
            bg=PALETTE["editor"],
            fg=PALETTE["fg"],
            insertbackground=PALETTE["fg"],
            selectbackground=PALETTE["select"],
            selectforeground=PALETTE["fg"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            highlightcolor=PALETTE["accent"],
            padx=8,
            pady=5,
            font=self.font_text,
            undo=not readonly,
            state="disabled" if readonly else "normal",
        )
        return widget

    def _build_ui(self) -> None:
        families = set(tkfont.families(self))
        family = "Microsoft YaHei UI" if "Microsoft YaHei UI" in families else "TkDefaultFont"
        self.font_ui = tkfont.Font(self, family=family, size=10)
        self.font_text = tkfont.Font(self, family=family, size=11)
        self.font_bold = tkfont.Font(self, family=family, size=11, weight="bold")
        self.font_title = tkfont.Font(self, family=family, size=15, weight="bold")

        style = ttk.Style(self)
        style.configure(
            "Library.Treeview",
            background=PALETTE["editor"],
            fieldbackground=PALETTE["editor"],
            foreground=PALETTE["fg"],
            bordercolor=PALETTE["border"],
            rowheight=max(28, self.font_ui.metrics("linespace") + 12),
            font=self.font_ui,
        )
        style.map(
            "Library.Treeview",
            background=[("selected", PALETTE["select"])],
            foreground=[("selected", PALETTE["fg"])],
        )
        style.configure(
            "Library.Treeview.Heading",
            background=PALETTE["panel"],
            foreground=PALETTE["muted"],
            relief="flat",
            font=self.font_ui,
        )
        style.map("Library.Treeview.Heading", background=[("active", PALETTE["border"])])
        style.configure(
            "Library.TCheckbutton",
            background=PALETTE["bg"],
            foreground=PALETTE["fg"],
            font=self.font_ui,
        )
        style.map(
            "Library.TCheckbutton",
            background=[("active", PALETTE["bg"])],
            foreground=[("active", PALETTE["fg"])],
        )

        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # Header + search.
        top = tk.Frame(self, bg=PALETTE["bg"])
        top.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))
        top.grid_columnconfigure(1, weight=1)
        self._label(top, "字幕库", font=self.font_title).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        self.search_entry = tk.Entry(
            top,
            textvariable=self.search_var,
            bg=PALETTE["editor"],
            fg=PALETTE["fg"],
            insertbackground=PALETTE["fg"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            highlightcolor=PALETTE["accent"],
            font=self.font_text,
        )
        self.search_entry.grid(row=1, column=0, sticky="ew", ipadx=8, ipady=6, padx=(0, 6))
        self.search_entry.bind("<Return>", lambda _e: self.perform_search())
        self.search_entry.bind("<Escape>", lambda _e: self._clear_search())
        self.search_button = self._button(top, "搜索", self.perform_search)
        self.search_button.grid(row=1, column=1, sticky="w", padx=3)
        self.clear_button = self._button(top, "清除", self._clear_search)
        self.clear_button.grid(row=1, column=2, sticky="w", padx=(3, 8))
        self.scope_check = ttk.Checkbutton(
            top,
            text="仅当前场次",
            variable=self.scope_current_var,
            style="Library.TCheckbutton",
            command=self.perform_search,
        )
        self.scope_check.grid(row=1, column=3, sticky="w", padx=(0, 8))
        self.export_button = self._button(top, "导出…", self._ask_export)
        self.export_button.grid(row=1, column=4, sticky="e", padx=3)
        self.refresh_button = self._button(top, "刷新", self.refresh)
        self.refresh_button.grid(row=1, column=5, sticky="e", padx=(3, 0))

        self.status_label = self._label(self, "", muted=True)
        self.status_label.configure(textvariable=self.status_var)
        self.status_label.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 6))

        # Main area: session list on left, result table + editor on right.
        paned = tk.PanedWindow(
            self,
            orient="horizontal",
            bg=PALETTE["border"],
            sashwidth=3,
            bd=0,
            relief="flat",
        )
        paned.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 12))

        left = tk.Frame(paned, bg=PALETTE["bg"])
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)
        self._label(left, "场次 / Sessions", muted=True).grid(row=0, column=0, sticky="w", padx=4, pady=(4, 4))
        self.session_tree = ttk.Treeview(
            left, show="tree", selectmode="browse", style="Library.Treeview", height=20
        )
        self.session_tree.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.session_tree.bind("<<TreeviewSelect>>", self._on_session_select)
        session_actions = tk.Frame(left, bg=PALETTE["bg"])
        session_actions.grid(row=2, column=0, sticky="ew", padx=(0, 6), pady=(6, 4))
        self.open_session_button = self._button(session_actions, "打开场次", self.open_current_session)
        self.open_session_button.pack(side="left", padx=(0, 3))
        self.delete_session_button = self._button(session_actions, "删除场次…", self._ask_delete_session)
        self.delete_session_button.pack(side="left")
        paned.add(left, minsize=170, width=220)

        right = tk.PanedWindow(
            paned,
            orient="vertical",
            bg=PALETTE["border"],
            sashwidth=3,
            bd=0,
            relief="flat",
        )
        paned.add(right, minsize=420)

        results = tk.Frame(right, bg=PALETTE["bg"])
        results.grid_rowconfigure(1, weight=1)
        results.grid_columnconfigure(0, weight=1)
        self.result_caption = self._label(results, "字幕片段", muted=True)
        self.result_caption.grid(row=0, column=0, sticky="w", padx=8, pady=(4, 4))
        columns = ("time", "session", "speaker", "original", "translation")
        self.result_tree = ttk.Treeview(
            results, columns=columns, show="headings", selectmode="browse",
            style="Library.Treeview", height=12,
        )
        headings = {
            "time": ("时间", 88, "w"),
            "session": ("场次", 108, "w"),
            "speaker": ("说话人", 92, "w"),
            "original": ("原文", 260, "w"),
            "translation": ("译文", 260, "w"),
        }
        for name, (title, width, anchor) in headings.items():
            self.result_tree.heading(name, text=title, anchor=anchor)
            self.result_tree.column(name, width=width, minwidth=50, anchor=anchor, stretch=name in ("original", "translation"))
        self.result_tree.grid(row=1, column=0, sticky="nsew", padx=(6, 0))
        self.result_tree.bind("<<TreeviewSelect>>", self._on_result_select)
        self.result_tree.bind("<Double-1>", self._on_result_double_click)
        scrollbar = ttk.Scrollbar(results, orient="vertical", command=self.result_tree.yview)
        self.result_tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=1, column=1, sticky="ns")
        right.add(results, minsize=180, height=310)

        detail = tk.Frame(right, bg=PALETTE["bg"])
        detail.grid_columnconfigure(0, weight=1)
        detail.grid_columnconfigure(1, weight=1)
        self._label(detail, "原文 Original", muted=True).grid(row=0, column=0, columnspan=2, sticky="w", padx=8, pady=(8, 2))
        self.original_text = self._text(detail, height=2)
        self.original_text.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8)
        self._label(detail, "译文 1 Translation", muted=True).grid(row=2, column=0, sticky="w", padx=8, pady=(7, 2))
        self._label(detail, "译文 2 Translation 2（可选）", muted=True).grid(row=2, column=1, sticky="w", padx=(4, 8), pady=(7, 2))
        self.translation_text = self._text(detail, height=2)
        self.translation_text.grid(row=3, column=0, sticky="ew", padx=8)
        self.translation2_text = self._text(detail, height=2)
        self.translation2_text.grid(row=3, column=1, sticky="ew", padx=(4, 8))
        for widget in (self.original_text, self.translation_text, self.translation2_text):
            widget.bind("<<Modified>>", self._on_editor_modified, add="+")

        controls = tk.Frame(detail, bg=PALETTE["bg"])
        controls.grid(row=4, column=0, columnspan=2, sticky="ew", padx=8, pady=(7, 4))
        controls.grid_columnconfigure(4, weight=1)
        self._label(controls, "说话人", muted=True).grid(row=0, column=0, padx=(0, 5))
        self.speaker_entry = tk.Entry(
            controls, textvariable=self.speaker_var,
            bg=PALETTE["editor"], fg=PALETTE["fg"], insertbackground=PALETTE["fg"],
            relief="flat", highlightthickness=1, highlightbackground=PALETTE["border"],
            highlightcolor=PALETTE["accent"], font=self.font_ui, width=16,
        )
        self.speaker_entry.grid(row=0, column=1, ipady=4, padx=(0, 8))
        self.save_button = self._button(controls, "保存修改  Ctrl+S", self.save_current)
        self.save_button.grid(row=0, column=2, padx=3)
        self.rename_button = self._button(controls, "重命名说话人…", self._ask_rename_speaker)
        self.rename_button.grid(row=0, column=3, padx=3)
        self.position_label = self._label(controls, "", muted=True)
        self.position_label.grid(row=0, column=4, sticky="e", padx=(6, 8))
        self.prev_button = self._button(controls, "上一条", lambda: self.step_segment(-1))
        self.prev_button.grid(row=0, column=5, padx=3)
        self.next_button = self._button(controls, "下一条", lambda: self.step_segment(1))
        self.next_button.grid(row=0, column=6, padx=(3, 0))

        self._label(detail, "上下文 Context", muted=True).grid(row=5, column=0, columnspan=2, sticky="w", padx=8, pady=(5, 2))
        self.context_text = self._text(detail, height=4, readonly=True)
        self.context_text.grid(row=6, column=0, columnspan=2, sticky="nsew", padx=8, pady=(0, 8))
        detail.grid_rowconfigure(6, weight=1)
        right.add(detail, minsize=250)
        self.paned = paned
        self.detail = detail

        top_level = self.winfo_toplevel()
        self._shortcut_ids = [
            ("<Control-f>", top_level.bind("<Control-f>", self._shortcut_search, add="+")),
            ("<Control-s>", top_level.bind("<Control-s>", self._shortcut_save, add="+")),
        ]
        self._set_editor_enabled(False)

    # ----------------------------------------------------------------- lifecycle
    def _schedule_poll(self) -> None:
        if self._poll_ms and not self._destroyed:
            self._poll_id = self.after(self._poll_ms, self._poll)

    def _poll(self) -> None:
        self._poll_id = None
        if self._destroyed or not self.winfo_exists():
            return
        try:
            self.refresh_sessions()
        except Exception as exc:  # DB temporarily closed during shutdown
            self.set_status(f"刷新场次失败：{exc}", warn=True)
        self._schedule_poll()

    def destroy(self) -> None:
        self._destroyed = True
        if self._poll_id:
            try:
                self.after_cancel(self._poll_id)
            except tk.TclError:
                pass
            self._poll_id = None
        try:
            top = self.winfo_toplevel()
            # Remove only this frame's bindings, not the host app's shortcuts.
            for sequence, funcid in self._shortcut_ids:
                if funcid:
                    top.unbind(sequence, funcid)
            self._shortcut_ids = []
        except tk.TclError:
            pass
        super().destroy()

    def _shortcut_search(self, _event: Any = None) -> str:
        self.search_entry.focus_set()
        self.search_entry.selection_range(0, "end")
        return "break"

    def _shortcut_save(self, _event: Any = None) -> str:
        self.save_current()
        return "break"

    # ------------------------------------------------------------ unsaved edits
    # Only these four widget-backed fields are ever submitted by the editor.
    _EDITABLE_FIELDS = ("source", "translation", "translation_2", "speaker_label")

    @staticmethod
    def _normalize_edit(value: Any) -> str:
        text = "" if value is None else str(value)
        return text.replace("\r\n", "\n").replace("\r", "\n").strip()

    def _editor_snapshot(self) -> dict[str, str]:
        """Return the editor's current values, normalized like the backend."""
        if self._destroyed:
            return {name: "" for name in self._EDITABLE_FIELDS}
        return {
            "source": self._normalize_edit(self.original_text.get("1.0", "end-1c")),
            "translation": self._normalize_edit(self.translation_text.get("1.0", "end-1c")),
            "translation_2": self._normalize_edit(self.translation2_text.get("1.0", "end-1c")),
            "speaker_label": self._normalize_edit(self.speaker_var.get()),
        }

    def _reset_modified_flags(self) -> None:
        for widget in (self.original_text, self.translation_text, self.translation2_text):
            try:
                widget.edit_reset()
                widget.edit_modified(False)
            except tk.TclError:
                pass

    def _on_editor_modified(self, event: Any = None) -> None:
        widget = getattr(event, "widget", None)
        if widget is not None:
            try:
                if widget.edit_modified():
                    widget.edit_modified(False)
            except tk.TclError:
                return
        self._update_dirty_state()

    def _on_speaker_changed(self, *_args: Any) -> None:
        self._update_dirty_state()

    def _update_dirty_state(self) -> bool:
        if self._destroyed or self._updating_dirty:
            return self._dirty
        self._updating_dirty = True
        try:
            dirty = self._compute_dirty()
            self._dirty = dirty
            try:
                self.save_button.configure(text="保存修改 *  Ctrl+S" if dirty else "保存修改  Ctrl+S")
            except tk.TclError:
                pass
            return dirty
        finally:
            self._updating_dirty = False

    def _compute_dirty(self) -> bool:
        if self._current_segment_id is None or self._baseline is None:
            return False
        return self._editor_snapshot() != self._baseline

    def has_unsaved_changes(self) -> bool:
        """True when an editor widget differs from the last loaded/saved snapshot."""
        return self._update_dirty_state()

    def is_dirty(self) -> bool:
        """Alias for :meth:`has_unsaved_changes` (consulted before navigation)."""
        return self.has_unsaved_changes()

    def _discard_changes(self) -> bool:
        if self._baseline is None or self._current_segment_id is None:
            return False
        self._updating_dirty = True
        try:
            self._replace_text(self.original_text, self._baseline["source"])
            self._replace_text(self.translation_text, self._baseline["translation"])
            self._replace_text(self.translation2_text, self._baseline["translation_2"])
            self.speaker_var.set(self._baseline["speaker_label"])
            self._reset_modified_flags()
            self._dirty = False
        finally:
            self._updating_dirty = False
        self._update_dirty_state()
        return True

    def discard_changes(self) -> bool:
        """Restore the editor to its last loaded/saved values without writing."""
        return self._discard_changes()

    def _default_confirm_changes(self, context: str) -> str:
        answer = messagebox.askyesnocancel(
            "未保存的修改",
            f"{context}\n\n当前字幕有未保存的修改。\n\n"
            "是：保存修改并继续\n否：放弃修改并继续\n取消：留下继续编辑",
            parent=self.winfo_toplevel(),
        )
        if answer is True:
            return "save"
        if answer is False:
            return "discard"
        return "cancel"

    def _confirm_pending(self, context: str) -> bool:
        """Resolve unsaved edits before a destructive UI transition.

        Returns True to proceed (clean, saved successfully, or discarded) and
        False to abort the transition without changing the database.
        """
        if not self.has_unsaved_changes():
            return True
        callback = self.confirm_changes
        try:
            answer = callback(context) if callback is not None else self._default_confirm_changes(context)
        except Exception as exc:
            self.set_status(f"无法确认未保存的修改，操作已取消：{exc}", warn=True)
            return False
        decision = str(answer or "cancel").strip().lower()
        if decision == "save":
            if not self.save_current():
                return False
            return not self.has_unsaved_changes()
        if decision == "discard":
            self._discard_changes()
            self.set_status("已放弃未保存的修改")
            return True
        self.set_status("已取消，未保存的修改仍在编辑器中", warn=True)
        return False

    def confirm_close(self) -> bool:
        """Resolve pending edits when the host/window asks to close."""
        return self._confirm_pending("关闭字幕库")

    # -------------------------------------------------------------- public refresh
    def _refresh_now(self) -> None:
        """Refresh without asking again (used after edits were already resolved)."""
        self.refresh_sessions()
        self._execute_search(preserve_segment=self._current_segment_id)

    def refresh(self) -> bool:
        """Refresh sessions from storage, protecting an unsaved editor buffer."""
        if not self._confirm_pending("刷新字幕库"):
            return False
        self._refresh_now()
        return True

    def refresh_sessions(self, *, preserve: bool = True) -> None:
        sessions = self.library.list_sessions()
        self._sessions = {int(item["id"]): item for item in sessions}
        selected = self._current_session_id
        tree = self.session_tree
        existing = set(tree.get_children())
        wanted = {str(int(item["id"])) for item in sessions}
        for stale in existing - wanted:
            tree.delete(stale)
        for index, item in enumerate(sessions):
            sid = int(item["id"])
            iid = str(sid)
            count = int(item.get("segment_count") or 0)
            title = _flatten(item.get("title") or item.get("path") or "未命名", 24)
            label = f"{title}  ·  {count}"
            if iid in existing:
                tree.item(iid, text=label, values=())
            else:
                tree.insert("", index, iid=iid, text=label)
        if selected in self._sessions:
            if tree.selection() != (str(selected),):
                tree.selection_set(str(selected))
                tree.see(str(selected))
        elif not preserve or self._current_session_id is None:
            if sessions and self._current_session_id is None:
                first = str(int(sessions[0]["id"]))
                tree.selection_set(first)
                self._current_session_id = int(first)
            elif not sessions:
                self._current_session_id = None
                self._clear_results()

    def _display_title(self, session_id: int, width: int = 22) -> str:
        info = self._sessions.get(int(session_id), {})
        title = str(info.get("title") or Path(str(info.get("path") or "")).name or f"#{session_id}")
        return _flatten(title, width)

    # --------------------------------------------------------------- session/search
    def _restore_session_selection(self) -> None:
        current = self._current_session_id
        iid = str(current) if current is not None else ""
        tree = self.session_tree
        if iid and iid in tree.get_children():
            if tree.selection() != (iid,):
                tree.selection_set(iid)
                tree.see(iid)

    def _on_session_select(self, _event: Any = None) -> None:
        selection = self.session_tree.selection()
        if not selection:
            return
        session_id = int(selection[0])
        # Programmatic restore of the same selection must not discard search
        # results or an unsaved editor buffer.
        if session_id == self._current_session_id and self._rows:
            return
        if session_id != self._current_session_id:
            title = self._display_title(session_id, 40)
            if not self._confirm_pending(f"切换到场次“{title}”"):
                self._restore_session_selection()
                return
        self._open_session(session_id)

    def _open_session(self, session_id: int) -> bool:
        """Show one session's full chronological transcript (no search filter)."""
        try:
            if session_id not in self._sessions:
                self.refresh_sessions()
            if session_id not in self._sessions:
                self.set_status("该场次已不存在", warn=True)
                return False
            rows = self.library.list_segments(session_id)
        except Exception as exc:
            self.set_status(f"读取场次失败：{exc}", warn=True)
            return False
        self._current_session_id = int(session_id)
        self._current_segment_id = None
        self._baseline = None
        self._dirty = False
        self._global_results = False
        self.search_var.set("")
        self.scope_current_var.set(False)
        self._last_query = ""
        self._last_scoped = False
        self._restore_session_selection()
        self._show_rows(rows, global_results=False, preserve_segment=None)
        self.set_status(f"场次：{self._display_title(session_id, 60)}")
        return True

    def open_session(self, session_id: int | None = None) -> bool:
        """Open a session (default: the hit/detail's session) after dirty guard."""
        target = self._current_session_id if session_id is None else int(session_id)
        if target is None:
            self.set_status("没有可打开的场次", warn=True)
            return False
        if not self._confirm_pending("打开场次" if session_id is not None else "打开字幕所属场次"):
            return False
        return self._open_session(target)

    def open_current_session(self) -> bool:
        return self.open_session()

    def _clear_search(self) -> None:
        self.search_var.set("")
        self.scope_current_var.set(False)
        if self.perform_search():
            self.search_entry.focus_set()

    def perform_search(self, preserve_segment: int | None = None) -> bool:
        """Search all/session; ask first if the editor has unsaved changes."""
        if not self._confirm_pending("搜索字幕"):
            self.search_var.set(self._last_query)
            self.scope_current_var.set(self._last_scoped)
            return False
        self._execute_search(preserve_segment)
        return True

    def _execute_search(self, preserve_segment: int | None = None) -> None:
        """Run the current query without prompting (internal/trusted callers)."""
        query = self.search_var.get().strip()
        if not query:
            if self._current_session_id is not None:
                rows = self.library.list_segments(self._current_session_id)
            else:
                rows = []
            self._global_results = False
            self._last_query = ""
            self._last_scoped = False
            self._show_rows(rows, global_results=False, preserve_segment=preserve_segment)
            if self._current_session_id is not None:
                self.set_status(f"场次：{self._display_title(self._current_session_id, 60)}")
            else:
                self.set_status("字幕库还是空的；完成一次转写后会显示在这里")
            return
        scoped = bool(self.scope_current_var.get())
        session_id = self._current_session_id if scoped else None
        if scoped and session_id is None:
            self._last_query = query
            self._last_scoped = scoped
            self.set_status("没有可搜索的当前场次", warn=True)
            self._show_rows([], global_results=False)
            return
        rows = self.library.search(query, session_id=session_id, limit=300)
        self._global_results = not scoped
        self._last_query = query
        self._last_scoped = scoped
        self._show_rows(rows, global_results=not scoped, preserve_segment=preserve_segment)
        where = "当前场次" if scoped else "全部场次"
        self.set_status(f"在{where}中找到 {len(rows)} 条匹配")

    def _clear_results(self) -> None:
        for iid in self.result_tree.get_children():
            self.result_tree.delete(iid)
        self._rows = []
        self._current_segment_id = None
        self._baseline = None
        self._context = {"current": None, "before": [], "after": []}
        self._set_editor_enabled(False)
        self._render_context()
        self.result_caption.configure(text="字幕片段")
        self.position_label.configure(text="")
        self.prev_button.configure(state="disabled")
        self.next_button.configure(state="disabled")
        self._update_dirty_state()

    def _show_rows(
        self,
        rows: list[dict[str, Any]],
        *,
        global_results: bool = False,
        preserve_segment: int | None = None,
    ) -> None:
        wanted = preserve_segment if preserve_segment is not None else self._current_segment_id
        self._rows = list(rows)
        tree = self.result_tree
        tree.delete(*tree.get_children())
        found: str | None = None
        for row in self._rows:
            sid = int(row["id"])
            session_name = self._display_title(int(row["session_id"]), 16) if global_results else ""
            speaker = str(row.get("speaker_label") or row.get("speaker_id") or "")
            translation = str(row.get("translation") or row.get("translation_2") or "")
            iid = str(sid)
            tree.insert(
                "", "end", iid=iid,
                values=(_clock(row.get("start_ms")), session_name, speaker,
                        _flatten(row.get("source"), 80), _flatten(translation, 80)),
            )
            if wanted is not None and sid == int(wanted):
                found = iid
        count = len(self._rows)
        self.result_caption.configure(text=f"{'搜索结果' if global_results else '字幕片段'} · {count} 条")
        if found is not None:
            tree.selection_set(found)
            tree.focus(found)
            tree.see(found)
            self._load_detail(int(found))
        elif self._rows:
            # A fresh result set selects its best hit so prev/next and the
            # editor work immediately.  After a save rerank the old hit can be
            # gone, in which case this is the first-ranked remaining result.
            first = str(int(self._rows[0]["id"]))
            tree.selection_set(first)
            tree.focus(first)
            tree.see(first)
            self._load_detail(int(self._rows[0]["id"]))
        else:
            # Zero matches (or an empty session) must never leave the previous
            # result editable: old text could be mistaken for a search hit and
            # saved into the wrong transcript.
            self._current_segment_id = None
            self._baseline = None
            self._context = {"current": None, "before": [], "after": []}
            self._set_editor_enabled(False)
            self._render_context()
            self._update_position()
            self._update_dirty_state()

    # ---------------------------------------------------------------- detail/editor
    def _on_result_select(self, _event: Any = None) -> None:
        selection = self.result_tree.selection()
        if not selection:
            return
        self.select_segment(int(selection[0]))

    def _on_result_double_click(self, _event: Any = None) -> None:
        self.original_text.focus_set()
        return "break"

    @staticmethod
    def _replace_text(widget: tk.Text, value: str) -> None:
        was_disabled = str(widget.cget("state")) == "disabled"
        if was_disabled:
            widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value or "")
        if was_disabled:
            widget.configure(state="disabled")

    def _set_editor_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for widget in (self.original_text, self.translation_text, self.translation2_text):
            widget.configure(state=state)
        self.speaker_entry.configure(state=state)
        for button in (self.save_button, self.rename_button):
            button.configure(state=state)
        if not enabled:
            self._replace_text(self.original_text, "")
            self._replace_text(self.translation_text, "")
            self._replace_text(self.translation2_text, "")
            self.speaker_var.set("")
            self._reset_modified_flags()

    def _load_detail(self, segment_id: int) -> None:
        """Load one fresh row and remember exactly what the widgets show.

        The baseline is not a cache of the row for saving: ``save_current``
        submits only fields differing from it, so later automatic changes to
        other fields are never written back from this UI snapshot.
        """
        self._updating_dirty = True
        try:
            try:
                segment = self.library.get_segment(int(segment_id))
            except Exception as exc:
                segment = None
                self.set_status(f"读取字幕失败：{exc}", warn=True)
            if segment is None:
                self._current_segment_id = None
                self._baseline = None
                self._dirty = False
                self._context = {"current": None, "before": [], "after": []}
                self._set_editor_enabled(False)
                self._render_context()
                self._update_position()
                return
            self._current_segment_id = int(segment_id)
            # A hit can belong to a different session than the one previously
            # selected in the sidebar.  Keep the two in lockstep so opening
            # the session and exporting both target the row just inspected.
            detail_session = int(segment.get("session_id") or self._current_session_id or 0)
            if detail_session:
                self._current_session_id = detail_session
                self._restore_session_selection()
            self._set_editor_enabled(True)
            self._replace_text(self.original_text, str(segment.get("source") or ""))
            self._replace_text(self.translation_text, str(segment.get("translation") or ""))
            self._replace_text(self.translation2_text, str(segment.get("translation_2") or ""))
            self.speaker_var.set(str(segment.get("speaker_label") or segment.get("speaker_id") or ""))
            self._reset_modified_flags()
            try:
                self._context = self.library.segment_context(int(segment_id), before=2, after=2)
            except Exception as exc:
                self._context = {"current": None, "before": [], "after": []}
                self.set_status(f"读取上下文失败：{exc}", warn=True)
            self._render_context()
            self._update_position()
            self._baseline = self._editor_snapshot()
            self._dirty = False
        finally:
            self._updating_dirty = False
            self._update_dirty_state()

    def _update_position(self) -> None:
        ids = [int(row["id"]) for row in self._rows]
        if self._current_segment_id is not None and self._current_segment_id in ids:
            index = ids.index(self._current_segment_id)
            self.position_label.configure(text=f"{index + 1} / {len(ids)}")
        else:
            self.position_label.configure(text="")
        self.prev_button.configure(state="normal" if int(self._current_segment_id or 0) in ids and ids.index(self._current_segment_id) > 0 else "disabled")
        self.next_button.configure(state="normal" if int(self._current_segment_id or 0) in ids and ids.index(self._current_segment_id) + 1 < len(ids) else "disabled")

    def _render_context(self) -> None:
        context = self._context or {}
        blocks: list[str] = []
        for segment in list(context.get("before") or []):
            blocks.append(self._context_line(segment))
        if context.get("current") is not None:
            blocks.append("▶ " + self._context_line(context["current"]))
        for segment in list(context.get("after") or []):
            blocks.append(self._context_line(segment))
        if not blocks:
            blocks = ["选择一条字幕查看前后文。"]
        self._replace_text(self.context_text, "\n".join(blocks))
        self.context_text.tag_configure("dim", foreground=PALETTE["muted"])
        self.context_text.tag_add("dim", "1.0", "end")
        current_line = len(context.get("before") or []) + 1
        if context.get("current") is not None:
            self.context_text.tag_add("current", f"{current_line}.0", f"{current_line}.end")
            self.context_text.tag_configure("current", foreground=PALETTE["fg"], background=PALETTE["panel"])

    @staticmethod
    def _context_line(segment: dict[str, Any]) -> str:
        speaker = str(segment.get("speaker_label") or segment.get("speaker_id") or "")
        source = _flatten(segment.get("source"), 150)
        translation = _flatten(segment.get("translation"), 150)
        prefix = f"[{_clock(segment.get('start_ms'))}]"
        if speaker:
            prefix += f" {speaker}:"
        line = f"{prefix} {source}"
        if translation and translation != source:
            line += f"  → {translation}"
        return line

    def step_segment(self, delta: int) -> bool:
        """Move the result selection without saving an unsaved editor buffer."""
        ids = [int(row["id"]) for row in self._rows]
        if not ids:
            return False
        if self._current_segment_id not in ids:
            index = 0 if delta >= 0 else len(ids) - 1
        else:
            index = ids.index(self._current_segment_id) + int(delta)
        index = max(0, min(len(ids) - 1, index))
        target = ids[index]
        if target == self._current_segment_id:
            return True
        return self.select_segment(target)

    def _restore_result_selection(self) -> None:
        current = self._current_segment_id
        iid = str(current) if current is not None else ""
        if iid and iid in self.result_tree.get_children():
            if self.result_tree.selection() != (iid,):
                self.result_tree.selection_set(iid)
            self.result_tree.focus(iid)

    def select_segment(self, segment_id: int) -> bool:
        iid = str(int(segment_id))
        if iid not in self.result_tree.get_children():
            return False
        if self._current_segment_id is not None and int(segment_id) == self._current_segment_id:
            return True
        # A Treeview click changes its selection before <<TreeviewSelect>> is
        # delivered.  Ask first; on cancel put the highlight back on the row
        # whose text is still in the editor.
        if not self._confirm_pending("切换到另一条字幕"):
            self._restore_result_selection()
            return False
        if iid not in self.result_tree.get_children():
            return False
        self.result_tree.selection_set(iid)
        self.result_tree.focus(iid)
        self.result_tree.see(iid)
        self._load_detail(int(segment_id))
        return True

    # ---------------------------------------------------------------- mutations
    def _notify_change(self) -> None:
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception as exc:
                self.set_status(f"字幕库已更新，但界面回调失败：{exc}", warn=True)

    def set_status(self, message: str, *, warn: bool = False) -> None:
        self.status_var.set(message)
        self.status_label.configure(fg=PALETTE["warn"] if warn else PALETTE["muted"])

    def save_current(self) -> bool:
        """Write only fields the user changed, then reload fresh database state.

        Automatic translation may update untouched fields after this editor
        loaded its snapshot.  Sending those unchanged fields back would roll
        them back; the patch therefore contains only actual editor deltas.
        """
        if self._current_segment_id is None or self._baseline is None:
            return False
        segment_id = self._current_segment_id
        current = self._editor_snapshot()
        changes = {
            name: current[name]
            for name in self._EDITABLE_FIELDS
            if current[name] != self._baseline.get(name, "")
        }
        if not changes:
            self._update_dirty_state()
            self.set_status("没有待保存的修改")
            return True
        try:
            updated = self.library.update_segment(segment_id, edited=True, **changes)
        except Exception as exc:
            self.set_status(f"保存失败：{exc}", warn=True)
            return False
        if not updated:
            self.set_status("保存失败：该字幕已不在库中", warn=True)
            return False
        try:
            fresh = self.library.get_segment(segment_id)
        except Exception as exc:
            fresh = None
            self.set_status(f"已保存，但读取最新字幕失败：{exc}", warn=True)
        if fresh is None:
            self.set_status("字幕已保存，但该条已不在库中；正在刷新", warn=True)
        else:
            self._update_result_row(segment_id, fresh)
        self.set_status("已保存修改 · 标记为人工编辑，迟到的自动译文不会覆盖")
        try:
            # Re-run the active query without another prompt.  If the edited
            # hit no longer matches, _show_rows chooses another fresh hit or
            # clears the editor completely when there are zero matches.
            self._execute_search(preserve_segment=segment_id)
        except Exception as exc:
            # The write already succeeded; reload this row so the buffer is
            # rebased on fresh data even if the list query failed.
            try:
                self._load_detail(segment_id)
            except Exception:
                pass
            self.set_status(f"已保存修改，但刷新列表失败：{exc}", warn=True)
        # _show_rows reloads detail, context, and edited fields.
        self._notify_change()
        return True

    def _update_result_row(self, segment_id: int, fresh: dict[str, Any]) -> None:
        iid = str(int(segment_id))
        if iid not in self.result_tree.get_children():
            return
        session_name = (
            self._display_title(int(fresh.get("session_id") or self._current_session_id or 0), 16)
            if self._global_results else ""
        )
        self.result_tree.item(iid, values=(
            _clock(fresh.get("start_ms")), session_name,
            str(fresh.get("speaker_label") or fresh.get("speaker_id") or ""),
            _flatten(fresh.get("source"), 80),
            _flatten(fresh.get("translation") or fresh.get("translation_2"), 80),
        ))

    def rename_current_speaker(self, new_label: str, *, whole_library: bool = False) -> int:
        """Rename the current speaker in this session (or all sessions)."""
        if self._current_segment_id is None:
            return 0
        segment = self.library.get_segment(self._current_segment_id)
        if segment is None:
            return 0
        old = str(segment.get("speaker_label") or "").strip()
        if not old:
            self.set_status("当前字幕没有说话人标签可重命名", warn=True)
            return 0
        try:
            changed = self.library.rename_speaker(
                old, new_label, None if whole_library else int(segment["session_id"])
            )
        except Exception as exc:
            self.set_status(f"重命名失败：{exc}", warn=True)
            return 0
        if changed:
            self.set_status(f"已将“{old}”重命名为“{str(new_label).strip()}” · {changed} 条")
            self.refresh()
            self._notify_change()
        else:
            self.set_status("说话人标签没有变化")
        return int(changed)

    def _ask_rename_speaker(self) -> None:
        if self._current_segment_id is None:
            return
        current = self.speaker_entry.get().strip()
        if not current:
            self.set_status("当前字幕没有说话人标签可重命名", warn=True)
            return
        answer = simpledialog.askstring("重命名说话人", f"把“{current}”重命名为：", parent=self.winfo_toplevel(), initialvalue=current)
        if answer is None or not answer.strip() or answer.strip() == current:
            return
        whole = messagebox.askyesno("重命名范围", "同时重命名所有场次中的同一标签？\n\n选“否”只改当前场次。", parent=self.winfo_toplevel())
        self.rename_current_speaker(answer.strip(), whole_library=whole)

    # ------------------------------------------------------------------ delete
    def _default_confirm_delete(self, info: dict[str, Any]) -> bool:
        title = self._display_title(int(info["id"]), 48)
        count = int(info.get("segment_count") or 0)
        return bool(messagebox.askyesno(
            "删除场次",
            f"永久删除场次“{title}”及其 {count} 条字幕？\n\n此操作只影响本机字幕库，无法撤销。",
            icon="warning",
            parent=self.winfo_toplevel(),
        ))

    def _ask_delete_session(self) -> None:
        """Delete the selected session after optional confirmation hook."""
        self.delete_current_session()

    def delete_current_session(self) -> bool:
        """Confirm and delete only the selected session, then reset the view."""
        session_id = self._current_session_id
        if session_id is None:
            self.set_status("没有可删除的场次", warn=True)
            return False
        if not self._confirm_pending("删除当前场次"):
            return False
        session_id = int(session_id)
        info = dict(self._sessions.get(session_id) or {"id": session_id, "segment_count": len(self._rows)})
        try:
            approved = (
                self.confirm_delete(info)
                if self.confirm_delete is not None
                else self._default_confirm_delete(info)
            )
        except Exception as exc:
            self.set_status(f"无法确认删除，操作已取消：{exc}", warn=True)
            return False
        if not approved:
            self.set_status("已取消删除")
            return False
        try:
            removed = bool(self.library.delete_session(session_id))
        except Exception as exc:
            self.set_status(f"删除失败：{exc}", warn=True)
            return False
        if not removed:
            self.set_status("删除失败：该场次已不存在或未能删除", warn=True)
            return False
        # Drop every trace of the deleted session before choosing what remains.
        self.search_var.set("")
        self.scope_current_var.set(False)
        self._last_query = ""
        self._last_scoped = False
        self._global_results = False
        self._current_session_id = None
        self._current_segment_id = None
        self._baseline = None
        self._context = {"current": None, "before": [], "after": []}
        self._clear_results()
        self.refresh_sessions(preserve=False)
        if self._current_session_id is not None:
            remaining = self._current_session_id
            self._current_session_id = None
            self._open_session(remaining)
            self.set_status(f"已删除场次 · 当前显示：{self._display_title(remaining, 50)}")
        else:
            self.set_status("已删除场次；字幕库现在为空")
        self._notify_change()
        return True

    # ------------------------------------------------------------------ export
    def export_session_id(self) -> int | None:
        """Session owning the inspected result, falling back to sidebar choice."""
        current = self._current_segment_id
        if current is not None:
            for row in self._rows:
                if int(row["id"]) == int(current) and row.get("session_id") is not None:
                    return int(row["session_id"])
        return None if self._current_session_id is None else int(self._current_session_id)

    def export_current(
        self,
        output_path: str | Path,
        *,
        fmt: str | None = None,
        mode: str = "both",
    ) -> str | None:
        """Export the inspected hit's session locally; return the text too."""
        session_id = self.export_session_id()
        if session_id is None:
            self.set_status("没有可导出的场次", warn=True)
            return None
        suffix = Path(output_path).suffix.lower()
        chosen = fmt or ({".srt": "srt", ".vtt": "vtt", ".txt": "txt", ".md": "markdown", ".markdown": "markdown"}.get(suffix, "srt"))
        try:
            text = _export_session(self.library, session_id, chosen, output_path, mode=mode)
        except Exception as exc:
            self.set_status(f"导出失败：{exc}", warn=True)
            return None
        self.set_status(f"已导出 {len(text.splitlines())} 行 · {Path(output_path).name}")
        return text

    def _ask_export(self) -> None:
        session_id = self.export_session_id()
        if session_id is None:
            self.set_status("没有可导出的场次", warn=True)
            return
        default = f"{self._display_title(session_id, 32)}.srt"
        destination = filedialog.asksaveasfilename(
            parent=self.winfo_toplevel(),
            title="导出字幕",
            defaultextension=".srt",
            initialfile=default,
            filetypes=[("SubRip 字幕", "*.srt"), ("WebVTT 字幕", "*.vtt"), ("纯文本", "*.txt"), ("Markdown", "*.md")],
        )
        if destination:
            self.export_current(destination)


class SubtitleLibraryWindow(tk.Toplevel):
    """Standalone review window opened by the tray/panel on its Tk thread."""

    def __init__(
        self,
        master: tk.Misc,
        library: Any,
        *,
        on_change: Callable[[], Any] | None = None,
        title: str = "LANlisten · 字幕库",
        poll_ms: int = 1200,
        confirm_changes: Callable[[str], str] | None = None,
        confirm_delete: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        super().__init__(master, bg=PALETTE["bg"])
        self.title(title)
        self.geometry("1180x760")
        self.minsize(900, 580)
        self.configure(bg=PALETTE["bg"])
        self.frame = SubtitleLibraryFrame(
            self, library, on_change=on_change, poll_ms=poll_ms,
            confirm_changes=confirm_changes, confirm_delete=confirm_delete,
        )
        self.frame.pack(fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _e: self.close(), add="+")

    def close(self) -> bool:
        """Resolve unsaved edits, then cancel polling and destroy this window.

        Returns False when the user cancelled closing; the window stays open.
        The library itself is owned by the caller and is never closed here.
        """
        try:
            if not self.frame.confirm_close():
                return False
        except Exception:
            return False
        try:
            self.frame.destroy()
        except tk.TclError:
            pass
        try:
            self.destroy()
        except tk.TclError:
            pass
        return True


def open_library_window(
    root: tk.Misc,
    library: Any,
    *,
    on_change: Callable[[], Any] | None = None,
    title: str = "LANlisten · 字幕库",
    on_close: Callable[[], Any] | None = None,
    confirm_changes: Callable[[str], str] | None = None,
    confirm_delete: Callable[[dict[str, Any]], bool] | None = None,
    poll_ms: int = 1200,
) -> SubtitleLibraryWindow:
    """Create and show a new window on the caller's Tk thread.

    The root owns the returned reference if it needs to raise/focus it again.
    Caller can wrap ``on_close`` to clear its own reference.  This helper never
    closes ``library``; the owning application decides the DB lifetime.
    """

    window = SubtitleLibraryWindow(
        root, library, on_change=on_change, title=title, poll_ms=poll_ms,
        confirm_changes=confirm_changes, confirm_delete=confirm_delete,
    )
    if on_close is not None:
        old_close = window.close

        def close() -> bool:
            if not old_close():
                return False
            on_close()
            return True

        window.close = close  # type: ignore[method-assign]
        window.protocol("WM_DELETE_WINDOW", close)
    window.deiconify()
    window.lift()
    return window


__all__ = ["PALETTE", "SubtitleLibraryFrame", "SubtitleLibraryWindow", "open_library_window"]
