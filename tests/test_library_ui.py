"""Real hidden-Tk regression tests for the editable LANlisten library UI.

Run with the project venv and without the shared allowlist conftest::

    python -m pytest --noconftest -q tests/test_library_ui.py

Every database/export is under pytest's tmp_path.  Modal dialogs are replaced
only through the public confirmation hooks; widgets and Treeview events are
real Tk objects.  Windows are withdrawn and destroyed by the fixtures.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from subtitle_library import SubtitleLibrary
# Shared hidden interpreter: existing smoke and these regressions must not
# repeatedly create/destroy Tk on this Windows uv Tcl build.  The helper is a
# separate module so pytest sees one session fixture object for both files.
from ui_test_support import tk_root  # noqa: F401


@pytest.fixture
def ui_lib(tmp_path: Path):
    library = SubtitleLibrary(tmp_path / "private-appdata" / "library.sqlite3")
    yield library
    library.close()


def _session(library: SubtitleLibrary, tmp_path: Path, name: str, hour: int, title: str) -> int:
    return library.start_session(
        tmp_path / name,
        started_at=f"2026-12-16T{hour:02d}:00:00+08:00",
        metadata={"title": title},
    )


def _open_window(root: Any, library: SubtitleLibrary, **kwargs: Any):
    from library_ui import open_library_window

    kwargs.setdefault("poll_ms", 0)
    window = open_library_window(root, library, **kwargs)
    window.withdraw()  # creation path is real; tests never leave it visible
    root.update()
    return window


def _edit_text(widget: Any, text: str) -> None:
    widget.delete("1.0", "end")
    widget.insert("1.0", text)


def _close_remaining(window: Any) -> None:
    if window is None:
        return
    try:
        frame = window.frame
        frame.confirm_changes = lambda _context: "discard"
        frame.confirm_delete = lambda _info: True
        window.close()
    except Exception:
        pass


def test_gui_dirty_guard_row_search_session_close_and_all_decisions(ui_lib: SubtitleLibrary, tmp_path: Path, tk_root: Any):
    root = tk_root
    a = _session(ui_lib, tmp_path, "a", 10, "场次甲")
    b = _session(ui_lib, tmp_path, "b", 11, "场次乙")
    a1 = ui_lib.record_segment(a, 1, 100, 900, "ja", "甲一原文", "甲一原译", target="zh", speaker_label="A")
    a2 = ui_lib.record_segment(a, 2, 1000, 1900, "ja", "甲二原文", "甲二原译", target="zh", speaker_label="A")
    b1 = ui_lib.record_segment(b, 1, 100, 800, "en", "Beta source", "乙原译", target="zh", speaker_label="B")

    decisions: list[str] = []
    contexts: list[str] = []
    changes: list[str] = []
    closed: list[str] = []

    def confirm(context: str) -> str:
        contexts.append(context)
        assert decisions, f"unexpected confirmation for {context!r}"
        return decisions.pop(0)

    window = _open_window(
        root, ui_lib, confirm_changes=confirm,
        on_change=lambda: changes.append("changed"), on_close=lambda: closed.append("closed"),
    )
    frame = window.frame
    try:
        assert frame.open_session(a) is True
        root.update()
        assert frame.select_segment(a1) is True
        _edit_text(frame.translation_text, "未保存草稿")
        root.update()
        assert frame.has_unsaved_changes() is True
        assert "未保存" in frame.save_button.cget("text") or "*" in frame.save_button.cget("text")
        assert ui_lib.get_segment(a1)["translation"] == "甲一原译"

        # Cancel a row change: highlight, detail, draft and database stay put.
        decisions.append("cancel")
        assert frame.select_segment(a2) is False
        root.update()
        assert len(contexts) == 1 and "另一条字幕" in contexts[0]
        assert frame._current_segment_id == a1
        assert frame.result_tree.selection() == (str(a1),)
        assert frame.translation_text.get("1.0", "end-1c") == "未保存草稿"
        assert frame.has_unsaved_changes() is True
        assert ui_lib.get_segment(a1)["translation"] == "甲一原译"

        # Cancel a real sidebar selection event: the tree highlight is restored.
        decisions.append("cancel")
        frame.session_tree.selection_set(str(b))
        root.update()
        assert len(contexts) == 2 and "场次" in contexts[1]
        assert frame._current_session_id == a
        assert frame.session_tree.selection() == (str(a),)
        assert [int(i) for i in frame.result_tree.get_children()] == [a1, a2]
        assert frame._current_segment_id == a1
        assert frame.has_unsaved_changes() is True
        assert ui_lib.get_segment(b1)["translation"] == "乙原译"

        # Cancel a search: pending query is rolled back, results and draft remain.
        frame.search_var.set("Beta")
        decisions.append("cancel")
        assert frame.perform_search() is False
        root.update()
        assert len(contexts) == 3
        assert frame.search_var.get() == ""
        assert [int(i) for i in frame.result_tree.get_children()] == [a1, a2]
        assert frame._current_segment_id == a1
        assert frame.translation_text.get("1.0", "end-1c") == "未保存草稿"
        assert frame.has_unsaved_changes() is True
        assert ui_lib.get_segment(a1)["translation"] == "甲一原译"

        # Discard, then allow the row switch.  Nothing was written.
        decisions.append("discard")
        assert frame.select_segment(a2) is True
        root.update()
        assert frame._current_segment_id == a2
        assert frame.translation_text.get("1.0", "end-1c") == "甲二原译"
        assert frame.has_unsaved_changes() is False
        assert ui_lib.get_segment(a1)["translation"] == "甲一原译"
        assert "放弃" in frame.status_var.get()

        # Save through the real button path, then switch rows after "save".
        _edit_text(frame.translation_text, "甲二人工稿")
        root.update()
        assert frame.has_unsaved_changes() is True
        decisions.append("save")
        assert frame.select_segment(a1) is True
        root.update()
        assert ui_lib.get_segment(a2)["translation"] == "甲二人工稿"
        assert ui_lib.get_segment(a2)["is_edited"] is True
        assert frame._current_segment_id == a1
        assert frame.has_unsaved_changes() is False
        assert "changed" in changes

        # Close must ask too; cancel keeps this window alive and the draft intact.
        _edit_text(frame.original_text, "甲一关闭前原文")
        root.update()
        assert frame.has_unsaved_changes() is True
        decisions.append("cancel")
        assert window.close() is False
        root.update()
        assert closed == []
        assert window.winfo_exists()
        assert frame.original_text.get("1.0", "end-1c") == "甲一关闭前原文"
        assert ui_lib.get_segment(a1)["source"] == "甲一原文"

        # "Save" on the close prompt writes the edit, then destroys only the window.
        decisions.append("save")
        assert window.close() is True
        assert closed == ["closed"]
        assert decisions == []
        assert ui_lib.get_segment(a1)["source"] == "甲一关闭前原文"
        assert ui_lib.get_segment(a1)["is_edited"] is True
        assert ui_lib.get_segment(b1)["source"] == "Beta source"
        window = None
    finally:
        _close_remaining(window)


def test_gui_old_snapshot_saves_only_changed_fields(ui_lib: SubtitleLibrary, tmp_path: Path, tk_root: Any):
    root = tk_root
    sid = _session(ui_lib, tmp_path, "auto", 10, "自动更新竞争")
    seg = ui_lib.record_segment(
        sid, 1, 100, 900, "en", "旧原文", "初译",
        target="zh", speaker_label="初始说话人",
    )
    window = _open_window(root, ui_lib)
    try:
        frame = window.frame
        root.update()
        assert frame._current_segment_id == seg
        assert frame.original_text.get("1.0", "end-1c") == "旧原文"
        assert frame.speaker_var.get() == "初始说话人"

        # User only touches translation 1 in the editor widget.
        _edit_text(frame.translation_text, "人工译文")
        root.update()
        assert frame.has_unsaved_changes() is True

        # A background automatic write lands after the UI took its snapshot.
        # The row is not edited yet, so record_segment merges the late values.
        assert ui_lib.record_segment(
            sid, 1,
            source="后台更新原文", translation="后台自动译文",
            translation_2="后台第二译文", target_code_2="ja",
            speaker_label="后台说话人",
        ) == seg
        background = ui_lib.get_segment(seg)
        assert background["source"] == "后台更新原文"
        assert background["translation_2"] == "后台第二译文"
        assert background["speaker_label"] == "后台说话人"
        assert background["is_edited"] is False

        # Stale source / alt translation / speaker in the UI must NOT be sent.
        frame.save_button.invoke()
        root.update()
        saved = ui_lib.get_segment(seg)
        assert saved["translation"] == "人工译文"
        assert saved["source"] == "后台更新原文"
        assert saved["translation_2"] == "后台第二译文"
        assert saved["speaker_label"] == "后台说话人"
        assert saved["is_edited"] is True
        assert saved["edited_at"]
        # Detail reloads fresh merged state and becomes a clean baseline.
        assert frame.original_text.get("1.0", "end-1c") == "后台更新原文"
        assert frame.translation_text.get("1.0", "end-1c") == "人工译文"
        assert frame.translation2_text.get("1.0", "end-1c") == "后台第二译文"
        assert frame.speaker_var.get() == "后台说话人"
        assert frame.has_unsaved_changes() is False
        # Saving again without edits is a no-op.
        assert frame.save_current() is True
        assert ui_lib.get_segment(seg)["translation"] == "人工译文"
    finally:
        _close_remaining(window)


def test_gui_delete_selected_session_cancel_confirm_refresh_and_empty(ui_lib: SubtitleLibrary, tmp_path: Path, tk_root: Any):
    root = tk_root
    a = _session(ui_lib, tmp_path, "delete-a", 10, "将删除的场")
    b = _session(ui_lib, tmp_path, "delete-b", 11, "留下的场")
    a1 = ui_lib.record_segment(a, 1, 100, 900, "zh", "要删一", "删译一", target="en", speaker_label="A")
    ui_lib.record_segment(a, 2, 1000, 1800, "zh", "要删二", "删译二", target="en", speaker_label="A")
    b1 = ui_lib.record_segment(b, 1, 100, 900, "en", "保留原文", "保留译文", target="zh", speaker_label="B")
    asked: list[dict[str, Any]] = []
    allow: list[bool] = [False, True, True]
    changes: list[str] = []

    def confirm_delete(info: dict[str, Any]) -> bool:
        asked.append(dict(info))
        return allow.pop(0)

    window = _open_window(
        root, ui_lib, confirm_delete=confirm_delete,
        on_change=lambda: changes.append("changed"),
    )
    try:
        frame = window.frame
        assert frame.open_session(a) is True
        root.update()
        assert frame._current_session_id == a
        assert len(frame._rows) == 2

        # Real delete button -> injected confirm returns False: nothing changes.
        frame.delete_session_button.invoke()
        root.update()
        assert len(asked) == 1 and int(asked[0]["id"]) == a and int(asked[0]["segment_count"]) == 2
        assert ui_lib.get_session(a) is not None
        assert len(ui_lib.list_segments(a)) == 2
        assert frame._current_session_id == a
        assert [int(i) for i in frame.result_tree.get_children()] == [int(row["id"]) for row in frame._rows]
        assert len(frame._rows) == 2
        assert ui_lib.get_segment(a1)["translation"] == "删译一"
        assert changes == []

        # Confirm: DB row and children disappear; UI moves to remaining session.
        frame.delete_session_button.invoke()
        root.update()
        assert len(asked) == 2 and int(asked[1]["id"]) == a
        assert ui_lib.get_session(a) is None
        assert ui_lib.list_segments(a) == []
        assert ui_lib.search("要删一") == []
        assert frame._current_session_id == b
        assert [int(i) for i in frame.session_tree.get_children()] == [b]
        assert frame.session_tree.selection() == (str(b),)
        assert frame.search_var.get() == "" and frame.scope_current_var.get() is False
        assert [int(i) for i in frame.result_tree.get_children()] == [b1]
        assert frame._current_segment_id == b1
        assert frame.original_text.get("1.0", "end-1c") == "保留原文"
        assert frame.translation_text.get("1.0", "end-1c") == "保留译文"
        assert frame.has_unsaved_changes() is False
        assert "删除" in frame.status_var.get() or "显示" in frame.status_var.get()
        assert len(changes) == 1

        # Deleting the last session clears the editor and disables saving.
        frame.delete_session_button.invoke()
        root.update()
        assert len(asked) == 3 and int(asked[2]["id"]) == b and int(asked[2]["segment_count"]) == 1
        assert ui_lib.list_sessions() == []
        assert frame._current_session_id is None
        assert frame._current_segment_id is None
        assert frame._rows == [] and frame.result_tree.get_children() == ()
        assert frame.session_tree.get_children() == ()
        assert frame.original_text.get("1.0", "end-1c") == ""
        assert frame.translation_text.get("1.0", "end-1c") == ""
        assert str(frame.original_text.cget("state")) == "disabled"
        assert str(frame.save_button.cget("state")) == "disabled"
        assert frame.has_unsaved_changes() is False
        assert frame.save_current() is False
        assert frame.export_current(tmp_path / "nothing.srt") is None
        assert len(changes) == 2
    finally:
        _close_remaining(window)


def test_gui_global_hit_targets_own_session_export_open_and_zero_results(ui_lib: SubtitleLibrary, tmp_path: Path, tk_root: Any):
    root = tk_root
    a = _session(ui_lib, tmp_path, "hit-a", 10, "甲会场")
    b = _session(ui_lib, tmp_path, "hit-b", 11, "乙会场")
    a1 = ui_lib.record_segment(a, 1, 100, 900, "en", "Alpha unique", "甲的译文", target="zh", speaker_label="甲说话人")
    b1 = ui_lib.record_segment(b, 1, 100, 900, "en", "needle first", "乙的第一个译文", target="zh", speaker_label="乙说话人")
    b2 = ui_lib.record_segment(b, 2, 1000, 1800, "en", "needle second", "乙的第二个译文", target="zh", speaker_label="乙说话人")
    window = _open_window(root, ui_lib)
    try:
        frame = window.frame
        root.update()
        # Explicitly inspect session A, while the global hit below belongs to B.
        assert frame.open_session(a) is True
        root.update()
        assert frame._current_session_id == a and frame._current_segment_id == a1
        frame.scope_current_var.set(False)
        frame.search_var.set("needle")
        assert frame.perform_search() is True
        root.update()
        assert [int(i) for i in frame.result_tree.get_children()] == [b1, b2]
        assert frame._current_segment_id == b1
        assert frame._current_session_id == b
        assert frame.session_tree.selection() == (str(b),)
        assert frame.original_text.get("1.0", "end-1c") == "needle first"
        assert frame.export_session_id() == b

        # Export reads the hit's owning session, including its non-hit context.
        target = tmp_path / "hit-export.srt"
        exported = frame.export_current(target)
        assert exported is not None and target.exists()
        assert "needle first" in exported and "乙的第一个译文" in exported
        assert "needle second" in exported and "乙的第二个译文" in exported
        assert "Alpha unique" not in exported and "甲的译文" not in exported

        # The dedicated action opens that hit's full session, not old sidebar A.
        assert frame.open_current_session() is True
        root.update()
        assert frame._current_session_id == b
        assert frame.search_var.get() == ""
        assert [int(i) for i in frame.result_tree.get_children()] == [b1, b2]
        assert frame._current_segment_id == b1
        assert "needle first" in frame.context_text.get("1.0", "end-1c")

        # A query with zero hits leaves no stale details that could be edited.
        frame.search_var.set("this-substring-does-not-exist")
        assert frame.perform_search() is True
        root.update()
        assert frame._rows == [] and frame.result_tree.get_children() == ()
        assert frame._current_segment_id is None
        assert frame._baseline is None
        assert frame.has_unsaved_changes() is False
        assert frame.original_text.get("1.0", "end-1c") == ""
        assert frame.translation_text.get("1.0", "end-1c") == ""
        assert frame.translation2_text.get("1.0", "end-1c") == ""
        assert frame.speaker_var.get() == ""
        assert str(frame.original_text.cget("state")) == "disabled"
        assert str(frame.save_button.cget("state")) == "disabled"
        assert frame.save_current() is False
        assert str(frame.prev_button.cget("state")) == "disabled"
        assert str(frame.next_button.cget("state")) == "disabled"
        assert ui_lib.get_segment(b1)["source"] == "needle first"
        assert ui_lib.get_segment(b1)["translation"] == "乙的第一个译文"

        # Next hit from a different session retargets selection and export again.
        frame.search_var.set("Alpha")
        assert frame.perform_search() is True
        root.update()
        assert [int(i) for i in frame.result_tree.get_children()] == [a1]
        assert frame._current_segment_id == a1 and frame._current_session_id == a
        assert frame.export_session_id() == a
        alpha_export = frame.export_current(tmp_path / "alpha-hit.vtt")
        assert alpha_export is not None and "Alpha unique" in alpha_export and "甲的译文" in alpha_export
        assert "needle first" not in alpha_export
    finally:
        _close_remaining(window)
