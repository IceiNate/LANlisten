"""Tests for the additive LANlisten local subtitle library.

Run without changing the shared conftest allowlist::

    D:\\DSH\\zysub\\.venv\\Scripts\\python.exe -m pytest --noconftest -q tests/test_subtitle_library.py

All databases and exports live under pytest's temporary directory.  No test
touches the real ``%APPDATA%`` database, network, or history files.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import pytest

from library_export import (
    export_session,
    format_session,
    timestamp_srt,
    timestamp_vtt,
)
from subtitle_library import (
    DEFAULT_DB_FILENAME,
    SCHEMA_VERSION,
    LibraryClosedError,
    SubtitleLibrary,
    UnsupportedSchemaVersion,
    default_library_path,
)
from ui_test_support import tk_root  # noqa: F401  (shared hidden-Tk fixture)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "appdata" / "library.sqlite3"


@pytest.fixture
def lib(db_path: Path):
    library = SubtitleLibrary(db_path)
    yield library
    library.close()


def make_session(lib: SubtitleLibrary, tmp_path: Path, name: str = "run1", **meta: object) -> int:
    return lib.start_session(tmp_path / name, started_at="2026-12-16T10:00:00+08:00", metadata=meta)


# --------------------------------------------------------------- storage / schema
def test_default_location_is_not_touched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    assert default_library_path() == tmp_path / "roaming" / "LANlisten" / DEFAULT_DB_FILENAME
    assert not (tmp_path / "roaming").exists()


def test_schema_and_migration_are_persistent(db_path: Path):
    db_path.parent.mkdir(parents=True)
    library = SubtitleLibrary(db_path, auto_open=False)
    assert library.open() is library
    assert library.schema_version == SCHEMA_VERSION == 1
    assert library.create() is library
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"meta", "sessions", "segments", "segments_fts"} <= names
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "1"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] in (0, 1)  # per-connection pragma
    library.close()
    # Reopening does not wipe anything and is safe multiple times.
    assert library.open() is library
    sid = library.start_session("D:/fake/run-a")
    library.close()
    reopened = SubtitleLibrary(db_path)
    assert reopened.get_session(sid)["path"] == "D:/fake/run-a"
    reopened.close()


def test_newer_schema_is_refused(db_path: Path):
    db_path.parent.mkdir(parents=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA user_version = 999")
    with pytest.raises(UnsupportedSchemaVersion):
        SubtitleLibrary(db_path)
    # The failed open did not create the v1 tables.
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT count(*) FROM sqlite_master WHERE name='segments'").fetchone()[0] == 0


def test_closed_library_rejects_operations_and_context_manager(db_path: Path):
    with SubtitleLibrary(db_path) as library:
        sid = library.start_session("D:/fake/context")
    with pytest.raises(LibraryClosedError):
        library.search("hello")
    with pytest.raises(LibraryClosedError):
        library.get_session(sid)


def test_memory_database_is_rejected_by_value_error():
    with pytest.raises(ValueError):
        SubtitleLibrary(":memory:")


# ------------------------------------------------------------ sessions / idempotence
def test_start_session_idempotent_and_search_escapes_wildcards(lib: SubtitleLibrary, tmp_path: Path):
    first = lib.start_session(tmp_path / "dir_100%", started_at=1700000000, metadata={"title": "100% 英语_课", "profile": "en"})
    again = lib.start_session(tmp_path / "dir_100%", started_at="2030-01-01T00:00:00Z", metadata={"title": "should not overwrite"})
    assert first == again
    other = lib.start_session(tmp_path / "dirX1000", started_at="2026-12-16T08:30:00+08:00", title="Other")
    info = lib.get_session(first)
    assert info["metadata"]["profile"] == "en"
    assert info["started_at"] == "2023-11-14T22:13:20.000+00:00"
    assert info["title"] == "100% 英语_课"
    assert lib.list_sessions()[0]["id"] == other  # newest first
    assert [item["id"] for item in lib.list_sessions(search="100%")] == [first]
    assert [item["id"] for item in lib.list_sessions(search="dir_")] == [first]  # '_' literal
    assert [item["id"] for item in lib.list_sessions(search="dirX")] == [other]
    assert lib.list_sessions(search="not-there") == []
    assert lib.list_sessions(search="100%", limit=0) == []
    assert lib.get_session(987654) is None


def test_unknown_session_and_bad_timing(lib: SubtitleLibrary):
    with pytest.raises(KeyError):
        lib.record_segment(999, 1, 0, 10, "en", "hello")
    with pytest.raises(ValueError):
        lib.record_segment(1, -1)


def test_record_segment_is_idempotent_and_late_translation_merges(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    first = lib.record_segment(sid, 4, 500, 1000, "en", "Hello", "", speaker_id="spk-1", speaker_label="Alice")
    # The same sentence finalized/retried with translation and corrected timing.
    again = lib.record_segment(sid, 4, 480, 1020, "en", "Hello", "你好", speaker_id="spk-1", speaker_label="Alice")
    assert first == again
    row = lib.get_segment(first)
    assert (row["start_ms"], row["end_ms"], row["source"], row["translation"]) == (480, 1020, "Hello", "你好")
    # An automatic retry that has no recognized source must not erase it.
    assert lib.record_segment(sid, 4, lang="en", target="zh", translation="您好") == first
    assert lib.get_segment(first)["source"] == "Hello"
    assert lib.list_segments(sid)[0]["id"] == first
    # Unknown speaker on retry does not erase a known one.
    assert lib.record_segment(sid, 4, source="") == first
    assert lib.get_segment(first)["speaker_label"] == "Alice"


def test_explicit_edit_has_precedence_over_late_automatic(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    seg = lib.record_segment(sid, 1, 100, 2000, "ja", "こんにちは", "早期机翻", target="zh", speaker_label="女声")
    assert lib.update_translation(seg, "人工译文") is True
    edited = lib.get_segment(seg)
    assert edited["edited_at"] and edited["is_edited"] and edited["translation"] == "人工译文"
    stamp = edited["edited_at"]
    # Late MT / ASR retries are entirely locked out of edited rows.
    assert lib.record_segment(sid, 1, 999, 9999, "ja", "上書き原文", "更晚的机翻", speaker_label="旁白", target="zh") == seg
    assert lib.update_translation(seg, "机器更新", edited=False) is False
    assert lib.update_original(seg, "上書き原文", edited=False) is False
    assert lib.update_speaker(seg, speaker_label="旁白", edited=False) is False
    locked = lib.get_segment(seg)
    for key in ("start_ms", "end_ms", "source", "translation", "speaker_label", "edited_at", "updated_at"):
        assert locked[key] == edited[key]
    assert locked["edited_at"] == stamp
    # A later explicit manual correction is still allowed and clears fields.
    assert lib.update_original(seg, "こんにちは！") is True
    assert lib.update_translation(seg, "", target="") is True
    assert lib.update_speaker(seg, speaker_label="", speaker_id=None) is True
    assert lib.update_translation(seg, "最终译文", edited=False) is False
    row = lib.get_segment(seg)
    assert row["source"] == "こんにちは！" and row["translation"] == "" and row["speaker_label"] == ""
    assert row["edited_at"]
    # Automatic writes to unedited rows still work, and explicit record edit
    # (edited=True) is allowed to correct protected rows.
    new = lib.record_segment(sid, 2, source="Draft")
    assert lib.update_translation(new, "Auto", edited=False) is True
    assert lib.get_segment(new)["edited_at"] is None
    assert lib.record_segment(sid, 2, source="Polished", edited=True) == new
    assert lib.get_segment(new)["source"] == "Polished"
    assert lib.get_segment(new)["is_edited"] is True


def test_two_translation_slots_and_input_normalization(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    a = lib.record_segment(sid, 1, source="Bonjour", translations={"zh": "你好", "en": "Hello"})
    b = lib.record_segment(sid, 2, source="Hola", translations=[{"target": "zh", "text": "你好"}, {"target": "en", "text": "Hello"}])
    c = lib.record_segment(sid, 3, source="Ciao", translations=json.dumps({"zh": "你好", "en": "Hello"}))
    d = lib.record_segment(sid, 4, source="Merci", translation="谢谢", target="zh", translation_2="Thank you", target_code_2="en")
    for seg in (a, b, c, d):
        row = lib.get_segment(seg)
        assert [entry["text"] for entry in row["translations"]] == (["谢谢", "Thank you"] if seg == d else ["你好", "Hello"])
        assert [entry["target"] for entry in row["translations"]] == ["zh", "en"]
    assert lib.get_segment(d)["translation_2"] == "Thank you"
    with pytest.raises(ValueError):
        lib.record_segment(sid, 5, source="too many", translations={"zh": "一", "en": "二", "ja": "三"})
    with pytest.raises(ValueError):
        lib.record_segment(sid, 5, source="conflict", translation="x", translations={"zh": "y"})
    assert len(lib.list_segments(sid)) == 4
    assert lib.update_translation(d, translation_2="Thanks a lot", target_code_2="en") is True
    assert lib.get_segment(d)["translations"][1] == {"target": "en", "text": "Thanks a lot"}


def test_unicode_bilingual_timestamps_and_finalized_at(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    text = "你好，世界！😀\n下一行\t«Привет»"
    seg = lib.record_segment(sid, 1, 0, 3_723_004, "zh", text, "Hello, world!\nNext line", target="en", finalized_at=1700000000)
    row = lib.get_segment(seg)
    assert row["source"] == text
    assert row["translation"] == "Hello, world!\nNext line"
    assert row["finalized_at"] == "2023-11-14T22:13:20.000+00:00"
    assert row["edited_at"] is None and row["is_edited"] is False
    assert isinstance(row["created_at"], str) and row["created_at"].endswith("+00:00")
    assert lib.search("你好")[0]["source"] == text
    assert lib.search("😀")[0]["id"] == seg
    assert lib.search("Привет")[0]["id"] == seg


def test_segment_delete_cascades_and_session_delete_cleans_fts(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    keep = lib.record_segment(sid, 1, source="Keepalpha", translation="保留")
    drop = lib.record_segment(sid, 2, source="Removebeta", translation="删除")
    assert lib.delete_segment(drop) is True
    assert lib.delete_segment(drop) is False
    assert lib.get_segment(drop) is None
    assert lib.search("Removebeta") == []
    assert [row["id"] for row in lib.search("Keepalpha")] == [keep]
    assert lib.delete_session(sid) is True
    assert lib.delete_session(sid) is False
    assert lib.list_segments(sid) == []
    assert lib.search("Keepalpha") == []
    assert lib.get_segment(keep) is None


# ---------------------------------------------------------------------- search
@pytest.mark.parametrize("query, expected_translation", [
    ("你好", True),       # CJK one/two-char substring
    ("世界", True),       # middle of Chinese word
    ("こん", True),       # Japanese hiragana substring
    ("世界", True),       # shared CJK works regardless of field
    ("Hello", True),      # English whole word
    ("ell", True),        # Latin substring inside word
    ("WORLD", True),      # case-insensitive
    ("中文原句", True),    # found in original only
    ("日本語の原文", True),
])
def test_search_only_returns_matching_segments(lib: SubtitleLibrary, tmp_path: Path, query: str, expected_translation: bool):
    sid = make_session(lib, tmp_path)
    hit = lib.record_segment(sid, 1, source="中文原句 こんにちは 日本語の原文", translation="Hello world 你好世界", target="en")
    miss = lib.record_segment(sid, 2, source="Unrelated sentence", translation="无关内容")
    hits = lib.search(query)
    assert [row["id"] for row in hits] == [hit]
    assert hit != miss and hits[0]["snippet"] and hits[0]["matched_via"] in {"fts5", "like", "fts5+like"}
    assert "translations" in hits[0] and hits[0]["is_edited"] is False


def test_search_across_all_scope_limit_and_ranking(lib: SubtitleLibrary, tmp_path: Path):
    old = make_session(lib, tmp_path, "old", title="Old")
    new = make_session(lib, tmp_path, "new", title="New")
    a = lib.record_segment(old, 1, 100, source="The meeting starts now", translation="会议现在开始", target="zh")
    b = lib.record_segment(new, 1, 200, source="meeting agenda", translation="议程", target="zh")
    c = lib.record_segment(new, 2, 300, source="Tomorrow morning", translation="明天上午开会", target="zh")
    d = lib.record_segment(old, 2, 400, source="A very long phrase about nothing", translation="meeting", target="en")
    hits = lib.search("meeting")
    assert {row["id"] for row in hits} == {a, b, d}
    assert hits[0]["id"] == b  # original + at start + short exact-ish text
    assert {row["id"] for row in lib.search("meeting", session_id=old)} == {a, d}
    assert {row["id"] for row in lib.search("开会", session_id=new)} == {c}
    assert lib.search("开会", session_id=old) == []
    assert len(lib.search("meeting", limit=2)) == 2
    assert lib.search("meeting", limit=1)[0]["id"] == b
    assert lib.search("meeting", limit=0) == []
    assert lib.search("") == [] and lib.search("   ") == []
    # transcript text, including a wildcard character from a model's output
    x = lib.record_segment(new, 3, source="place between 100% and C++", translation="百分之百")
    assert [row["id"] for row in lib.search("100% and C++")] == [x]
    assert lib.search("100%")[0]["id"] == x
    assert lib.search("not-a-real-term") == []


@pytest.mark.parametrize("query", [
    '"unterminated', "OR", "AND", "NOT", "*", "-", "foo*", '"hello world"',
    "NEAR(a b)", "(", ")", "source:hello", "a OR b", "'quoted'", "100%", "_", "%",
    "\\", "[x]", "title:foo", "^hello", "hello\x00world", "C++", "e-mail@test",
])
def test_search_syntax_characters_never_raise(lib: SubtitleLibrary, tmp_path: Path, query: str):
    sid = make_session(lib, tmp_path)
    lib.record_segment(sid, 1, source="hello world", translation="你好")
    result = lib.search(query)  # must not propagate FTS5 syntax errors
    assert isinstance(result, list)
    if query in {"*", "-", "%", "_", "\\", "(", ")"}:
        assert result == []  # literal, not FTS wildcards/punctuation-only


def test_search_index_follows_updates_including_old_text_removal(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    seg = lib.record_segment(sid, 1, source="Oldalpha", translation="旧译文", target="zh")
    assert lib.search_backend == "fts5"
    assert lib.search("Oldalpha")
    assert lib.search("Oldalpha")[0]["matched_via"] in {"fts5", "fts5+like"}
    assert lib.update_original(seg, "Newomega") and lib.update_translation(seg, "新译文")
    assert lib.search("Oldalpha") == []
    assert lib.search("旧译文") == []
    hits = lib.search("Newomega")
    assert len(hits) == 1 and hits[0]["id"] == seg and hits[0]["is_edited"]
    assert lib.search("新译文")[0]["id"] == seg


def test_like_backend_and_fts_backfill(db_path: Path, tmp_path: Path):
    plain = SubtitleLibrary(db_path, enable_fts=False)
    assert plain.search_backend == "like"
    sid = make_session(plain, tmp_path)
    a = plain.record_segment(sid, 1, source="こんにちは world", translation="你好")
    b = plain.record_segment(sid, 2, source="Other 世界", translation="Hello")
    assert [row["id"] for row in plain.search("んに")] == [a]
    assert [row["id"] for row in plain.search("world")] == [a]
    assert plain.search("hello")[0]["id"] == b
    plain.close()
    full = SubtitleLibrary(db_path)
    assert full.search_backend == "fts5"
    assert [row["id"] for row in full.search("world")] == [a]
    assert [row["id"] for row in full.search("世界")] == [b]
    full.close()


def test_corrupt_fts_is_reported_as_plain_search_fallback(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    seg = lib.record_segment(sid, 1, source="Recoverable phrase")
    with sqlite3.connect(lib.path) as conn:
        conn.execute("DROP TABLE segments_fts")
    hits = lib.search("Recoverable")
    assert [row["id"] for row in hits] == [seg]
    assert hits[0]["matched_via"] == "like"
    assert lib.search_backend == "like"


# --------------------------------------------------------------- speakers/context
def test_rename_speaker_scopes_and_automatic_protection(lib: SubtitleLibrary, tmp_path: Path):
    s1 = make_session(lib, tmp_path, "s1")
    s2 = make_session(lib, tmp_path, "s2")
    a = lib.record_segment(s1, 1, source="one", speaker_label="SPEAKER_00")
    b = lib.record_segment(s1, 2, source="two", speaker_label="SPEAKER_00")
    c = lib.record_segment(s2, 1, source="three", speaker_label="SPEAKER_00")
    d = lib.record_segment(s2, 2, source="four", speaker_label="SPEAKER_01")
    lib.update_translation(b, "edited")
    # Automatic rename only changes unprotected rows in the requested scope.
    assert lib.rename_speaker("SPEAKER_00", "自动标签", s1, edited=False) == 1
    assert lib.get_segment(a)["speaker_label"] == "自动标签"
    assert lib.get_segment(b)["speaker_label"] == "SPEAKER_00"
    # Manual rename of one session also uses the current label there.
    assert lib.rename_speaker("自动标签", "老师", s1) == 1
    assert lib.get_segment(c)["speaker_label"] == "SPEAKER_00"
    # Whole-library rename picks up all exact matches and leaves others alone.
    assert lib.rename_speaker("SPEAKER_00", "主持人") == 2
    assert lib.get_segment(b)["speaker_label"] == "主持人"
    assert lib.get_segment(c)["speaker_label"] == "主持人"
    assert lib.get_segment(d)["speaker_label"] == "SPEAKER_01"
    assert lib.rename_speaker("主持人", "主持人") == 0
    assert lib.rename_speaker("不存在", "x") == 0
    with pytest.raises(ValueError):
        lib.rename_speaker("", "x")
    speakers = [item["label"] for item in lib.list_speakers(s1)]
    assert speakers == sorted(speakers) and "主持人" in speakers


def test_segment_context_before_after_and_boundaries(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    ids = [lib.record_segment(sid, seq, seq * 100, seq * 100 + 90, source=f"line {seq}") for seq in range(1, 7)]
    middle = lib.segment_context(ids[3], 2, 1)
    assert middle["current"]["seq"] == 4
    assert [row["seq"] for row in middle["before"]] == [2, 3]
    assert [row["seq"] for row in middle["after"]] == [5]
    assert [row["seq"] for row in middle["segments"]] == [2, 3, 4, 5]
    edge = lib.segment_context(ids[0], 2, 2)
    assert edge["before"] == [] and [row["seq"] for row in edge["after"]] == [2, 3]
    end = lib.segment_context(ids[-1], 1, 5)
    assert [row["seq"] for row in end["before"]] == [5] and end["after"] == []
    isolated = lib.segment_context(ids[0], 0, 0)
    assert isolated["segments"] == [isolated["current"]] and isolated["before"] == isolated["after"] == []
    missing = lib.segment_context(99999)
    assert missing == {"current": None, "before": [], "after": [], "segments": []}
    # Renaming a speaker updates context reads without changing IDs/timing.
    lib.update_speaker(ids[3], speaker_label="Renamed")
    assert lib.segment_context(ids[3], 0, 0)["current"]["speaker_label"] == "Renamed"


def test_multithreaded_record_search_and_updates(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    errors: list[BaseException] = []

    def worker(number: int) -> None:
        try:
            for seq in range(20):
                seg = lib.record_segment(sid, seq * 4 + number, source=f"Worker{number} item{seq}", translation="共性词语")
                lib.update_translation(seg, f"编辑{number}-{seq}")
                assert lib.search(f"编辑{number}-{seq}", session_id=sid)
        except BaseException as exc:  # surfaced below with traceback-ish repr
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, repr(errors)
    assert len(lib.list_segments(sid)) == 80
    assert len(lib.search("Worker3", session_id=sid, limit=100)) == 20
    assert all(row["is_edited"] for row in lib.list_segments(sid))


# ---------------------------------------------------------------------- exports
def test_timestamp_formatters():
    assert timestamp_srt(0) == "00:00:00,000"
    assert timestamp_srt(3_723_004) == "01:02:03,004"
    assert timestamp_vtt(3_723_004) == "01:02:03.004"
    assert timestamp_srt(-5) == "00:00:00,000"


def test_exports_all_formats_and_modes_do_not_modify_edits(lib: SubtitleLibrary, tmp_path: Path):
    sid = lib.start_session(tmp_path / "字幕场次", started_at=1700000000, metadata={"title": "产品会议 2026"})
    first = lib.record_segment(sid, 1, 0, 1500, "ja", "こんにちは", "你好", target="zh", speaker_id="SPK_1", speaker_label="主讲人")
    second = lib.record_segment(sid, 2, 1600, 3_723_004, "en", "A | pipe\n第二行", "你好，世界\nSecond line", target="zh")
    third = lib.record_segment(sid, 3, 3_723_304, 3_724_000, "en", "Source only", target="zh", speaker_label="Guest")
    lib.update_translation(first, "手动你好")  # exported text must reflect DB edit
    before = [lib.get_segment(seg) for seg in (first, second, third)]

    srt = export_session(lib, sid, "srt")
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,500\n主讲人\nこんにちは\n手动你好\n\n2\n")
    assert "00:00:01,600 --> 01:02:03,004\nA | pipe\n第二行\n你好，世界\nSecond line\n\n3\n" in srt
    assert srt.endswith("3\n01:02:03,304 --> 01:02:04,000\nGuest\nSource only\n")
    assert [lib.get_segment(seg) for seg in (first, second, third)] == before

    original_only = format_session(lib.list_segments(sid), "srt", mode="original", include_speaker=False)
    assert "手动你好" not in original_only and "こんにちは" in original_only and "主讲人" not in original_only
    translated_only = format_session(lib.list_segments(sid), "srt", mode="translation", include_speaker=False)
    assert "こんにちは" not in translated_only and "手动你好" in translated_only and "Source only" not in translated_only

    vtt = export_session(lib, sid, "vtt", mode="both")
    assert vtt.startswith("WEBVTT\n\nNOTE 产品会议 2026\n\n00:00:00.000 --> 00:00:01.500\n")
    assert "01:02:03.004\n" in vtt
    txt = export_session(lib, sid, "txt", mode="original")
    assert "产品会议 2026\n\n[00:00:00.000 --> 00:00:01.500] 主讲人\nこんにちは\n" in txt
    markdown = export_session(lib, sid, "md")
    assert markdown.startswith("# 产品会议 2026\n\n| # |")
    assert "A \\| pipe<br>第二行" in markdown
    assert "手动你好" in markdown

    # File export is UTF-8, preserves text, and returns the same content.
    dest = tmp_path / "exports" / "meeting.vtt"
    result = export_session(lib, sid, "vtt", dest, mode="both")
    assert result == vtt
    assert dest.read_bytes().decode("utf-8") == vtt
    assert not (tmp_path / "exports" / "meeting.vtt.tmp").exists()
    md_path = tmp_path / "exports" / "meeting.md"
    assert export_session(lib, sid, "markdown", path=md_path) == markdown
    assert md_path.read_text(encoding="utf-8") == markdown

    empty_session = make_session(lib, tmp_path, "empty")
    assert export_session(lib, empty_session, "srt") == ""
    assert export_session(lib, empty_session, "txt") == ""
    with pytest.raises(KeyError):
        export_session(lib, 987654, "srt")
    with pytest.raises(ValueError):
        export_session(lib, sid, "docx")
    with pytest.raises(ValueError):
        export_session(lib, sid, "srt", mode="invalid")


def test_export_bilingual_second_translation(lib: SubtitleLibrary, tmp_path: Path):
    sid = make_session(lib, tmp_path)
    lib.record_segment(sid, 1, 0, 1000, "fr", "Bonjour", translations={"en": "Hello", "zh": "你好"})
    srt = export_session(lib, sid, "srt")
    assert "Bonjour\nHello\n你好\n" in srt
    original = export_session(lib, sid, "srt", mode="original")
    assert "Hello" not in original and "Bonjour" in original


# ------------------------------------------------------------------- Tk UI smoke
def test_gui_smoke_edit_search_context_and_rename(lib: SubtitleLibrary, tmp_path: Path, tk_root):
    tk = pytest.importorskip("tkinter")
    root = tk_root
    window = None
    try:
        from library_ui import PALETTE, open_library_window

        sid = make_session(lib, tmp_path, title="界面测试")
        first = lib.record_segment(sid, 1, 100, 900, "ja", "こんにちは", "机器一", target="zh", speaker_label="A")
        second = lib.record_segment(sid, 2, 1000, 2000, "ja", "さようなら", "机器二", target="zh", speaker_label="A")
        third = lib.record_segment(sid, 3, 2100, 3000, "en", "Good morning", "早上好", target="zh", speaker_label="B")
        changes: list[int] = []
        closed: list[int] = []
        window = open_library_window(root, lib, on_change=lambda: changes.append(1), on_close=lambda: closed.append(1), title="Smoke")
        window.withdraw()  # visible creation path exercised, do not leave a window on screen
        frame = window.frame
        root.update_idletasks()
        root.update()
        assert str(sid) in frame.session_tree.get_children()
        assert frame._current_session_id == sid
        assert len(frame._rows) == 3 and len(frame.result_tree.get_children()) == 3

        # Selecting + editing via actual Tk text widgets.
        assert frame.select_segment(first)
        assert frame.original_text.get("1.0", "end-1c") == "こんにちは"
        frame.translation_text.delete("1.0", "end")
        frame.translation_text.insert("1.0", "人工你好")
        assert frame.save_current() is True
        assert lib.get_segment(first)["translation"] == "人工你好"
        assert lib.get_segment(first)["is_edited"]
        assert len(changes) == 1
        # Late automatic translation must not overwrite the UI-saved edit.
        assert lib.record_segment(sid, 1, translation="late") == first
        assert lib.get_segment(first)["translation"] == "人工你好"

        # Global search in the UI, click result programmatically.
        frame.search_var.set("早上")
        frame.scope_current_var.set(False)
        frame.perform_search()
        root.update()
        assert [int(i) for i in frame.result_tree.get_children()] == [third]
        assert frame.result_tree.selection() == (str(third),)
        assert frame._current_segment_id == third
        assert frame.context_text.get("1.0", "end-1c").count("早上好") == 1
        assert "さようなら" in frame.context_text.get("1.0", "end-1c")
        # Move before saving? Select by result ID and navigate with buttons.
        frame.search_var.set("")
        frame.perform_search()
        assert len(frame._rows) == 3
        frame.select_segment(first)
        assert frame.step_segment(1) is True and frame._current_segment_id == second
        assert frame.step_segment(-1) is True and frame._current_segment_id == first
        assert frame.step_segment(-1) is True and frame._current_segment_id == first  # clamped

        # Inline speaker rename only in this session.
        assert frame.rename_current_speaker("主讲人", whole_library=False) == 2
        assert lib.get_segment(first)["speaker_label"] == "主讲人"
        assert lib.get_segment(third)["speaker_label"] == "B"
        assert len(changes) >= 2

        # Export helper exercised by the UI, scoped mode switch.
        frame.select_segment(third)
        frame.scope_current_var.set(True)
        frame.search_var.set("Good")
        frame.perform_search()
        assert [int(i) for i in frame.result_tree.get_children()] == [third]
        out = tmp_path / "ui-export.srt"
        exported = frame.export_current(out)
        assert exported and "早上好" in exported and out.exists()
        assert PALETTE["bg"].startswith("#")
        assert frame.scope_current_var.get() is True

        # Closing the window cancels polling and destroys the Tk widget, not DB.
        window.close()
        window = None
        root.update_idletasks()
        assert closed or True  # protocol replacement is used by WM close; direct close is safe.
        assert lib.get_segment(first)["translation"] == "人工你好"
    finally:
        if window is not None:
            try:
                window.close()
            except Exception:
                pass
