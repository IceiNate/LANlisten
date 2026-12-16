"""Local, editable subtitle library for LANlisten.

The module is deliberately independent of the Tk application and of the rest
of LANlisten.  It uses only the Python standard library and keeps all data in
one SQLite file.  Nothing is sent over the network, and no subtitle text is
written to a log.

Typical use::

    lib = SubtitleLibrary(path)                  # opens + migrates
    sid = lib.start_session(session_dir, started_at=timestamp)
    seg_id = lib.record_segment(sid, seq=1, start_ms=120, end_ms=1840,
                                lang="ja", source="こんにちは",
                                translation="你好", target="zh")
    lib.record_segment(sid, seq=1, translation="您好")   # late MT, no edit yet
    lib.update_translation(seg_id, "您好！")              # explicit user edit
    lib.search("您")                                      # CJK substring search
    lib.close()

Automatic writes (``record_segment`` and ``update_*(..., edited=False)``) never
change a segment whose ``edited_at`` is set.  A user edit takes precedence over
a late or retried translation.  ``edited=True`` is the default for the
``update_*`` methods.

Schema version 1:

* ``sessions`` -- stable id, unique session directory, start time, metadata JSON.
* ``segments`` -- at most two (target code, translation text) slots, source,
  timings, speaker fields, finalized/edited timestamps, unique (session, seq).
* ``segments_fts`` -- FTS5 external-content index over source + translations,
  maintained by triggers when FTS5 is available.  Queries that need true
  substring matching (CJK, short terms, punctuation) use an escaped LIKE
  prefilter; Latin word queries combine FTS5 bm25 with literal substring
  scoring.  If FTS5 cannot be created, the same search API transparently uses
  LIKE only.
* ``meta`` -- small key/value table (schema version, format marker).
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


SCHEMA_VERSION = 1
DEFAULT_DB_FILENAME = "library.sqlite3"
_UNSET: Any = object()

_CJK_RE = re.compile(
    "["
    "\u2e80-\u2fff"       # CJK radicals / Kangxi
    "\u3040-\u30ff"       # Hiragana + Katakana
    "\u3100-\u31ff"       # Bopomofo, Kana extensions
    "\u3400-\u4dbf"       # CJK extension A
    "\u4e00-\u9fff"       # CJK unified ideographs
    "\uf900-\ufaff"       # CJK compatibility ideographs
    "\uac00-\ud7af"       # Hangul syllables
    "]"
)
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class LibraryError(Exception):
    """Base exception for subtitle library failures."""


class LibraryClosedError(LibraryError):
    """Raised when an operation is attempted on a closed library."""


class UnsupportedSchemaVersion(LibraryError):
    """Raised when the database was written by a newer schema."""


def default_library_path() -> Path:
    """Return ``%APPDATA%\\LANlisten\\library.sqlite3`` without creating it."""

    base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(base) / "LANlisten" / DEFAULT_DB_FILENAME


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _normalize_timestamp(value: Any, *, none_means_now: bool = True) -> str | None:
    """Accept ISO text, datetime, or Unix seconds/milliseconds; store text."""

    if value is None:
        return _utc_now() if none_means_now else None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds")
    if isinstance(value, bool):
        raise TypeError("timestamp cannot be a bool")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError("timestamp must be finite")
        number = float(value)
        # LANlisten uses time.time() (seconds), but accepting epoch ms is handy.
        if abs(number) > 100_000_000_000:
            number /= 1000.0
        return datetime.fromtimestamp(number, timezone.utc).isoformat(timespec="milliseconds")
    text = str(value).strip()
    return text or (_utc_now() if none_means_now else None)


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _milliseconds(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise TypeError("milliseconds cannot be a bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid millisecond value: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"invalid millisecond value: {value!r}")
    return max(0, int(round(number)))


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _json_mapping(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _escape_like(text: str) -> str:
    """Escape a user string for ``LIKE ... ESCAPE '!'``."""

    return text.replace("!", "!!").replace("%", "!%").replace("_", "!_")


def _contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def _fts_query(query: str) -> str | None:
    """Build a safe quoted FTS5 expression, or None to use LIKE only.

    User punctuation is never passed to the FTS grammar.  Short and CJK
    queries stay on the literal-substring path, which also handles one or two
    Chinese/Japanese characters (FTS trigram cannot index those reliably).
    """

    stripped = (query or "").strip()
    if len(stripped) < 3 or _contains_cjk(stripped):
        return None
    tokens = _TOKEN_RE.findall(stripped)
    if not tokens or any(len(token) < 2 for token in tokens):
        return None
    quoted = ['"' + token.replace('"', '""') + '"*' for token in tokens]
    return " AND ".join(quoted)


def _coerce_translation_entries(
    value: Any, targets_hint: Any = ""
) -> list[tuple[str, str]]:
    """Normalize supported translation collections to [(code, text), ...].

    Supported: mapping {code: text}; list of {target|target_code, text|
    translation}; list of (code, text) pairs; list of plain texts with codes
    taken from ``targets_hint``; or a JSON encoding of one of those shapes.
    """

    if value is None:
        return []
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith(("{", "[")):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("translations JSON is invalid") from exc
            return _coerce_translation_entries(parsed, targets_hint)
        code_hint = _text(targets_hint).split()
        return [(_text(code_hint[0]) if code_hint else "", raw)] if raw else []

    entries: list[tuple[str, str]] = []
    if isinstance(value, Mapping):
        for code, text in value.items():
            entries.append((_text(code), _text(text)))
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        hints = _text(targets_hint).split()
        plain_index = 0
        for item in value:
            if isinstance(item, Mapping):
                code = item.get(
                    "target",
                    item.get("target_code", item.get("lang", item.get("code", ""))),
                )
                text = item.get("text", item.get("translation", ""))
                entries.append((_text(code), _text(text)))
            elif isinstance(item, (tuple, list)) and len(item) == 2 and not isinstance(
                item, (str, bytes)
            ):
                entries.append((_text(item[0]), _text(item[1])))
            else:
                code = _text(hints[plain_index]) if plain_index < len(hints) else ""
                entries.append((code, _text(item)))
                plain_index += 1
    else:
        raise TypeError("translations must be a mapping, a list, or JSON")
    entries = [(code, text) for code, text in entries if code or text]
    if len(entries) > 2:
        raise ValueError("LANlisten supports at most two translations per segment")
    return entries


def _resolve_alias(
    first_name: str, first_value: Any, second_name: str, second_value: Any
) -> Any:
    first_set = first_value is not _UNSET
    second_set = second_value is not _UNSET
    if first_set and second_set and first_value != second_value:
        raise ValueError(f"conflicting {first_name} and {second_name}")
    if first_set:
        return first_value
    if second_set:
        return second_value
    return _UNSET


_CREATE_BASE_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        path TEXT NOT NULL UNIQUE,
        started_at TEXT NOT NULL,
        metadata TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS segments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        start_ms INTEGER NOT NULL DEFAULT 0 CHECK (start_ms >= 0),
        end_ms INTEGER NOT NULL DEFAULT 0 CHECK (end_ms >= 0),
        source_lang TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT '',
        translation TEXT NOT NULL DEFAULT '',
        target_code TEXT NOT NULL DEFAULT '',
        translation_2 TEXT NOT NULL DEFAULT '',
        target_code_2 TEXT NOT NULL DEFAULT '',
        speaker_id TEXT,
        speaker_label TEXT NOT NULL DEFAULT '',
        finalized_at TEXT,
        edited_at TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (session_id, seq)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_segments_speaker_label ON segments(speaker_label)",
    "CREATE INDEX IF NOT EXISTS idx_segments_session_start ON segments(session_id, start_ms)",
)

_CREATE_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    source, translation, translation_2,
    content='segments',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
)
"""

_CREATE_FTS_TRIGGERS = (
    """
    CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
        INSERT INTO segments_fts(rowid, source, translation, translation_2)
        VALUES (new.id, new.source, new.translation, new.translation_2);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
        INSERT INTO segments_fts(segments_fts, rowid, source, translation, translation_2)
        VALUES ('delete', old.id, old.source, old.translation, old.translation_2);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS segments_au
    AFTER UPDATE OF source, translation, translation_2 ON segments BEGIN
        INSERT INTO segments_fts(segments_fts, rowid, source, translation, translation_2)
        VALUES ('delete', old.id, old.source, old.translation, old.translation_2);
        INSERT INTO segments_fts(rowid, source, translation, translation_2)
        VALUES (new.id, new.source, new.translation, new.translation_2);
    END
    """,
)

_MUTABLE_COLUMNS = (
    "start_ms",
    "end_ms",
    "source_lang",
    "source",
    "translation",
    "target_code",
    "translation_2",
    "target_code_2",
    "speaker_id",
    "speaker_label",
    "finalized_at",
    "edited_at",
    "updated_at",
)


class SubtitleLibrary:
    """Thread-safe-by-design SQLite subtitle store.

    A fresh connection is opened for each operation and closed immediately.
    The file path (not a connection) is the injectable dependency.
    """

    def __init__(
        self,
        db_path: str | os.PathLike[str] | None = None,
        *,
        enable_fts: bool = True,
        auto_open: bool = True,
    ) -> None:
        raw = default_library_path() if db_path is None else Path(os.fspath(db_path)).expanduser()
        if str(raw) == ":memory:" or str(raw).startswith("file:"):
            raise ValueError("SubtitleLibrary needs a filesystem path; use a temporary file instead of :memory:")
        self.path = raw.absolute()
        self.db_path = self.path
        self._wanted_fts = bool(enable_fts)
        self._fts_enabled = False
        self._opened = False
        self._state_lock = threading.RLock()
        self._write_lock = threading.RLock()
        if auto_open:
            self.open()

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> "SubtitleLibrary":
        """Create the parent directory if needed, initialize/migrate, and open."""

        with self._state_lock:
            if self._opened:
                return self
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA busy_timeout = 30000")
                try:
                    conn.execute("PRAGMA journal_mode = WAL")
                except sqlite3.OperationalError:
                    pass  # another opener holds the lock; the default journal still works
                conn.execute("PRAGMA synchronous = NORMAL")
                conn.execute("BEGIN IMMEDIATE")
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                if version > SCHEMA_VERSION:
                    raise UnsupportedSchemaVersion(
                        f"library schema {version} is newer than supported {SCHEMA_VERSION}"
                    )
                if version == 0:
                    self._apply_v1(conn)
                    version = 1
                # Future migrations go here: if version < 2: ...
                self._ensure_fts(conn)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            finally:
                conn.close()
            self._opened = True
            return self

    def create(self) -> "SubtitleLibrary":
        """Initialize/migrate the database if needed and return ``self``.

        Existing sessions and edits are kept; this is not a destructive reset.
        """

        return self.open()

    def close(self) -> None:
        """Mark the library closed.  No persistent connection is left open."""

        with self._state_lock:
            self._opened = False

    def __enter__(self) -> "SubtitleLibrary":
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def search_backend(self) -> str:
        return "fts5" if self._fts_enabled else "like"

    @property
    def schema_version(self) -> int:
        return SCHEMA_VERSION

    def _apply_v1(self, conn: sqlite3.Connection) -> None:
        for statement in _CREATE_BASE_SCHEMA:
            conn.execute(statement)
        now = _utc_now()
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(SCHEMA_VERSION),),
        )
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('created_at', ?) "
            "ON CONFLICT(key) DO NOTHING",
            (now,),
        )
        conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")

    @staticmethod
    def _sqlite_has_fts5() -> bool:
        probe = sqlite3.connect(":memory:")
        try:
            probe.execute("CREATE VIRTUAL TABLE probe_fts USING fts5(x)")
            return True
        except sqlite3.OperationalError:
            return False
        finally:
            probe.close()

    def _ensure_fts(self, conn: sqlite3.Connection) -> None:
        """Create/synchronize the optional FTS index inside the caller's txn."""

        existing = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='segments_fts'"
        ).fetchone()
        if not self._wanted_fts:
            # An existing index is still maintained by its triggers.  Search is
            # intentionally routed through LIKE when FTS was disabled by caller.
            self._fts_enabled = False
            return
        if not existing and not self._sqlite_has_fts5():
            self._fts_enabled = False
            return
        conn.execute("SAVEPOINT ensure_library_fts")
        try:
            conn.execute(_CREATE_FTS)
            for statement in _CREATE_FTS_TRIGGERS:
                conn.execute(statement)
            # (Re)build whenever the virtual table was just created or the
            # completion marker is missing.  This also backfills a database
            # first opened with enable_fts=False.
            ready = conn.execute(
                "SELECT value FROM meta WHERE key='fts_ready'"
            ).fetchone()
            if not existing or ready is None:
                conn.execute("INSERT INTO segments_fts(segments_fts) VALUES('rebuild')")
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES('fts_ready', '1') "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value"
                )
            # Touch the module so a binary without FTS5 is detected here.
            conn.execute("SELECT count(*) FROM segments_fts LIMIT 1").fetchone()
            conn.execute("RELEASE SAVEPOINT ensure_library_fts")
            self._fts_enabled = True
        except sqlite3.OperationalError:
            conn.execute("ROLLBACK TO SAVEPOINT ensure_library_fts")
            conn.execute("RELEASE SAVEPOINT ensure_library_fts")
            self._fts_enabled = False

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with self._state_lock:
            if not self._opened:
                raise LibraryClosedError("subtitle library is closed")
        conn = sqlite3.connect(str(self.path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 30000")
            yield conn
        finally:
            conn.close()

    # --------------------------------------------------------------- serialization
    @staticmethod
    def _segment_dict(row: sqlite3.Row | Mapping[str, Any]) -> dict[str, Any]:
        data = dict(row)
        data.pop("rank", None)  # never leak SQL helper columns as stored fields
        translations: list[dict[str, str]] = []
        if data.get("translation"):
            translations.append(
                {"target": data.get("target_code") or "", "text": data["translation"]}
            )
        if data.get("translation_2"):
            translations.append(
                {"target": data.get("target_code_2") or "", "text": data["translation_2"]}
            )
        data["translations"] = translations
        data["is_edited"] = bool(data.get("edited_at"))
        return data

    @staticmethod
    def _title_for(path: str, metadata: Mapping[str, Any]) -> str:
        title = metadata.get("title") or metadata.get("name")
        if title:
            return str(title)
        name = Path(path).name
        return name or path

    def _session_dict(self, row: Mapping[str, Any]) -> dict[str, Any]:
        data = dict(row)
        data["metadata"] = _json_mapping(data.get("metadata"))
        data["title"] = self._title_for(str(data.get("path") or ""), data["metadata"])
        return data

    # -------------------------------------------------------------------- sessions
    def start_session(
        self,
        path: str | os.PathLike[str],
        started_at: str | int | float | datetime | None = None,
        metadata: Mapping[str, Any] | str | None = None,
        **extra_metadata: Any,
    ) -> int:
        """Register a run directory + start time; return its stable session id.

        ``path`` is unique: retrying the same directory returns the same id and
        leaves its original metadata untouched.  Extra keyword metadata is
        stored as JSON in the local DB only.
        """

        session_path = _text(os.fspath(path))
        if not session_path:
            raise ValueError("session path must not be empty")
        if metadata is not None and not isinstance(metadata, Mapping):
            if isinstance(metadata, str):
                try:
                    parsed = json.loads(metadata)
                except json.JSONDecodeError as exc:
                    raise ValueError("session metadata must be a mapping or JSON object") from exc
                metadata = parsed
            else:
                raise TypeError("session metadata must be a mapping")
            if not isinstance(metadata, Mapping):
                raise ValueError("session metadata must be a mapping")
        payload: dict[str, Any] = dict(metadata or {})
        payload.update(extra_metadata)
        started = _normalize_timestamp(started_at, none_means_now=True)
        now = _utc_now()
        with self._write_lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT id FROM sessions WHERE path=?", (session_path,)
                ).fetchone()
                if existing is not None:
                    conn.commit()
                    return int(existing[0])
                cursor = conn.execute(
                    "INSERT INTO sessions(path, started_at, metadata, created_at) "
                    "VALUES(?, ?, ?, ?)",
                    (session_path, started, _json_dumps(payload), now),
                )
                session_id = int(cursor.lastrowid)
                conn.commit()
                return session_id
            except BaseException:
                conn.rollback()
                raise

    def get_session(self, session_id: int) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT s.*, "
                "(SELECT COUNT(*) FROM segments sg WHERE sg.session_id=s.id) AS segment_count, "
                "(SELECT COUNT(*) FROM segments sg WHERE sg.session_id=s.id AND sg.edited_at IS NOT NULL) AS edited_count, "
                "(SELECT MIN(start_ms) FROM segments sg WHERE sg.session_id=s.id) AS first_ms, "
                "(SELECT MAX(end_ms) FROM segments sg WHERE sg.session_id=s.id) AS last_ms "
                "FROM sessions s WHERE s.id=?",
                (int(session_id),),
            ).fetchone()
            if row is None:
                return None
            data = self._session_dict(row)
            preview = conn.execute(
                "SELECT source, translation FROM segments WHERE session_id=? "
                "ORDER BY seq ASC, id ASC LIMIT 1",
                (int(session_id),),
            ).fetchone()
            data["preview"] = _text(
                (preview["source"] if preview else "") or (preview["translation"] if preview else "")
            )
            return data

    def list_sessions(
        self, search: str | None = None, *, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Return newest-first session summaries, optionally filtered by text.

        The filter is a literal substring (wildcards are escaped) over the
        directory, start time, metadata, and any segment source/translation.
        """

        needle = _text(search)
        params: list[Any] = []
        where = ""
        if needle:
            pattern = "%" + _escape_like(needle) + "%"
            where = (
                "WHERE (s.path LIKE ? ESCAPE '!' OR s.started_at LIKE ? ESCAPE '!' "
                "OR s.metadata LIKE ? ESCAPE '!' OR EXISTS ("
                "SELECT 1 FROM segments x WHERE x.session_id=s.id AND ("
                "x.source LIKE ? ESCAPE '!' OR x.translation LIKE ? ESCAPE '!' "
                "OR x.translation_2 LIKE ? ESCAPE '!')))"
            )
            params.extend([pattern] * 6)
        sql = (
            "SELECT s.*, "
            "(SELECT COUNT(*) FROM segments sg WHERE sg.session_id=s.id) AS segment_count, "
            "(SELECT COUNT(*) FROM segments sg WHERE sg.session_id=s.id AND sg.edited_at IS NOT NULL) AS edited_count, "
            "(SELECT MIN(start_ms) FROM segments sg WHERE sg.session_id=s.id) AS first_ms, "
            "(SELECT MAX(end_ms) FROM segments sg WHERE sg.session_id=s.id) AS last_ms "
            f"FROM sessions s {where} ORDER BY s.started_at DESC, s.id DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(0, int(limit)))
        with self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                data = self._session_dict(row)
                preview = conn.execute(
                    "SELECT source, translation FROM segments WHERE session_id=? "
                    "ORDER BY seq ASC, id ASC LIMIT 1",
                    (data["id"],),
                ).fetchone()
                data["preview"] = _text(
                    (preview["source"] if preview else "") or (preview["translation"] if preview else "")
                )
                result.append(data)
            return result

    def delete_session(self, session_id: int) -> bool:
        """Delete a session and its segments (triggers update FTS)."""

        with self._write_lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute("DELETE FROM sessions WHERE id=?", (int(session_id),))
                conn.commit()
                return cursor.rowcount > 0
            except BaseException:
                conn.rollback()
                raise

    # -------------------------------------------------------------------- segments
    def record_segment(
        self,
        session_id: int,
        seq: int,
        start_ms: int | float | None = None,
        end_ms: int | float | None = None,
        lang: str = "",
        source: str = "",
        translation: Any = "",
        speaker_id: str | int | None = None,
        speaker_label: str = "",
        target: str | None = None,
        *,
        translations: Any = None,
        translation_2: str | None = None,
        target_code: str | None = None,
        target_code_2: str | None = None,
        finalized_at: Any = _UNSET,
        edited: bool = False,
        edited_at: Any = _UNSET,
    ) -> int:
        """Insert-or-retry a finalized sentence; return its stable segment id.

        Identity is ``(session_id, seq)``.  Automatic retries merge non-empty
        fields and leave existing non-empty fields/timings intact where the
        retry does not supply a replacement.  If the row has been explicitly
        edited (``edited_at`` non-NULL), ``edited=False`` is a strict no-op:
        a late automatic translation can never overwrite the edit.  Passing
        ``edited=True`` writes like a manual edit (and marks the row edited).

        Translation slots: plain ``translation`` + ``target`` (alias
        ``target_code``), optionally ``translation_2`` + ``target_code_2``;
        or ``translations`` as ``{"zh": "你好", "en": "Hello"}`` / a list of
        ``{"target": ..., "text": ...}`` mappings / tuples.  At most two.
        """

        session_id = int(session_id)
        seq = int(seq)
        if seq < 0:
            raise ValueError("seq must be non-negative")
        if target is not None and target_code is not None and _text(target) != _text(target_code):
            raise ValueError("target and target_code disagree; pass one or the same value")
        primary_target = _text(target_code if target_code is not None else target)
        incoming_source = _text(source)
        incoming_lang = _text(lang)
        incoming_speaker_id = _optional_text(speaker_id)
        incoming_speaker_label = _text(speaker_label)
        start = _milliseconds(start_ms, 0) if start_ms is not None else None
        end = _milliseconds(end_ms, 0) if end_ms is not None else None

        # Normalize the translation input.  A mapping/list in the positional
        # ``translation`` argument is accepted as a convenience.
        if translations is not None:
            entries = _coerce_translation_entries(translations, primary_target)
            primary_text = entries[0][1] if entries else ""
            primary_code = entries[0][0] if entries else ""
            alt_text = entries[1][1] if len(entries) > 1 else ""
            alt_code = entries[1][0] if len(entries) > 1 else ""
            if _text(translation):
                raise ValueError("pass either translation or translations, not both")
        elif not isinstance(translation, (str, bytes, bytearray)) and translation is not None:
            entries = _coerce_translation_entries(translation, primary_target)
            primary_text = entries[0][1] if entries else ""
            primary_code = entries[0][0] if entries else ""
            alt_text = entries[1][1] if len(entries) > 1 else ""
            alt_code = entries[1][0] if len(entries) > 1 else ""
            if translation_2 is not None or target_code_2 is not None:
                raise ValueError("do not mix translation collections with translation_2")
        else:
            primary_text = _text(translation)
            primary_code = primary_target
            alt_text = _text(translation_2) if translation_2 is not None else ""
            alt_code = _text(target_code_2) if target_code_2 is not None else ""

        now = _utc_now()
        with self._write_lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if conn.execute(
                    "SELECT 1 FROM sessions WHERE id=?", (session_id,)
                ).fetchone() is None:
                    raise KeyError(f"unknown session id {session_id}")
                row = conn.execute(
                    "SELECT * FROM segments WHERE session_id=? AND seq=?",
                    (session_id, seq),
                ).fetchone()
                if row is None:
                    finalized = _normalize_timestamp(
                        None if finalized_at is _UNSET else finalized_at
                    )
                    edited_value = (
                        _normalize_timestamp(edited_at)
                        if edited_at is not _UNSET
                        else (now if edited else None)
                    )
                    if edited and edited_at is _UNSET:
                        edited_value = now
                    start_value = start if start is not None else 0
                    end_value = end if end is not None else start_value
                    end_value = max(start_value, end_value)
                    cursor = conn.execute(
                        "INSERT INTO segments("
                        "session_id, seq, start_ms, end_ms, source_lang, source, "
                        "translation, target_code, translation_2, target_code_2, "
                        "speaker_id, speaker_label, finalized_at, edited_at, created_at, updated_at"
                        ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            session_id,
                            seq,
                            start_value,
                            end_value,
                            incoming_lang,
                            incoming_source,
                            primary_text,
                            primary_code,
                            alt_text,
                            alt_code,
                            incoming_speaker_id,
                            incoming_speaker_label,
                            finalized,
                            edited_value,
                            now,
                            now,
                        ),
                    )
                    segment_id = int(cursor.lastrowid)
                    conn.commit()
                    return segment_id

                # Existing row: automatic writes are locked out once edited.
                if row["edited_at"] is not None and not edited:
                    conn.commit()  # read-only retry; release the transaction
                    return int(row["id"])

                merged = dict(row)
                if start is not None:
                    merged["start_ms"] = start
                if end is not None:
                    merged["end_ms"] = end
                merged["end_ms"] = max(int(merged["start_ms"]), int(merged["end_ms"]))
                if incoming_lang:
                    merged["source_lang"] = incoming_lang
                if incoming_source:
                    merged["source"] = incoming_source
                if primary_text:
                    merged["translation"] = primary_text
                if primary_code:
                    merged["target_code"] = primary_code
                if alt_text:
                    merged["translation_2"] = alt_text
                if alt_code:
                    merged["target_code_2"] = alt_code
                if incoming_speaker_id is not None:
                    merged["speaker_id"] = incoming_speaker_id
                if incoming_speaker_label:
                    merged["speaker_label"] = incoming_speaker_label
                if merged.get("finalized_at") in (None, "") and finalized_at is not _UNSET:
                    merged["finalized_at"] = _normalize_timestamp(finalized_at)

                if edited:
                    merged["edited_at"] = (
                        _normalize_timestamp(edited_at)
                        if edited_at is not _UNSET
                        else now
                    )
                merged["updated_at"] = now

                changed = any(merged[column] != row[column] for column in _MUTABLE_COLUMNS)
                if not changed:
                    conn.commit()
                    return int(row["id"])
                self._update_row(conn, int(row["id"]), merged)
                conn.commit()
                return int(row["id"])
            except BaseException:
                conn.rollback()
                raise

    @staticmethod
    def _update_row(conn: sqlite3.Connection, segment_id: int, values: Mapping[str, Any]) -> None:
        assignments = ", ".join(f"{column}=?" for column in _MUTABLE_COLUMNS)
        conn.execute(
            f"UPDATE segments SET {assignments} WHERE id=?",
            [values[column] for column in _MUTABLE_COLUMNS] + [int(segment_id)],
        )

    def get_segment(self, segment_id: int) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM segments WHERE id=?", (int(segment_id),)
            ).fetchone()
            return self._segment_dict(row) if row is not None else None

    def list_segments(self, session_id: int) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM segments WHERE session_id=? ORDER BY seq ASC, id ASC",
                (int(session_id),),
            ).fetchall()
            return [self._segment_dict(row) for row in rows]

    def delete_segment(self, segment_id: int) -> bool:
        with self._write_lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute("DELETE FROM segments WHERE id=?", (int(segment_id),))
                conn.commit()
                return cursor.rowcount > 0
            except BaseException:
                conn.rollback()
                raise

    def update_segment(
        self,
        segment_id: int,
        *,
        source: Any = _UNSET,
        original: Any = _UNSET,
        lang: Any = _UNSET,
        source_lang: Any = _UNSET,
        translation: Any = _UNSET,
        target: Any = _UNSET,
        target_code: Any = _UNSET,
        translation_2: Any = _UNSET,
        target_code_2: Any = _UNSET,
        translations: Any = _UNSET,
        speaker_id: Any = _UNSET,
        speaker_label: Any = _UNSET,
        edited: bool = True,
        edited_at: Any = _UNSET,
        finalized_at: Any = _UNSET,
    ) -> bool:
        """Patch supplied fields; return whether an existing row was updated.

        Explicit edits default to ``edited=True``: the row is marked edited
        immediately.  Pass ``edited=False`` for late automatic updates; those
        return False and change nothing when the row already has ``edited_at``.
        Explicit empty strings clear editable text/speaker fields.
        """

        src = _resolve_alias("source", source, "original", original)
        language = _resolve_alias("lang", lang, "source_lang", source_lang)
        primary_target = _resolve_alias("target", target, "target_code", target_code)
        with self._write_lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM segments WHERE id=?", (int(segment_id),)
                ).fetchone()
                if row is None:
                    conn.rollback()
                    return False
                if not edited and row["edited_at"] is not None:
                    conn.rollback()
                    return False
                now = _utc_now()
                merged = dict(row)

                if src is not _UNSET:
                    merged["source"] = _text(src)
                if language is not _UNSET:
                    merged["source_lang"] = _text(language)

                target_was_supplied = primary_target is not _UNSET
                if translations is not _UNSET:
                    entries = _coerce_translation_entries(
                        translations, primary_target if primary_target is not _UNSET else ""
                    )
                    if entries:
                        merged["target_code"], merged["translation"] = entries[0]
                    else:
                        merged["target_code"], merged["translation"] = "", ""
                    if len(entries) > 1:
                        merged["target_code_2"], merged["translation_2"] = entries[1]
                    else:
                        merged["target_code_2"], merged["translation_2"] = "", ""
                else:
                    if translation is not _UNSET:
                        if not isinstance(translation, (str, bytes, bytearray)) and translation is not None:
                            entries = _coerce_translation_entries(translation)
                            if entries:
                                merged["target_code"], merged["translation"] = entries[0]
                            else:
                                merged["target_code"], merged["translation"] = "", ""
                            if len(entries) > 1:
                                merged["target_code_2"], merged["translation_2"] = entries[1]
                            else:
                                merged["target_code_2"], merged["translation_2"] = "", ""
                            if target_was_supplied or translation_2 is not _UNSET or target_code_2 is not _UNSET:
                                raise ValueError("do not mix translation collections with separate slots")
                            # Slots were both assigned above; skip the plain path.
                            translation = _UNSET
                            primary_target = _UNSET
                        else:
                            new_text = _text(translation)
                            merged["translation"] = new_text
                            if not target_was_supplied and not new_text:
                                # Clearing the primary text also clears a stale code.
                                merged["target_code"] = ""
                    if translation_2 is not _UNSET:
                        new_alt = _text(translation_2)
                        merged["translation_2"] = new_alt
                        if target_code_2 is _UNSET and not new_alt:
                            merged["target_code_2"] = ""
                    if primary_target is not _UNSET:
                        merged["target_code"] = _text(primary_target)
                    if target_code_2 is not _UNSET:
                        merged["target_code_2"] = _text(target_code_2)

                if speaker_id is not _UNSET:
                    merged["speaker_id"] = _optional_text(speaker_id)
                if speaker_label is not _UNSET:
                    merged["speaker_label"] = _text(speaker_label)
                if finalized_at is not _UNSET:
                    merged["finalized_at"] = _normalize_timestamp(finalized_at)

                if edited:
                    merged["edited_at"] = (
                        _normalize_timestamp(edited_at)
                        if edited_at is not _UNSET
                        else now
                    )
                merged["updated_at"] = now
                if not edited and not any(
                    merged[column] != row[column] for column in _MUTABLE_COLUMNS
                ):
                    conn.commit()
                    return True
                self._update_row(conn, int(row["id"]), merged)
                conn.commit()
                return True
            except BaseException:
                conn.rollback()
                raise

    def update_translation(
        self,
        segment_id: int,
        translation: Any = _UNSET,
        target: Any = _UNSET,
        *,
        edited: bool = True,
        target_code: Any = _UNSET,
        translation_2: Any = _UNSET,
        target_code_2: Any = _UNSET,
        translations: Any = _UNSET,
        edited_at: Any = _UNSET,
    ) -> bool:
        """Update a translation (manual by default); useful for late MT too."""

        return self.update_segment(
            segment_id,
            translation=translation,
            target=target,
            target_code=target_code,
            translation_2=translation_2,
            target_code_2=target_code_2,
            translations=translations,
            edited=edited,
            edited_at=edited_at,
        )

    def update_original(
        self,
        segment_id: int,
        source: Any = _UNSET,
        *,
        original: Any = _UNSET,
        lang: Any = _UNSET,
        source_lang: Any = _UNSET,
        edited: bool = True,
        edited_at: Any = _UNSET,
    ) -> bool:
        """Correct recognized source text (and optionally its language code)."""

        return self.update_segment(
            segment_id,
            source=source,
            original=original,
            lang=lang,
            source_lang=source_lang,
            edited=edited,
            edited_at=edited_at,
        )

    def update_speaker(
        self,
        segment_id: int,
        *,
        speaker_id: Any = _UNSET,
        speaker_label: Any = _UNSET,
        edited: bool = True,
        edited_at: Any = _UNSET,
    ) -> bool:
        """Change a single segment's speaker id/label."""

        return self.update_segment(
            segment_id,
            speaker_id=speaker_id,
            speaker_label=speaker_label,
            edited=edited,
            edited_at=edited_at,
        )

    def rename_speaker(
        self,
        old_label: str,
        new_label: str,
        session_id: int | None = None,
        *,
        edited: bool = True,
    ) -> int:
        """Rename an exact speaker label in one session, or all when None.

        Returns the number of segments changed.  Manual renames mark changed
        segments edited.  ``edited=False`` is an automatic rename and skips
        rows already protected by an edit.
        """

        old = _text(old_label)
        if not old:
            raise ValueError("old_label must not be empty")
        new = _text(new_label)
        if old == new:
            return 0
        now = _utc_now()
        clauses = ["speaker_label=?"]
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id=?")
            params.append(int(session_id))
        if not edited:
            clauses.append("edited_at IS NULL")
        where = " AND ".join(clauses)
        sql = (
            "UPDATE segments SET speaker_label=?, updated_at=?, edited_at=? WHERE " + where
        ) if edited else (
            "UPDATE segments SET speaker_label=?, updated_at=? WHERE " + where
        )
        arguments: list[Any] = [new, now] + ([now] if edited else []) + [old] + params
        with self._write_lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(sql, arguments)
                conn.commit()
                return int(cursor.rowcount)
            except BaseException:
                conn.rollback()
                raise

    def list_speakers(self, session_id: int | None = None) -> list[dict[str, Any]]:
        """Return distinct non-empty speaker labels with counts, for pickers."""

        sql = (
            "SELECT speaker_label AS label, COUNT(*) AS count, MAX(speaker_id) AS speaker_id "
            "FROM segments WHERE speaker_label<>''"
        )
        params: list[Any] = []
        if session_id is not None:
            sql += " AND session_id=?"
            params.append(int(session_id))
        sql += " GROUP BY speaker_label ORDER BY speaker_label"
        with self._connection() as conn:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]

    # ---------------------------------------------------------------------- context
    def segment_context(
        self, segment_id: int, before: int = 2, after: int = 2
    ) -> dict[str, Any]:
        """Return ``{current, before, after, segments}`` around a segment.

        Lists are chronological by seq; ``segments`` includes current in the
        middle.  Missing ids yield current=None and empty lists.
        """

        before = max(0, int(before))
        after = max(0, int(after))
        with self._connection() as conn:
            current_row = conn.execute(
                "SELECT * FROM segments WHERE id=?", (int(segment_id),)
            ).fetchone()
            if current_row is None:
                return {"current": None, "before": [], "after": [], "segments": []}
            current = self._segment_dict(current_row)
            previous: list[dict[str, Any]] = []
            following: list[dict[str, Any]] = []
            if before:
                rows = conn.execute(
                    "SELECT * FROM segments WHERE session_id=? AND seq<? "
                    "ORDER BY seq DESC, id DESC LIMIT ?",
                    (current["session_id"], current["seq"], before),
                ).fetchall()
                previous = [self._segment_dict(row) for row in reversed(rows)]
            if after:
                rows = conn.execute(
                    "SELECT * FROM segments WHERE session_id=? AND seq>? "
                    "ORDER BY seq ASC, id ASC LIMIT ?",
                    (current["session_id"], current["seq"], after),
                ).fetchall()
                following = [self._segment_dict(row) for row in rows]
            return {
                "current": current,
                "before": previous,
                "after": following,
                "segments": previous + [current] + following,
            }

    # ----------------------------------------------------------------------- search
    @staticmethod
    def _snippet(row: Mapping[str, Any], query: str, width: int = 92) -> str:
        needle = query.strip().lower()
        for field in ("source", "translation", "translation_2"):
            original = row.get(field) or ""
            flat = re.sub(r"\s+", " ", original).strip()
            if not flat:
                continue
            index = flat.lower().find(needle)
            if index < 0:
                continue
            side = max(12, width // 3)
            start = max(0, index - side)
            end = min(len(flat), index + len(needle) + width - side)
            prefix = "…" if start > 0 else ""
            suffix = "…" if end < len(flat) else ""
            return prefix + flat[start:end] + suffix
        for field in ("source", "translation", "translation_2"):
            flat = re.sub(r"\s+", " ", row.get(field) or "").strip()
            if flat:
                return flat[:width] + ("…" if len(flat) > width else "")
        return ""

    @staticmethod
    def _literal_score(row: Mapping[str, Any], query: str) -> float:
        needle = query.strip().lower()
        terms = [token.lower() for token in _TOKEN_RE.findall(needle)]
        total = 0.0
        for field, weight in (("source", 5.0), ("translation", 2.6), ("translation_2", 1.8)):
            haystack = (row.get(field) or "").lower()
            if not haystack:
                continue
            position = haystack.find(needle)
            if position >= 0:
                total += weight * 6.0
                if position == 0:
                    total += weight * 2.0
                if len(haystack) == len(needle):
                    total += weight * 4.0
                if position == 0 or not haystack[position - 1].isalnum():
                    total += weight * 1.25
            elif len(terms) > 1 and all(term in haystack for term in terms):
                total += weight * 2.0
        return total

    def search(
        self,
        query: str | None,
        session_id: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Search original + both translations; best match first.

        User input is treated as literal text, never as FTS syntax.  CJK
        (including 1-2 character substrings), short and punctuated queries
        use an escaped LIKE prefilter.  Other Latin/alphanumeric queries use
        weighted FTS5 bm25 (source 5.0, primary translation 2.6, secondary
        1.8) plus literal substring scoring.  Every result includes the full
        segment fields, session metadata, ``score`` (higher is better),
        ``snippet`` and ``matched_via``.
        """

        q = _text(query)
        try:
            wanted = int(limit)
        except (TypeError, ValueError):
            return []
        if not q or wanted <= 0:
            return []
        wanted = min(wanted, 1000)
        candidate_limit = min(max(wanted * 8, 200), 2000)
        scope = int(session_id) if session_id is not None else None
        pattern = "%" + _escape_like(q) + "%"
        rows_by_id: dict[int, sqlite3.Row] = {}
        fts_scores: dict[int, float] = {}
        like_ids: set[int] = set()

        with self._connection() as conn:
            fquery = _fts_query(q) if self._fts_enabled else None
            if fquery:
                try:
                    params: list[Any] = [fquery]
                    scope_sql = ""
                    if scope is not None:
                        scope_sql = " AND s.session_id=?"
                        params.append(scope)
                    params.append(candidate_limit)
                    fetched = conn.execute(
                        "SELECT s.*, bm25(segments_fts, 5.0, 2.6, 1.8) AS _library_rank "
                        "FROM segments_fts JOIN segments s ON s.id=segments_fts.rowid "
                        "WHERE segments_fts MATCH ?" + scope_sql +
                        " ORDER BY _library_rank ASC, s.id DESC LIMIT ?",
                        params,
                    ).fetchall()
                    for row in fetched:
                        rows_by_id[int(row["id"])] = row
                        rank = row["_library_rank"]
                        fts_scores[int(row["id"])] = max(0.0, -float(rank if rank is not None else 0.0))
                except sqlite3.OperationalError:
                    # The database may have moved to a SQLite binary without
                    # FTS5, or its virtual table may be unavailable.  LIKE
                    # still gives a fully functional search.
                    with self._state_lock:
                        self._fts_enabled = False

            like_params: list[Any] = [pattern, pattern, pattern]
            like_scope = ""
            if scope is not None:
                like_scope = " AND s.session_id=?"
                like_params.append(scope)
            like_params.append(candidate_limit)
            like_rows = conn.execute(
                "SELECT s.* FROM segments s WHERE ("
                "s.source LIKE ? ESCAPE '!' OR s.translation LIKE ? ESCAPE '!' "
                "OR s.translation_2 LIKE ? ESCAPE '!')" + like_scope +
                " ORDER BY s.id DESC LIMIT ?",
                like_params,
            ).fetchall()
            for row in like_rows:
                rid = int(row["id"])
                like_ids.add(rid)
                rows_by_id.setdefault(rid, row)

        if not rows_by_id:
            return []
        scored: list[dict[str, Any]] = []
        for rid, base in rows_by_id.items():
            data = self._segment_dict(base)
            score = self._literal_score(data, q) + fts_scores.get(rid, 0.0)
            if rid in fts_scores and rid in like_ids:
                via = "fts5+like"
            elif rid in fts_scores:
                via = "fts5"
            else:
                via = "like"
            data["score"] = round(score, 6)
            data["snippet"] = self._snippet(data, q)
            data["matched_via"] = via
            scored.append(data)
        scored.sort(key=lambda item: (-item["score"], -int(item["session_id"]), int(item["seq"]), int(item["id"])))
        return scored[:wanted]


# Convenience constructors for callers that prefer functional lifecycles.
def create_library(
    db_path: str | os.PathLike[str] | None = None, *, enable_fts: bool = True
) -> SubtitleLibrary:
    return SubtitleLibrary(db_path, enable_fts=enable_fts).open()


def open_library(
    db_path: str | os.PathLike[str] | None = None, *, enable_fts: bool = True
) -> SubtitleLibrary:
    return SubtitleLibrary(db_path, enable_fts=enable_fts).open()


def export_session(*args: Any, **kwargs: Any) -> str:
    """Lazy wrapper for :func:`library_export.export_session`."""

    from library_export import export_session as _export

    return _export(*args, **kwargs)


__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_DB_FILENAME",
    "SCHEMA_VERSION",
    "LibraryError",
    "LibraryClosedError",
    "UnsupportedSchemaVersion",
    "SubtitleLibrary",
    "default_library_path",
    "create_library",
    "open_library",
    "export_session",
]
