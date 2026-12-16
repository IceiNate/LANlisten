"""Export a stored LANlisten subtitle session as SRT, WebVTT, TXT or Markdown.

Pure standard library.  No Tk or network dependency, so exports can run from
tests, a CLI, the tray menu, or the library window.  Exporting never changes
the database or edits.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any


FORMATS = ("srt", "vtt", "txt", "markdown")
MODES = ("both", "original", "translation")


def _format_millis(ms: int | float, *, separator: str = ",") -> str:
    total = max(0, int(round(float(ms))))
    hours, rem = divmod(total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{millis:03d}"


def timestamp_srt(ms: int | float) -> str:
    return _format_millis(ms, separator=",")


def timestamp_vtt(ms: int | float) -> str:
    return _format_millis(ms, separator=".")


def _clean_text(value: Any) -> str:
    """Keep all visible text/line breaks; normalize only surrounding newlines."""

    return str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def _speaker(segment: dict[str, Any]) -> str:
    return str(segment.get("speaker_label") or segment.get("speaker_id") or "").strip()


def _translations(segment: dict[str, Any]) -> list[str]:
    texts: list[str] = []
    primary = _clean_text(segment.get("translation"))
    if primary:
        texts.append(primary)
    secondary = _clean_text(segment.get("translation_2"))
    if secondary:
        texts.append(secondary)
    return texts


def _lines_for(segment: dict[str, Any], mode: str, include_speaker: bool) -> list[str]:
    original = _clean_text(segment.get("source"))
    translations = _translations(segment)
    speaker = _speaker(segment)
    lines: list[str] = []
    if include_speaker and speaker:
        lines.append(speaker)
    if mode == "original":
        if original:
            lines.append(original)
    elif mode == "translation":
        lines.extend(translations)
    else:
        if original:
            lines.append(original)
        lines.extend(translations)
    if not lines:
        # An empty but timed segment is still represented in cue exports.
        lines.append("")
    elif not lines[-1]:
        lines.append("")
    return lines


def _cue_end(segment: dict[str, Any], next_segment: dict[str, Any] | None) -> int:
    start = max(0, int(segment.get("start_ms") or 0))
    end = max(start, int(segment.get("end_ms") or start))
    if end == start:
        # Untimed/final-only records: give empty cues a tiny non-zero extent.
        if next_segment is not None and int(next_segment.get("start_ms") or 0) > start:
            return int(next_segment.get("start_ms"))
        return start + 1
    return end


def format_session(
    segments: list[dict[str, Any]],
    fmt: str = "srt",
    *,
    mode: str = "both",
    include_speaker: bool = True,
    title: str = "",
) -> str:
    """Serialize already-loaded segments (ordered by seq), without DB access."""

    fmt = fmt.lower().strip()
    if fmt == "md":
        fmt = "markdown"
    if fmt not in FORMATS:
        raise ValueError(f"unsupported export format {fmt!r}; choose {', '.join(FORMATS)}")
    if mode not in MODES:
        raise ValueError(f"unsupported export mode {mode!r}; choose {', '.join(MODES)}")
    ordered = sorted(segments, key=lambda item: (int(item.get("seq") or 0), int(item.get("id") or 0)))

    if fmt in ("srt", "vtt"):
        blocks: list[str] = []
        if fmt == "vtt":
            blocks.append("WEBVTT")
            if title.strip():
                blocks.append("NOTE " + " ".join(title.splitlines()))
        for index, segment in enumerate(ordered):
            following = ordered[index + 1] if index + 1 < len(ordered) else None
            start = max(0, int(segment.get("start_ms") or 0))
            end = _cue_end(segment, following)
            stamp = timestamp_vtt if fmt == "vtt" else timestamp_srt
            lines = _lines_for(segment, mode, include_speaker)
            if fmt == "vtt":
                # Sequence numbers are unnecessary in VTT; cues separated by a
                # blank line are valid.  Arrow entity avoids a literal -->.
                blocks.append(f"{stamp(start)} --\u003e {stamp(end)}\n" + "\n".join(lines))
            else:
                blocks.append(f"{index + 1}\n{stamp(start)} --> {stamp(end)}\n" + "\n".join(lines))
        return "\n\n".join(blocks) + ("\n" if blocks else "")

    if fmt == "txt":
        if not ordered:
            return ""
        blocks = []
        for segment in ordered:
            start = max(0, int(segment.get("start_ms") or 0))
            end = max(start, int(segment.get("end_ms") or start))
            header = f"[{timestamp_vtt(start)} --> {timestamp_vtt(end)}]"
            speaker = _speaker(segment)
            if include_speaker and speaker:
                header += f" {speaker}"
            blocks.append(header + "\n" + "\n".join(_lines_for(segment, mode, False)))
        text = "\n\n".join(blocks)
        if title.strip():
            text = title.strip() + "\n\n" + text
        return text + ("\n" if text else "")

    # Markdown table: readable in any text editor and safe for CJK punctuation.
    def cell(value: str) -> str:
        return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")

    rows = ["| # | 时间 / Time | 说话人 / Speaker | 原文 / Original | 译文 / Translation |",
            "|---:|---|---|---|---|"]
    for segment in ordered:
        start = max(0, int(segment.get("start_ms") or 0))
        end = max(start, int(segment.get("end_ms") or start))
        original = _clean_text(segment.get("source"))
        translation = "\n".join(_translations(segment))
        if mode == "original":
            translation = ""
        elif mode == "translation":
            original = ""
        speaker = _speaker(segment) if include_speaker else ""
        rows.append(
            f"| {int(segment.get('seq') or 0)} | {timestamp_vtt(start)} -- {timestamp_vtt(end)} "
            f"| {cell(speaker)} | {cell(original)} | {cell(translation)} |"
        )
    heading = title.strip() or "Subtitle Library"
    return f"# {heading}\n\n" + "\n".join(rows) + "\n"


def export_session(
    library: Any,
    session_id: int,
    fmt: str = "srt",
    output_path: str | os.PathLike[str] | None = None,
    *,
    mode: str = "both",
    include_speaker: bool = True,
    path: str | os.PathLike[str] | None = None,
) -> str:
    """Export one session and return the serialized text.

    ``library`` is a :class:`subtitle_library.SubtitleLibrary` (or anything
    exposing the same ``list_segments`` / ``get_session`` methods).
    ``output_path`` (alias ``path``) writes UTF-8; a parent directory is
    created.  Without a path nothing is written and only the text is returned.
    """

    if output_path is not None and path is not None:
        target = Path(os.fspath(output_path))
        if target != Path(os.fspath(path)):
            raise ValueError("output_path and path disagree")
    chosen = output_path if output_path is not None else path
    fmt_normalized = "markdown" if str(fmt).lower().strip() == "md" else str(fmt).lower().strip()
    if fmt_normalized not in FORMATS:
        raise ValueError(f"unsupported export format {fmt!r}; choose {', '.join(FORMATS)}")
    session = library.get_session(int(session_id))
    if session is None:
        raise KeyError(f"unknown session id {session_id}")
    segments = library.list_segments(int(session_id))
    text = format_session(
        segments,
        fmt_normalized,
        mode=mode,
        include_speaker=include_speaker,
        title=str(session.get("title") or ""),
    )
    if chosen is not None:
        destination = Path(os.fspath(chosen))
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Write to a sibling temporary file and replace, so an interrupted
        # export cannot leave a truncated subtitle file at the chosen path.
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, destination)
    return text


def export_markdown(*args: Any, **kwargs: Any) -> str:
    return export_session(*args, fmt="markdown", **kwargs)


__all__ = [
    "FORMATS",
    "MODES",
    "timestamp_srt",
    "timestamp_vtt",
    "format_session",
    "export_session",
    "export_markdown",
]
