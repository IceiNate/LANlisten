"""Live full-text views of the current session.

Two files are regenerated every time a sentence is finished:

``transcript.md``
    Plain Markdown, one block per sentence. Meant for reading later, pasting
    into an editor, or feeding to an LLM.

``live.html``
    The same content rendered with a dark theme and a ``<meta refresh>``, so a
    normal browser keeps reloading it and the text grows while you watch. A
    browser cannot render Markdown by itself, which is why this sidecar exists.

Both are cheap to rewrite: a session is a few hundred lines at most.
"""

import html
import time
from pathlib import Path


_STYLE = """
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 32px 40px 40vh;
    background: #14161a; color: #e8ebf0;
    font: 16px/1.66 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
  }
  header {
    position: sticky; top: 0; z-index: 2;
    margin: -32px -40px 24px; padding: 14px 40px;
    background: #14161aee; border-bottom: 1px solid #262a31;
    backdrop-filter: blur(6px);
    font-size: 13px; color: #98a2b3; letter-spacing: .3px;
  }
  header b { color: #e8ebf0; font-weight: 600; }
  .turn { margin: 0 0 22px; }
  .meta { font-size: 12px; color: #7d8794; font-variant-numeric: tabular-nums; }
  .src { margin: 4px 0 0; color: #f2f5fa; }
  .dst { margin: 2px 0 0; color: #8fb6ff; }
  .empty { color: #5d6672; }
"""


def _hms(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


class LiveView:
    """Accumulates finished sentences and keeps ``transcript.md`` / ``live.html`` fresh."""

    def __init__(self, folder: Path, lang_label: str = ""):
        self.folder = Path(folder)
        self.started = time.time()
        self.turns: list[tuple[float, str, str, str]] = []
        self.title = "LANlisten 字幕全文"
        self.lang_label = lang_label
        self._dirty = False

    # ---- data ----

    def add(self, lang: str, src: str, dst: str, t: float | None = None) -> None:
        self.turns.append((time.time() if t is None else t, lang or "", src.strip(), (dst or "").strip()))
        self._dirty = True

    def clear(self) -> None:
        self.turns.clear()
        self._dirty = True

    @property
    def count(self) -> int:
        return len(self.turns)

    # ---- render ----

    def _markdown(self) -> str:
        head = [
            f"# {self.title}",
            "",
            f"- 开始：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.started))}",
            f"- 句数：{len(self.turns)}",
            "",
        ]
        body: list[str] = []
        for t, lang, src, dst in self.turns:
            tag = f" ({lang})" if lang else ""
            # Export mode may drop one side: source is primary, translation only a quote line
            primary, secondary = (src, dst) if src else (dst, "")
            if not primary:
                continue
            body.append(f"**[{_hms(t)}]**{tag} {primary}")
            if secondary:
                body.append(f"> {secondary}")
            body.append("")
        return "\n".join(head + body) + "\n"

    def _html(self) -> str:
        esc = html.escape
        rows: list[str] = []
        for t, lang, src, dst in self.turns:
            tag = f" · {esc(lang)}" if lang else ""
            primary, secondary = (src, dst) if src else (dst, "")
            if not primary:
                continue
            blocks = [
                f'<div class="turn"><div class="meta">{_hms(t)}{tag}</div>',
                f'<p class="src">{esc(primary)}</p>',
            ]
            if secondary:
                blocks.append(f'<p class="dst">{esc(secondary)}</p>')
            blocks.append("</div>")
            rows.append("".join(blocks))
        if not rows:
            rows.append('<p class="empty">等待第一句…</p>')
        return (
            "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
            '<meta http-equiv="refresh" content="2">'
            "<title>" + esc(self.title) + "</title>"
            f"<style>{_STYLE}</style></head><body>"
            f'<header><b>{esc(self.title)}</b> · {len(self.turns)} 句 · '
            f"{time.strftime('%H:%M:%S')} 刷新</header>"
            + "".join(rows)
            + "<script>window.scrollTo(0, document.body.scrollHeight);</script>"
            "</body></html>"
        )

    # ---- io ----

    def write(self) -> None:
        """Rewrite both files. Never raises — a failed write must not stop subtitles."""
        self._dirty = False
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "transcript.md").write_text(self._markdown(), encoding="utf-8")
            (self.folder / "live.html").write_text(self._html(), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            print(f"[liveview] 写入失败: {e}", flush=True)

    def ensure(self) -> Path:
        """Create the files once, before the first sentence, so they can be opened early."""
        if self._dirty or not (self.folder / "live.html").exists():
            self.write()
        return self.folder / "live.html"
