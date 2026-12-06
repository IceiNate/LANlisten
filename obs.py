"""OBS 干净字幕源：绑在 127.0.0.1 上的一页实时字幕。

OBS 的「浏览器源」只认 URL，而 ``live.html`` 是给人在浏览器里读的（深色主题、
时间戳、历史）。这里给直播用的一页：透明背景、没有任何控件、只画当前这一句。

    http://127.0.0.1:8765/?show=partial&lang=both

``show``
    ``partial``（默认）当前句：有草稿就画草稿，没有就画上一句定稿；
    ``final`` 只画定稿。
``lang``
    ``orig`` 只画原文，``trans`` 只画译文，``both``（默认）两行都画。

推送走 SSE（``/events``），有更新立刻刷新，没有更新就挂着不占 CPU；
EventSource 断线会自动重连，所以不用 ``meta refresh``。

服务只监听回环地址，不暴露到局域网。
"""
from __future__ import annotations

import html
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

__all__ = ["ObsState", "ObsServer", "page"]

SHOWS = ("partial", "final")
LANGS = ("orig", "trans", "both")


# --------------------------------------------------------------------------- state
class ObsState:
    """最新一句定稿 + 当前草稿，线程安全；没有更新时读者在条件变量上睡觉。"""

    def __init__(self):
        self._cv = threading.Condition()
        self.final = ("", "")
        self.partial = ("", "")
        self.seq = 0
        self.started = time.time()

    def push(self, kind: str, src: str, dst: str = "") -> None:
        src = (src or "").strip()
        dst = (dst or "").strip()
        with self._cv:
            if kind == "final":
                self.final = (src, dst)
                self.partial = ("", "")
            else:
                self.partial = (src, dst)
            self.seq += 1
            self._cv.notify_all()

    def clear(self) -> None:
        with self._cv:
            self.final = ("", "")
            self.partial = ("", "")
            self.seq += 1
            self._cv.notify_all()

    def snapshot(self) -> dict:
        with self._cv:
            return self._snap()

    def _snap(self) -> dict:
        return {
            "seq": self.seq,
            "final": list(self.final),
            "partial": list(self.partial),
        }

    def wake(self) -> None:
        """Wake every waiter without changing the state (used when the server stops)."""
        with self._cv:
            self._cv.notify_all()

    def wait(self, seq: int, timeout: float = 20.0) -> dict:
        """Block until ``seq`` changes (or timeout) and return the current state."""
        with self._cv:
            if self.seq == seq:
                self._cv.wait(timeout)
            return self._snap()


# --------------------------------------------------------------------------- page
_STYLE = """
  html, body { margin: 0; padding: 0; background: transparent; }
  body {
    font-family: "Microsoft YaHei", "Segoe UI", system-ui, sans-serif;
    text-align: center; color: #fff; overflow: hidden;
  }
  /* OBS 里通常把浏览器源拉成整屏，所以文字贴着底部，留一点安全边距 */
  #wrap {
    position: fixed; left: 0; right: 0; bottom: 6vh;
    padding: 0 4vw; display: flex; flex-direction: column;
    align-items: center; gap: .28em;
  }
  .line {
    max-width: 92vw; padding: .10em .42em; border-radius: .18em;
    line-height: 1.28; white-space: pre-wrap; word-break: break-word;
    text-shadow: 0 2px 6px rgba(0,0,0,.85), 0 0 2px rgba(0,0,0,.95);
  }
  #orig { font-weight: 600; }
  #trans { font-weight: 500; opacity: .96; }
  .hidden { display: none !important; }
  .empty #wrap { opacity: 0; }
"""

_BODY = """<div id="wrap">
  <div id="orig" class="line"></div>
  <div id="trans" class="line"></div>
</div>
<script>
(function () {
  var q = new URLSearchParams(location.search);
  var d = document.body.dataset;
  var show = q.get("show") || d.show || "partial";
  show = show === "final" ? "final" : "partial";
  var lang = q.get("lang") || d.lang || "both";
  if (["orig", "trans", "both"].indexOf(lang) < 0) lang = "both";
  var size = parseInt(q.get("size") || d.size || "0", 10);
  var bg = q.get("bg");                       // 可选：给预览用，OBS 里不要传
  if (size >= 10 && size <= 200) {
    document.getElementById("orig").style.fontSize = size + "px";
    document.getElementById("trans").style.fontSize = Math.round(size * 0.82) + "px";
  } else {
    document.getElementById("orig").style.fontSize = "34px";
    document.getElementById("trans").style.fontSize = "28px";
  }
  if (bg) { document.body.style.background = bg; }

  var o = document.getElementById("orig");
  var t = document.getElementById("trans");

  function pick(st) {
    var pair = show === "final" ? st.final : (st.partial[0] || st.partial[1] ? st.partial : st.final);
    return { src: pair[0] || "", dst: pair[1] || "" };
  }

  function paint(st) {
    var p = pick(st || {final: ["", ""], partial: ["", ""]});
    var src = lang === "trans" ? "" : p.src;
    var dst = lang === "orig" ? "" : p.dst;
    o.textContent = src;
    t.textContent = dst;
    o.classList.toggle("hidden", !src);
    t.classList.toggle("hidden", !dst);
    document.body.classList.toggle("empty", !src && !dst);
  }

  if (!window.EventSource) { paint(null); return; }
  var es = new EventSource("/events");
  es.onmessage = function (ev) {
    try { paint(JSON.parse(ev.data)); } catch (e) { /* 半截报文，等下一次 */ }
  };
  fetch("/state").then(function (r) { return r.json(); }).then(paint).catch(function () {});
})();
</script>"""


def page(show: str = "partial", lang: str = "both", size: int = 0, bg: str = "") -> str:
    """The one page OBS points at; query handling lives in the script so a static
    snapshot of this markup is still correct when SSE is unavailable."""
    show = show if show in SHOWS else "partial"
    lang = lang if lang in LANGS else "both"
    # Defaults ride on <body> so the page is also correct when opened without a query;
    # the script only overrides them when the URL says so.
    attrs = (f' data-show="{html.escape(show)}" data-lang="{html.escape(lang)}"'
             + (f' data-size="{int(size)}"' if size else ""))
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="color-scheme" content="dark"><title>LANlisten 字幕</title>'
        f"<style>{_STYLE}</style></head><body class=\"empty\"{attrs}>"
        f"{_BODY}</body></html>"
    )


# --------------------------------------------------------------------------- server
class _Handler(BaseHTTPRequestHandler):
    server_version = "LANlistenOBS/1.0"
    protocol_version = "HTTP/1.1"

    # 安静：每个请求都往 stderr 打一行会在 OBS 里刷屏
    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path)
        qs = parse_qs(path.query or "")
        state: ObsState = self.server.state  # type: ignore[attr-defined]

        if path.path in ("/", "/index.html"):
            show = (qs.get("show") or ["partial"])[0]
            lang = (qs.get("lang") or ["both"])[0]
            try:
                size = int((qs.get("size") or ["0"])[0])
            except ValueError:
                size = 0
            bg = (qs.get("bg") or [""])[0]
            body = page(show, lang, size, bg).encode("utf-8")
            return self._send(200, body, "text/html; charset=utf-8")

        if path.path == "/state":
            body = json.dumps(state.snapshot(), ensure_ascii=False).encode("utf-8")
            return self._send(200, body, "application/json; charset=utf-8")

        if path.path == "/health":
            return self._send(200, b"ok", "text/plain; charset=utf-8")

        if path.path == "/events":
            return self._stream(state)

        self._send(404, "not found".encode("utf-8"), "text/plain; charset=utf-8")

    def _chunk(self, data: bytes):
        if not data:
            return
        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")

    def _stream(self, state: ObsState):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        seq = -1
        try:
            self._chunk(b"retry: 1000\n\n")
            self.wfile.flush()
            while not self.server.stopping.is_set():  # type: ignore[attr-defined]
                snap = state.wait(seq, timeout=15.0)
                if snap["seq"] == seq:
                    self._chunk(b": ping\n\n")        # 心跳，别让代理掐连接
                else:
                    seq = snap["seq"]
                    data = json.dumps(snap, ensure_ascii=False)
                    self._chunk(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return                                     # OBS 关页面 / 切场景
        finally:
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except Exception:  # noqa: BLE001
                pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # Windows maps SO_REUSEADDR to "anyone may rebind this port", which would let a
    # second instance silently steal the live one's page. Fail loudly and slide instead.
    allow_reuse_address = False


class ObsServer:
    """Owns the loopback HTTP server; ``url()`` is what the tray copies."""

    def __init__(self, state: ObsState | None = None, port: int = 8765,
                 host: str = "127.0.0.1", tries: int = 12):
        self.state = state or ObsState()
        self.host = host
        self.want_port = int(port or 8765)
        self.tries = max(1, int(tries))
        self.port = 0
        self._httpd: _Server | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # ---- lifecycle ----
    def start(self) -> bool:
        """Bind the first free port in ``want_port``..``want_port+tries``; False if all busy."""
        with self._lock:
            if self._httpd is not None:
                return True
            last = None
            for off in range(self.tries):
                p = self.want_port + off
                if not (1024 <= p <= 65535):
                    continue
                try:
                    httpd = _Server((self.host, p), _Handler)
                except OSError as e:      # 端口被占（常见：上一个实例还没退干净）
                    last = e
                    continue
                httpd.state = self.state          # type: ignore[attr-defined]
                httpd.stopping = threading.Event()  # type: ignore[attr-defined]
                self._httpd = httpd
                self.port = p
                self._thread = threading.Thread(target=httpd.serve_forever,
                                                name="obs-http", daemon=True)
                self._thread.start()
                print(f"[obs] 字幕源已就绪 http://{self.host}:{p}/?show=partial&lang=both",
                      flush=True)
                return True
            print(f"[obs] 端口 {self.want_port} 起 {self.tries} 个都不可用: {last}", flush=True)
            return False

    def stop(self) -> None:
        with self._lock:
            httpd, thread = self._httpd, self._thread
            self._httpd, self._thread = None, None
        if httpd is None:
            return
        try:
            httpd.stopping.set()          # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        try:
            self.state.wake()             # SSE threads would otherwise sleep out the heartbeat
        except Exception:  # noqa: BLE001
            pass
        try:
            httpd.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            httpd.server_close()
        except Exception:  # noqa: BLE001
            pass
        if thread is not None:
            thread.join(timeout=2.0)

    def restart(self, port: int | None = None) -> bool:
        self.stop()
        if port is not None:
            self.want_port = int(port)
        self.port = 0
        return self.start()

    @property
    def running(self) -> bool:
        return self._httpd is not None

    # ---- urls ----
    def url(self, show: str = "partial", lang: str = "both") -> str:
        show = show if show in SHOWS else "partial"
        lang = lang if lang in LANGS else "both"
        port = self.port or self.want_port
        return f"http://{self.host}:{port}/?show={show}&lang={lang}"


def _demo():  # pragma: no cover - manual smoke check
    st = ObsState()
    srv = ObsServer(st, 8765)
    if not srv.start():
        return 1
    print("open", srv.url())
    for i, line in enumerate(["こんにちは、世界", "你好，世界"]):
        st.push("partial", line, "译文" + str(i))
        time.sleep(1.5)
    st.push("final", "こんにちは、世界", "你好，世界")
    time.sleep(3)
    srv.stop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_demo())
