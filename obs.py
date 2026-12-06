"""OBS 干净字幕源：绑在 127.0.0.1 上的一页实时字幕。

OBS 的「浏览器源」只认 URL，而 ``live.html`` 是给人在浏览器里读的（深色主题、
时间戳、历史）。这里给直播用的一页：透明背景、没有任何控件、只画当前这一句。

    http://127.0.0.1:8765/?show=partial&lang=both&token=<令牌>

``show``
    ``partial``（默认）当前句：有草稿就画草稿，没有就画上一句定稿；
    ``final`` 只画定稿。
``lang``
    ``orig`` 只画原文，``trans`` 只画译文，``both``（默认）两行都画。

推送走 SSE（``/events``），有更新立刻刷新，没有更新就挂着不占 CPU；
EventSource 断线会自动重连，所以不用 ``meta refresh``。

服务只监听回环地址，不暴露到局域网。每个实例自带一个令牌（``url()`` 会把它
拼进地址，也可由调用方从配置传入以便重启后地址不变）：数据端点（``/``、
``/state``、``/events``）缺 token 或不匹配一律 403。所有请求还要过 ``Host``
白名单（只认 127.0.0.1 / localhost / [::1]），挡掉 DNS rebinding。响应里没有
``Access-Control-Allow-Origin``，别的网页既读不到字幕也连不上 SSE。
"""
from __future__ import annotations

import html
import json
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

__all__ = ["ObsState", "ObsServer", "page", "mask_url"]

SHOWS = ("partial", "final")
LANGS = ("orig", "trans", "both")


def mask_url(url: str) -> str:
    """日志专用：把地址里的令牌换成 ``***``。

    令牌本身照样写进 ``settings.json``（否则重启后 OBS 里粘过的地址就失效了），
    但日志文件比配置文件更容易被顺手带走——贴报错、发截图、整个目录拷走——
    所以落盘的那份不留明文。真正可用的地址只走剪贴板和托盘通知。
    """
    return re.sub(r"(token=)[^&\s]+", r"\1***", url)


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
  // 令牌跟着页面走：URL 里有就用 URL 的，没有就用服务端写在 <body> 上的那份
  var token = q.get("token") || d.token || "";
  function withToken(p) {
    // 端点本身不带参数，所以通常用 ?；留出 & 的分支，参数多了也好接
    var glue = p.indexOf("?") < 0 ? "?token=" : "&token=";
    return p + glue + encodeURIComponent(token);
  }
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
  var es = new EventSource(withToken("/events"));
  es.onmessage = function (ev) {
    try { paint(JSON.parse(ev.data)); } catch (e) { /* 半截报文，等下一次 */ }
  };
  fetch(withToken("/state")).then(function (r) { return r.json(); }).then(paint).catch(function () {});
})();
</script>"""


def page(show: str = "partial", lang: str = "both", size: int = 0, bg: str = "",
         token: str = "") -> str:
    """The one page OBS points at; query handling lives in the script so a static
    snapshot of this markup is still correct when SSE is unavailable."""
    show = show if show in SHOWS else "partial"
    lang = lang if lang in LANGS else "both"
    # Defaults ride on <body> so the page is also correct when opened without a query;
    # the script only overrides them when the URL says so.
    # token 也写在 body 上：OBS 里粘的地址即使被截断，页面内的 fetch/SSE 仍带着它。
    attrs = (f' data-show="{html.escape(show)}" data-lang="{html.escape(lang)}"'
             + (f' data-size="{int(size)}"' if size else "")
             + (f' data-token="{html.escape(token)}"' if token else ""))
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="color-scheme" content="dark"><title>LANlisten 字幕</title>'
        f"<style>{_STYLE}</style></head><body class=\"empty\"{attrs}>"
        f"{_BODY}</body></html>"
    )


# --------------------------------------------------------------------------- server
# Host 白名单（防 DNS rebinding）：只认回环名字，端口可有可无，IPv6 字面量带方括号
_ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})


def _host_allowed(host: str) -> bool:
    """True only for loopback names, with or without ``:<port>``."""
    host = (host or "").strip()
    if not host:
        return False
    if host.startswith("["):                       # [::1] 或 [::1]:8765
        end = host.find("]")
        if end < 0:
            return False
        name, rest = host[:end + 1], host[end + 1:]
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return False
    elif host.count(":") > 1:                      # 裸 ::1，这种写法没有端口
        name = host
    else:
        name, sep, port = host.partition(":")      # 127.0.0.1:8765 只切第一个冒号
        if sep and (not port or not port.isdigit()):
            return False
    return name.lower() in _ALLOWED_HOSTS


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
        # 不发 Access-Control-Allow-Origin：别的网页拿 fetch 读不走字幕
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _forbid(self):
        # 就一行短文本：不回显 token，也不提示差在哪
        return self._send(403, b"forbidden", "text/plain; charset=utf-8")

    def _token_ok(self, qs: dict) -> bool:
        got = (qs.get("token") or [""])[0]
        want = str(getattr(self.server, "token", "") or "")
        # 定长比较，别让耗时泄露 token 前缀
        return bool(want) and secrets.compare_digest(want.encode("utf-8"),
                                                     got.encode("utf-8"))

    def do_GET(self):  # noqa: N802
        # Host 不对（DNS rebinding、局域网 IP、域名）就什么都不给，/health 也不例外
        if not _host_allowed(self.headers.get("Host", "")):
            return self._forbid()

        path = urlparse(self.path)
        qs = parse_qs(path.query or "")

        if path.path == "/health":                 # 探活免 token，但只回死串
            return self._send(200, b"ok", "text/plain; charset=utf-8")

        if path.path not in ("/", "/index.html", "/state", "/events"):
            return self._send(404, b"not found", "text/plain; charset=utf-8")

        # 数据端点一律先验 token；403 里没有正确 token 的任何影子
        if not self._token_ok(qs):
            return self._forbid()

        state: ObsState = self.server.state  # type: ignore[attr-defined]

        if path.path in ("/", "/index.html"):
            show = (qs.get("show") or ["partial"])[0]
            lang = (qs.get("lang") or ["both"])[0]
            try:
                size = int((qs.get("size") or ["0"])[0])
            except ValueError:
                size = 0
            bg = (qs.get("bg") or [""])[0]
            token = self.server.token  # type: ignore[attr-defined]
            body = page(show, lang, size, bg, token).encode("utf-8")
            return self._send(200, body, "text/html; charset=utf-8")

        if path.path == "/state":
            body = json.dumps(state.snapshot(), ensure_ascii=False).encode("utf-8")
            return self._send(200, body, "application/json; charset=utf-8")

        return self._stream(state)

    def _chunk(self, data: bytes):
        if not data:
            return
        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")

    def _stream(self, state: ObsState):
        seq = -1
        try:
            # 头发送也在 try 里：OBS 切场景时可能还没读完头就断了
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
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

    def handle_error(self, request, client_address):
        # keep-alive 的下一次读会撞上客户端已经 RST 的连接（WinError 10053）；
        # OBS 切场景、刷新页面时很常见，这种连接级异常不该往 stderr 刷 traceback
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError,
                                          ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class ObsServer:
    """Owns the loopback HTTP server; ``url()`` is what the tray copies."""

    def __init__(self, state: ObsState | None = None, port: int = 8765,
                 host: str = "127.0.0.1", tries: int = 12, token: str = ""):
        self.state = state or ObsState()
        self.host = host
        self.want_port = int(port or 8765)
        self.tries = max(1, int(tries))
        # 令牌跟着配置走：传进来就沿用（重启后 OBS 里粘的地址不失效），
        # 没传就现生成一个；调用方把 self.token 写回 settings.json 即可
        self.token = (token or "").strip() or secrets.token_urlsafe(16)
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
                httpd.token = self.token          # type: ignore[attr-defined]
                httpd.stopping = threading.Event()  # type: ignore[attr-defined]
                self._httpd = httpd
                self.port = p
                self._thread = threading.Thread(target=httpd.serve_forever,
                                                name="obs-http", daemon=True)
                self._thread.start()
                print(f"[obs] 字幕源已就绪 {mask_url(self.url())}", flush=True)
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

    def regenerate(self) -> str:
        """换一个地址：生成新 token 并立刻生效，旧地址随之作废。"""
        with self._lock:
            self.token = secrets.token_urlsafe(16)
            if self._httpd is not None:
                self._httpd.token = self.token  # type: ignore[attr-defined]
            return self.token

    # ---- urls ----
    def url(self, show: str = "partial", lang: str = "both") -> str:
        show = show if show in SHOWS else "partial"
        lang = lang if lang in LANGS else "both"
        port = self.port or self.want_port
        return (f"http://{self.host}:{port}/?show={show}&lang={lang}"
                f"&token={quote(self.token, safe='')}")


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
