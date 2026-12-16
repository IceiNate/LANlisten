"""独立验证 092a21a0 的 obs.py（OBS 干净字幕源）。

第三方验收：不复制它的实现，只钉住对外承诺——
状态语义、页面契约、HTTP 端点、SSE 推送、端口让位，
外加 token 与 Host 两道门（防跨站读取与 DNS rebinding）。
（tests/ 被 .gitignore 忽略，本文件不进提交。）
"""
import http.client
import json
import re
import socket
import threading
import time

import pytest

import obs


# ---------------------------------------------------------------- helpers
def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _get(port: int, path: str, timeout: float = 5.0, host: str | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Host": host} if host is not None else {})
        resp = conn.getresponse()
        body = resp.read()
        return resp, body
    finally:
        conn.close()


def _u(path: str, token: str) -> str:
    """给路径挂上 token；路径自带 ? 时用 & 接。"""
    sep = "&" if "?" in path else "?"
    return f"{path}{sep}token={token}"


def _frames(buf: bytes):
    """拆出完整的 SSE 事件，返回 (data 帧列表, 未成帧的尾巴)。"""
    frames = []
    while b"\n\n" in buf:
        raw, buf = buf.split(b"\n\n", 1)
        for ln in raw.split(b"\n"):
            if ln.startswith(b"data:"):
                frames.append(json.loads(ln[len(b"data:"):].decode("utf-8")))
    return frames, buf


@pytest.fixture()
def state():
    return obs.ObsState()


@pytest.fixture()
def server(state):
    srv = obs.ObsServer(state, port=_free_port())
    assert srv.start() is True
    yield srv
    srv.stop()


# ---------------------------------------------------------------- state
def test_partial_push_leaves_final_alone(state):
    state.push("final", "一", "one")
    seq = state.snapshot()["seq"]
    state.push("partial", "二", "two")
    snap = state.snapshot()
    assert snap["final"] == ["一", "one"]
    assert snap["partial"] == ["二", "two"]
    assert snap["seq"] == seq + 1


def test_final_push_clears_the_partial(state):
    state.push("partial", "进行中", "in progress")
    state.push("final", "定稿", "final")
    snap = state.snapshot()
    assert snap["final"] == ["定稿", "final"]
    assert snap["partial"] == ["", ""]


def test_push_strips_and_tolerates_missing_translation(state):
    state.push("partial", "  原文 \n", None)
    snap = state.snapshot()
    assert snap["partial"] == ["原文", ""]


def test_clear_empties_both_and_bumps_seq(state):
    state.push("final", "a", "b")
    seq = state.snapshot()["seq"]
    state.clear()
    snap = state.snapshot()
    assert snap == {"seq": seq + 1, "final": ["", ""], "partial": ["", ""]}


def test_wait_returns_immediately_when_seq_already_moved(state):
    state.push("partial", "x", "")
    t0 = time.time()
    snap = state.wait(0, timeout=5.0)
    assert time.time() - t0 < 1.0
    assert snap["partial"] == ["x", ""]


def test_wait_times_out_without_changing_anything(state):
    t0 = time.time()
    snap = state.wait(state.snapshot()["seq"], timeout=0.3)
    assert 0.25 <= time.time() - t0 < 3.0
    assert snap["final"] == ["", ""]


def test_wait_wakes_up_on_push_from_another_thread(state):
    got = {}

    def reader():
        got["snap"] = state.wait(state.snapshot()["seq"], timeout=5.0)

    th = threading.Thread(target=reader)
    th.start()
    time.sleep(0.15)
    state.push("final", "醒", "wake")
    th.join(timeout=5.0)
    assert got["snap"]["final"] == ["醒", "wake"]


def test_wake_releases_waiters_without_bumping_seq(state):
    seq = state.snapshot()["seq"]
    threading.Thread(target=lambda: (time.sleep(0.1), state.wake()), daemon=True).start()
    t0 = time.time()
    snap = state.wait(seq, timeout=5.0)
    assert time.time() - t0 < 2.0
    assert snap["seq"] == seq           # nothing new, just a nudge


# ---------------------------------------------------------------- page
def test_page_defaults_to_partial_and_both():
    html = obs.page()
    assert 'data-show="partial"' in html and 'data-lang="both"' in html


def test_page_keeps_valid_options():
    html = obs.page("final", "trans")
    assert 'data-show="final"' in html and 'data-lang="trans"' in html


def test_page_falls_back_on_unknown_options():
    html = obs.page("bogus", "klingon")
    assert 'data-show="partial"' in html and 'data-lang="both"' in html
    assert "klingon" not in html


def test_page_has_no_size_attribute_unless_asked():
    assert "data-size" not in obs.page(size=0)
    assert 'data-size="48"' in obs.page(size=48)


def test_page_is_transparent_and_control_free():
    html = obs.page()
    assert "background: transparent" in html
    # 直播页不该出现任何控件
    for tag in ("<button", "<input", "<select", "<textarea"):
        assert tag not in html


def test_page_wires_sse_and_initial_state():
    html = obs.page()
    assert 'new EventSource(withToken("/events"))' in html
    assert 'fetch(withToken("/state"))' in html
    assert "text-shadow" in html        # OBS 里没有背景板，靠描边保证可读


def test_page_embeds_the_token_for_the_inline_requests():
    html = obs.page(token="tok-123")
    m = re.search(r'data-token="([^"]+)"', html)
    assert m and m.group(1) == "tok-123"
    assert "encodeURIComponent(token)" in html
    assert "&token=" in html            # 拼接逻辑里带着 token 参数


def test_page_without_a_token_has_no_data_token_attribute():
    assert "data-token" not in obs.page()


def test_served_page_carries_the_live_token(server):
    resp, body = _get(server.port, _u("/", server.token))
    assert resp.status == 200
    html = body.decode("utf-8")
    m = re.search(r'data-token="([^"]+)"', html)
    assert m and m.group(1) == server.token


def test_page_escapes_body_attributes():
    html = obs.page()
    # show/lang 已经过白名单，写进属性时仍然转义，双重保险
    assert '<body class="empty" data-show="partial" data-lang="both">' in html


# ---------------------------------------------------------------- http
def test_health_endpoint(server):
    resp, body = _get(server.port, "/health")
    assert resp.status == 200 and body == b"ok"


def test_health_needs_no_token_and_never_leaks_subtitles(server, state):
    state.push("final", "机密原文", "secret translation")
    resp, body = _get(server.port, "/health")          # 故意不带 token
    assert resp.status == 200
    assert body == b"ok"
    assert "机密".encode("utf-8") not in body and b"secret" not in body


def test_state_endpoint_returns_json(server, state):
    state.push("final", "原文", "译文")
    resp, body = _get(server.port, _u("/state", server.token))
    assert resp.status == 200
    payload = json.loads(body.decode("utf-8"))
    assert payload["final"] == ["原文", "译文"]
    assert set(payload) == {"seq", "final", "partial"}


def test_root_serves_the_page(server):
    resp, body = _get(server.port, _u("/?show=final&lang=orig", server.token))
    assert resp.status == 200
    assert resp.getheader("Content-Type").startswith("text/html")
    assert b"data-show=\"final\"" in body


def test_root_ignores_a_bad_size(server):
    resp, _ = _get(server.port, _u("/?size=abc", server.token))
    assert resp.status == 200          # 不能因为 URL 参数不合法就 500


def test_unknown_path_is_404(server):
    resp, body = _get(server.port, "/nope")     # 不存在的路径不泄露东西，也不要求 token
    assert resp.status == 404 and b"not found" in body


def test_cache_headers_forbid_storing(server):
    resp, _ = _get(server.port, _u("/state", server.token))
    assert "no-store" in resp.getheader("Cache-Control")


def test_url_shape(server):
    token = server.token
    assert token
    assert server.url() == (
        f"http://127.0.0.1:{server.port}/?show=partial&lang=both&token={token}")
    assert server.url("final", "trans") == (
        f"http://127.0.0.1:{server.port}/?show=final&lang=trans&token={token}")
    assert server.url("bogus", "bogus") == (
        f"http://127.0.0.1:{server.port}/?show=partial&lang=both&token={token}")
    assert server.running is True


# ---------------------------------------------------------------- token gate
def test_data_endpoints_refuse_a_missing_token(server):
    for path in ("/", "/state", "/events"):
        resp, body = _get(server.port, path)
        assert resp.status == 403, path
        assert body == b"forbidden"
        assert server.token.encode("utf-8") not in body   # 不回显正确 token


def test_data_endpoints_refuse_a_blank_token(server):
    resp, body = _get(server.port, "/state?token=")
    assert resp.status == 403 and body == b"forbidden"


def test_data_endpoints_refuse_a_wrong_token(server):
    for path in ("/", "/state", "/events"):
        resp, body = _get(server.port, f"{path}?token=wrong-token")
        assert resp.status == 403, path
        assert body == b"forbidden"
        assert server.token.encode("utf-8") not in body


def test_data_endpoints_accept_the_right_token(server, state):
    state.push("final", "开门", "open")
    resp, _ = _get(server.port, _u("/", server.token))
    assert resp.status == 200
    resp, body = _get(server.port, _u("/state", server.token))
    assert resp.status == 200
    assert json.loads(body.decode("utf-8"))["final"] == ["开门", "open"]


def test_events_accepts_the_right_token(server):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
    try:
        conn.request("GET", _u("/events", server.token))
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.getheader("Content-Type").startswith("text/event-stream")
    finally:
        conn.close()


def test_no_cors_header_on_any_endpoint(server):
    for path in ("/", "/state", "/health"):
        resp, _ = _get(server.port, _u(path, server.token))
        assert resp.getheader("Access-Control-Allow-Origin") is None, path
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
    try:
        conn.request("GET", _u("/events", server.token))
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.getheader("Access-Control-Allow-Origin") is None
    finally:
        conn.close()


# ---------------------------------------------------------------- token lifecycle
def test_a_fresh_instance_generates_its_own_token():
    a, b = obs.ObsServer(), obs.ObsServer()
    assert len(a.token) >= 16 and len(b.token) >= 16
    assert a.token != b.token


def test_a_persisted_token_is_kept_across_restarts(state):
    srv = obs.ObsServer(state, port=_free_port(), token="persisted-token")
    assert srv.token == "persisted-token"
    try:
        assert srv.start() is True
        assert srv.url().endswith("&token=persisted-token")
        resp, _ = _get(srv.port, "/state?token=persisted-token")
        assert resp.status == 200
        resp, _ = _get(srv.port, "/state?token=someone-else")
        assert resp.status == 403
        assert srv.restart(srv.port) is True
        assert srv.token == "persisted-token"      # 重启不换 token，OBS 地址不失效
        resp, _ = _get(srv.port, "/state?token=persisted-token")
        assert resp.status == 200
    finally:
        srv.stop()


def test_regenerate_rotates_the_token_and_retires_the_old_one(server):
    old = server.token
    new = server.regenerate()
    assert new and new != old
    assert server.token == new
    assert f"&token={new}" in server.url()
    resp, _ = _get(server.port, f"/state?token={old}")
    assert resp.status == 403
    resp, _ = _get(server.port, f"/state?token={new}")
    assert resp.status == 200


# ---------------------------------------------------------------- host gate
_BAD_HOSTS = (
    "evil.example",
    "evil.example:8765",
    "127.0.0.1.evil.example",
    "127.0.0.1.evil.example:8765",
    "localhost.evil.example",
    "192.168.1.5:8765",
    "127.0.0.1:8765x",
    "localhost:",
    "",
)


@pytest.mark.parametrize("host", _BAD_HOSTS)
def test_a_bad_host_is_forbidden_even_with_the_token(server, host):
    resp, body = _get(server.port, _u("/state", server.token), host=host)
    assert resp.status == 403
    assert body == b"forbidden"


def test_a_missing_host_header_is_forbidden(server):
    s = socket.create_connection(("127.0.0.1", server.port), timeout=5.0)
    try:
        s.sendall(b"GET /health HTTP/1.0\r\n\r\n")      # HTTP/1.0 可以不带 Host
        raw = s.recv(4096)
    finally:
        s.close()
    assert raw.startswith(b"HTTP/1.1 403"), raw[:80]


def test_loopback_hosts_are_accepted(server):
    for host in ("127.0.0.1", f"127.0.0.1:{server.port}",
                 "localhost", f"localhost:{server.port}",
                 "[::1]", f"[::1]:{server.port}"):
        resp, body = _get(server.port, "/health", host=host)
        assert resp.status == 200, host
        assert body == b"ok"


def test_server_slides_to_the_next_port_when_busy(state):
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    taken = busy.getsockname()[1]
    busy.listen(1)
    srv = obs.ObsServer(state, port=taken)
    try:
        assert srv.start() is True
        assert srv.port != taken
        resp, _ = _get(srv.port, "/health")
        assert resp.status == 200
    finally:
        srv.stop()
        busy.close()


def test_stop_releases_the_port(server):
    port = server.port
    server.stop()
    assert server.running is False
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))      # allow_reuse_address=False，所以这是真释放
    finally:
        s.close()
    assert server.start() is True        # 可以原地再起
    assert server.port == port
    server.stop()


def test_restart_can_move_to_a_new_port(server):
    old = server.port
    new = _free_port()
    assert server.restart(new) is True
    assert server.port == new != old
    resp, _ = _get(server.port, "/health")
    assert resp.status == 200


# ---------------------------------------------------------------- sse
def test_sse_pushes_state_updates(server, state):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
    conn.request("GET", _u("/events", server.token))
    resp = conn.getresponse()
    assert resp.status == 200
    assert resp.getheader("Content-Type").startswith("text/event-stream")
    try:
        first = resp.read1(4096)
        assert b"retry: 1000" in first

        # 连上时服务会先推一次当前快照（seq 0，空的），页面因此不用额外再拉一次
        frames, buf = _frames(first)
        deadline = time.time() + 5.0
        while not frames and time.time() < deadline:
            chunk = resp.read1(4096)
            if not chunk:
                break
            more, buf = _frames(buf + chunk)
            frames.extend(more)
        assert frames, "连上后没有收到初始快照"
        assert frames[0] == {"seq": 0, "final": ["", ""], "partial": ["", ""]}

        state.push("partial", "草稿出现", "draft")
        while time.time() < deadline:
            chunk = resp.read1(4096)
            if not chunk:
                break
            more, buf = _frames(buf + chunk)
            frames.extend(more)
            if frames[-1]["partial"] == ["草稿出现", "draft"]:
                break
        assert frames[-1]["partial"] == ["草稿出现", "draft"]
        assert frames[-1]["seq"] == 1
    finally:
        conn.close()


def test_sse_stops_when_server_stops(server, state):
    """服务停止时不能把 SSE 线程留在 15 秒的心跳里。"""
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5.0)
    conn.request("GET", _u("/events", server.token))
    resp = conn.getresponse()
    resp.read1(4096)
    t0 = time.time()
    server.stop()
    try:
        while time.time() - t0 < 5.0:
            if not resp.read1(4096):
                break
    except (OSError, http.client.HTTPException):
        pass
    assert time.time() - t0 < 3.0
    conn.close()
