"""download_models.py 的哈希表与校验逻辑。

不联网：只用临时文件走一遍 ``verify_sha256`` 的三条路径（对上 / 对不上 / 没配），
再检查表本身有没有写歪（键的格式、覆盖范围、大小写）。
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import string
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("dlm", ROOT / "download_models.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    # dataclasses resolves string annotations through sys.modules[__module__].
    sys.modules["dlm"] = mod
    spec.loader.exec_module(mod)
    return mod


dlm = _load()
HEX = set(string.hexdigits.lower())


class _Reply:
    def __init__(self, body: bytes):
        self.status = 200
        self.headers = {"Content-Length": str(len(body))}
        self._body = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._body.read(size)

    def close(self) -> None:
        pass


def test_download_file_retries_transient_open_and_then_succeeds(tmp_path):
    calls = []
    body = b"verified-model"
    digest = hashlib.sha256(body).hexdigest()

    def opener(req, timeout=60):
        calls.append(req)
        if len(calls) < 3:
            raise urllib.error.URLError(ConnectionResetError("forced reset"))
        return _Reply(body)

    dest = tmp_path / "model.bin"
    result = dlm.download_file(
        "https://example.invalid/model.bin", dest,
        expected_sha256=digest, opener=opener, retry_delay=0,
    )
    assert result.sha256 == digest
    assert len(calls) == 3
    assert dest.read_bytes() == body


def test_download_file_does_not_retry_http_404(tmp_path):
    calls = []

    def opener(req, timeout=60):
        calls.append(req)
        raise urllib.error.HTTPError(req.full_url, 404, "missing", {}, None)

    with pytest.raises(dlm.DownloadError):
        dlm.download_file(
            "https://example.invalid/missing", tmp_path / "x",
            opener=opener, retry_delay=0,
        )
    assert len(calls) == 1


def test_curl_fallback_uses_schannel_for_local_http(tmp_path):
    """Exercise the real fallback without depending on the public internet."""
    import http.server
    import shutil
    import threading

    if not shutil.which("curl"):
        pytest.skip("curl is not installed")
    body = b"curl-fallback-body"
    digest = hashlib.sha256(body).hexdigest()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.bin"
        dest = tmp_path / "model.bin"
        result = dlm._download_with_curl(
            url, dest, expected_sha256=digest,
        )
        assert result.sha256 == digest
        assert dest.read_bytes() == body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# --------------------------------------------------------------------- table shape
def test_every_digest_is_a_lowercase_sha256():
    assert dlm.SHA256, "哈希表不能是空的"
    for key, digest in dlm.SHA256.items():
        assert isinstance(digest, str), key
        assert len(digest) == 64, f"{key}: 长度应为 64，实际 {len(digest)}"
        assert set(digest) <= HEX, f"{key}: 含非十六进制字符"
        assert digest == digest.lower(), f"{key}: 必须小写"


def test_keys_are_prefixed_by_source():
    for key in dlm.SHA256:
        assert key.startswith(("whisper:", "sherpa:")), f"键缺少来源前缀: {key}"


def test_whisper_keys_match_a_known_repo_and_file():
    repos = set(dlm.WHISPER_REPOS.values())
    files = set(dlm.WHISPER_FILES)
    for key in filter(lambda k: k.startswith("whisper:"), dlm.SHA256):
        _prefix, rest = key.split(":", 1)
        repo, name = rest.rsplit("/", 1)
        assert repo in repos, f"{key}: 仓库不在 WHISPER_REPOS 里"
        assert name in files, f"{key}: 文件名不在 WHISPER_FILES 里"


def test_sherpa_keys_cover_every_package():
    for name in dlm.SHERPA_PACKAGES:
        assert f"sherpa:{name}.tar.bz2" in dlm.SHA256, f"{name} 没有配摘要"


def test_default_whisper_model_is_fully_pinned():
    repo = dlm.WHISPER_REPOS["large-v3"]
    missing = [fn for fn in dlm.WHISPER_FILES if f"whisper:{repo}/{fn}" not in dlm.SHA256]
    assert not missing, f"默认模型缺摘要: {missing}"


def test_legacy_cli_exposes_every_profiled_whisper_model():
    # The wizard selects small for CPU/low-VRAM while the legacy CLI had
    # historically exposed only large-v3/medium/turbo.  Keep both lists equal.
    import model_catalog

    assert set(dlm.WHISPER_REPOS) == set(model_catalog.WHISPER_MODELS)
    assert "small" in dlm.WHISPER_REPOS


# ------------------------------------------------------------------ verify_sha256
def _tmp_file(tmp_path: Path, payload: bytes = b"lanlisten") -> Path:
    p = tmp_path / "artifact.bin"
    p.write_bytes(payload)
    return p


def test_matching_digest_passes(tmp_path, monkeypatch, capsys):
    p = _tmp_file(tmp_path)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    monkeypatch.setitem(dlm.SHA256, "sherpa:probe.tar.bz2", digest)
    dlm.verify_sha256(p, "sherpa:probe.tar.bz2")
    out = capsys.readouterr().out
    assert "sha256 ok" in out
    assert p.exists(), "校验通过时不能删文件"


def test_mismatch_deletes_the_file_and_exits(tmp_path, monkeypatch, capsys):
    p = _tmp_file(tmp_path)
    monkeypatch.setitem(dlm.SHA256, "sherpa:probe.tar.bz2", "0" * 64)
    with pytest.raises(SystemExit) as err:
        dlm.verify_sha256(p, "sherpa:probe.tar.bz2")
    assert err.value.code == 1
    assert not p.exists(), "对不上时必须删掉半成品，避免下次被当成已下载"
    assert "mismatch" in capsys.readouterr().err


def test_unknown_key_only_records(tmp_path, capsys):
    p = _tmp_file(tmp_path)
    dlm.verify_sha256(p, "sherpa:never-listed.tar.bz2")
    out = capsys.readouterr().out
    assert "recording only" in out
    assert p.exists(), "没配摘要时只记账，不能拦住下载"


def test_cli_accepts_small_and_check_does_not_download(monkeypatch):
    calls = []
    monkeypatch.setattr(dlm, "download_whisper", lambda name, check: calls.append((name, check)))
    monkeypatch.setattr(dlm, "download_sherpa", lambda check: None)
    monkeypatch.setattr(dlm.sys, "argv", ["download_models.py", "--whisper", "small", "--check", "--skip-sherpa"])
    assert dlm.main() == 0
    assert calls == [("small", True)]
