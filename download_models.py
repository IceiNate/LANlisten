"""Download ASR weights for LANlisten (legacy CLI) and low-level safe transport.

Layout (when installed with this module's default paths):

    models/models--Systran--faster-whisper-large-v3/snapshots/<rev>/model.bin
    models/models--Systran--faster-whisper-medium/snapshots/<rev>/model.bin
    models-asr/sherpa-onnx-.../

Usage:
    python download_models.py                 # legacy: large-v3 + offline sherpa
    python download_models.py --whisper turbo # legacy smaller/faster Whisper
    python download_models.py --skip-whisper
    python download_models.py --check         # legacy report only
    python download_models.py --wizard        # one-click: hardware profile + Ollama + ASR
    python download_models.py --profile cpu --dry-run

The legacy no-new-flags path never contacts Ollama.  The wizard and the
programmatic model_wizard API are the only paths that pull an Ollama tag.
``download_file`` / ``verify_artifact`` are GUI-worker friendly: they raise
typed exceptions (never sys.exit or print), take cooperative cancellation and
write only to a sibling ``.part`` before verification + atomic replace.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import http.client
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

import model_catalog

# Kept for compatibility with old tests/tools. New downloads use the pinned,
# per-model paths in model_catalog.WhisperSpec.install_relpath.
WHISPER_SNAP = "snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478"
WHISPER_REPOS = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "medium": "Systran/faster-whisper-medium",
    "small": "Systran/faster-whisper-small",
}
WHISPER_FILES = [
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
    "model.bin",
]
SHERPA_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
SHERPA_PACKAGES = [
    "sherpa-onnx-zipformer-ja-en-reazonspeech-2025-01-17",
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
]
# Legacy integrity table. Keep its shape stable: tests and old download paths
# expect only the default large-v3/turbo files and offline sherpa assets here.
# Digests for medium/small/turbo metadata and streaming assets live in
# model_catalog and are found through expected_digest()/verify_artifact().
SHA256: dict[str, str] = {
    "whisper:Systran/faster-whisper-large-v3/config.json":
        "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9",
    "whisper:Systran/faster-whisper-large-v3/preprocessor_config.json":
        "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
    "whisper:Systran/faster-whisper-large-v3/tokenizer.json":
        "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca",
    "whisper:Systran/faster-whisper-large-v3/vocabulary.json":
        "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
    "whisper:Systran/faster-whisper-large-v3/model.bin":
        "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1",
    "sherpa:sherpa-onnx-zipformer-ja-en-reazonspeech-2025-01-17.tar.bz2":
        "dc03758608c0280e2cbcaac4597467ffcf846ae0b06436f1706738a11da86f5d",
    "sherpa:sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2":
        "f6b2a72ebcb1ac7a764d4cfccd886e6bcb2a95c4657c2199d0ba95ed4b9ea71a",
}


class DownloadError(RuntimeError):
    """Network/HTTP/extraction failure with a message suitable for the GUI."""


class DownloadCancelled(DownloadError):
    """The caller's cooperative cancel token was set."""


class IntegrityError(DownloadError):
    """A completed download did not match its pinned SHA256."""


@dataclass(frozen=True)
class DownloadResult:
    path: Path
    bytes_written: int       # newly transferred during this invocation
    total_bytes: int         # final complete file size
    sha256: str
    resumed_from: int = 0


ProgressBytes = Callable[[int, int], None]


def _cancelled(cancel: Any) -> bool:
    if cancel is None:
        return False
    fn = getattr(cancel, "is_set", cancel)
    return bool(fn())


def _emit_bytes(on_progress: ProgressBytes | None, done: int, total: int) -> None:
    if on_progress is None:
        return
    try:
        on_progress(done, total)
    except Exception:  # noqa: BLE001 - a closed GUI listener must not kill a worker
        pass


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def target_dir(name: str) -> Path:
    for base in (repo_root(), Path(os.environ.get("APPDATA", "")) / "LANlisten"):
        try:
            base.mkdir(parents=True, exist_ok=True)
            probe = base / f".probe_{name}"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
            return base / name
        except Exception:  # noqa: BLE001
            continue
    raise DownloadError("No writable directory found for models.")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def compute_sha256(path: Path, cancel: Any = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            if _cancelled(cancel):
                raise DownloadCancelled("cancelled while hashing")
            block = f.read(1 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def expected_digest(key: str) -> str | None:
    """Legacy table first (lets old tests monkeypatch SHA256), catalog second."""
    expected = SHA256.get(key)
    if not expected:
        expected = model_catalog.sha256_for_key(key)
    return expected.lower() if expected else None


def verify_artifact(path: Path, key: str, cancel: Any = None) -> tuple[str, str | None]:
    """Worker-safe strict check: returns (actual_sha256, expected_or_None).

    Mismatch deletes the finished artifact and raises IntegrityError.  An absent
    upstream digest is recorded by the returned actual digest, never invented.
    """
    actual = compute_sha256(path, cancel)
    expected = expected_digest(key)
    if expected and actual.lower() != expected:
        path.unlink(missing_ok=True)
        raise IntegrityError(
            f"sha256 mismatch for {path.name} ({key}): expected {expected}, got {actual}"
        )
    return actual, expected


def verify_sha256(path: Path, key: str) -> None:
    """Legacy CLI check: sys.exit(1) on mismatch, print status."""
    actual = compute_sha256(path)
    expected = expected_digest(key)
    if not expected:
        print(f"[models] {path.name} sha256={actual} (no digest configured for {key}, recording only)")
        return
    if actual.lower() != expected:
        print(f"[models] sha256 mismatch: {path.name}", file=sys.stderr)
        print(f"[models]   key      {key}", file=sys.stderr)
        print(f"[models]   expected {expected}", file=sys.stderr)
        print(f"[models]   actual   {actual}", file=sys.stderr)
        print("[models] The file was deleted. If upstream really replaced this "
              "artifact, verify it by hand and update the catalog.",
              file=sys.stderr)
        path.unlink(missing_ok=True)
        sys.exit(1)
    print(f"[models] {path.name} sha256 ok")


def _transient_download_error(exc: DownloadError) -> bool:
    """True only for transport failures worth retrying, never 4xx/integrity."""
    cause = exc.__cause__
    if isinstance(cause, urllib.error.HTTPError):
        return cause.code in (408, 429) or 500 <= int(cause.code) <= 599
    return isinstance(cause, (
        urllib.error.URLError, TimeoutError, ConnectionError,
        http.client.HTTPException,
    ))


def download_file(url: str, dest: Path, *, expected_sha256: str | None = None,
                  key: str | None = None, on_progress: ProgressBytes | None = None,
                  cancel: Any = None, opener: Callable[..., Any] | None = None,
                  timeout: float = 60, chunk_size: int = 256 * 1024,
                  retries: int = 4, retry_delay: float = 1.0,
                  curl_fallback: bool = True, curl_path: str | None = None) -> DownloadResult:
    """Retry the resumable transport on connection resets and 5xx responses.

    One attempt leaves a verified-incomplete ``.part`` file behind; the next
    attempt sends a Range request from wherever the previous socket died.  A
    digest mismatch and a real 4xx (except 408/429) are never retried.
    """
    attempts = max(1, int(retries))
    last_error: DownloadError | None = None
    for attempt in range(attempts):
        try:
            return _download_file_once(
                url, dest, expected_sha256=expected_sha256, key=key,
                on_progress=on_progress, cancel=cancel, opener=opener,
                timeout=timeout, chunk_size=chunk_size,
            )
        except DownloadCancelled:
            raise
        except IntegrityError:
            raise
        except DownloadError as exc:
            if not _transient_download_error(exc):
                raise
            last_error = exc
            if attempt + 1 >= attempts:
                break
            time.sleep(min(max(0.0, retry_delay) * (2 ** attempt), 8.0))
    if opener is None and curl_fallback:
        try:
            return _download_with_curl(
                url, dest, expected_sha256=expected_sha256, key=key,
                on_progress=on_progress, cancel=cancel, timeout=timeout,
                curl_path=curl_path,
            )
        except DownloadCancelled:
            raise
        except IntegrityError:
            raise
        except DownloadError as exc:
            raise DownloadError(
                f"{last_error}; curl fallback also failed: {exc}"
            ) from exc
    if last_error is not None:
        raise last_error
    raise AssertionError("retry loop exhausted without returning or raising")


def _download_with_curl(url: str, dest: Path, *, expected_sha256: str | None = None,
                        key: str | None = None, on_progress: ProgressBytes | None = None,
                        cancel: Any = None, timeout: float = 60,
                        curl_path: str | None = None) -> DownloadResult:
    """Schannel-based fallback for networks that reset Python's TLS handshake.

    This host's Python OpenSSL ClientHello is reset by the Hugging Face edge
    while Windows' bundled Schannel curl fetches the same URL.  curl also
    supplies byte-range resume, bounded transport retries and a non-zero exit
    on HTTP errors.  Progress is sampled from the growing ``.part`` file.
    """
    exe = curl_path or shutil.which("curl")
    if not exe:
        raise DownloadError("curl fallback unavailable: curl.exe not found")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    expected = expected_sha256 or (expected_digest(key) if key else None)
    if expected:
        expected = expected.strip().lower()
    before = part.stat().st_size if part.exists() else 0
    cmd = [
        exe, "-L", "--fail", "--silent", "--show-error",
        "--retry", "3", "--retry-delay", "2", "--retry-all-errors",
        "--connect-timeout", str(max(5, min(30, int(timeout)))),
        "--speed-limit", "1024", "--speed-time", "30",
        "--output", str(part),
    ]
    if before:
        cmd[1:1] = ["-C", "-"]
    cmd.extend(["--url", url])
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
    except OSError as exc:
        raise DownloadError(f"curl fallback could not start: {exc}") from exc
    last_emit = 0.0
    while True:
        code = proc.poll()
        if code is not None:
            break
        if _cancelled(cancel):
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
            raise DownloadCancelled("cancelled during curl download")
        now = time.monotonic()
        if on_progress is not None and now - last_emit >= 0.3:
            size = part.stat().st_size if part.exists() else 0
            _emit_bytes(on_progress, size, 0)
            last_emit = now
        time.sleep(0.15)
    _, stderr = proc.communicate()
    if code != 0:
        detail = (stderr or "").strip().splitlines()
        tail = detail[-1] if detail else f"exit {code}"
        raise DownloadError(f"curl fallback failed: {url}: {tail}")
    actual = compute_sha256(part, cancel)
    if expected and actual != expected:
        part.unlink(missing_ok=True)
        raise IntegrityError(
            f"sha256 mismatch for {dest.name}: expected {expected}, got {actual}"
        )
    final_size = part.stat().st_size
    os.replace(part, dest)
    _emit_bytes(on_progress, final_size, final_size)
    return DownloadResult(dest, max(0, final_size - before), final_size, actual,
                          resumed_from=before)


def _download_file_once(url: str, dest: Path, *, expected_sha256: str | None = None,
                        key: str | None = None, on_progress: ProgressBytes | None = None,
                        cancel: Any = None, opener: Callable[..., Any] | None = None,
                        timeout: float = 60, chunk_size: int = 256 * 1024) -> DownloadResult:
    """Streaming HTTP(S) download with resume, optional SHA256 and cancel.

    Bytes go to ``<dest>.part``; the destination only appears after it matches
    the expected digest.  Cancellation is cooperative between socket reads
    (an in-flight blocking read can last up to ``timeout``); the part file is
    retained for a later Range resume.  Digest mismatch deletes the part.
    All failures are DownloadError subclasses, never SystemExit.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    expected = expected_sha256 or (expected_digest(key) if key else None)
    if expected:
        expected = expected.strip().lower()
    open_url = opener or urllib.request.urlopen
    retried_416 = False

    while True:
        if _cancelled(cancel):
            raise DownloadCancelled("cancelled before download")
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "LANlisten-setup"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            resp = open_url(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have and not retried_416:
                # The part may already be the whole file; accept it only if its
                # digest is pinned and matches, otherwise restart from zero.
                retried_416 = True
                actual = compute_sha256(part, cancel)
                if expected and actual == expected:
                    os.replace(part, dest)
                    _emit_bytes(on_progress, have, have)
                    return DownloadResult(dest, 0, have, actual, resumed_from=have)
                part.unlink(missing_ok=True)
                continue
            raise DownloadError(f"download failed: {url}: HTTP {exc.code}") from exc
        except DownloadCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - URLError, timeout, reset...
            raise DownloadError(f"download failed: {url}: {exc}") from exc
        break

    status = int(getattr(resp, "status", 200) or 200)
    headers = getattr(resp, "headers", None)
    raw_length = headers.get("Content-Length") if headers is not None else None
    try:
        remaining = int(raw_length) if raw_length else 0
    except (TypeError, ValueError):
        remaining = 0
    resume = bool(have and status == 206)
    mode = "ab" if resume else "wb"
    if not resume:
        have = 0
    total = (have + remaining) if (resume and remaining) else remaining
    done = have
    written = 0
    try:
        with open(part, mode) as f:
            while True:
                if _cancelled(cancel):
                    raise DownloadCancelled("cancelled during download")
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
                done += len(chunk)
                _emit_bytes(on_progress, done, total)
        _emit_bytes(on_progress, done, total or done)
        actual = compute_sha256(part, cancel)
        if expected and actual != expected:
            part.unlink(missing_ok=True)
            raise IntegrityError(
                f"sha256 mismatch for {dest.name}: expected {expected}, got {actual}"
            )
        os.replace(part, dest)
        return DownloadResult(dest, written, done, actual, resumed_from=have if resume else 0)
    except DownloadError:
        raise
    except Exception as exc:  # noqa: BLE001 - socket reset, disk full...
        raise DownloadError(f"download failed: {url}: {exc}") from exc
    finally:
        close = getattr(resp, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                pass


def fetch(url: str, dest: Path) -> None:
    """Legacy CLI wrapper: prints progress, resumes, exits on failure."""
    last = [-1]

    def show(done: int, total: int) -> None:
        pct = int(done * 100 / total) if total else 0
        if pct != last[0]:
            last[0] = pct
            sys.stdout.write(f"\r  {dest.name}  {human(done)} / {human(total)}  {pct}%")
            sys.stdout.flush()

    try:
        download_file(url, Path(dest), on_progress=show)
    except DownloadError as exc:
        raise SystemExit(f"download failed: {url}\n  {exc}") from exc
    sys.stdout.write("\n")


def _check_members(tf: tarfile.TarFile, root: Path) -> None:
    """Refuse archive members that would be written outside ``root``."""
    root_abs = os.path.abspath(root)
    for m in tf.getmembers():
        name = m.name.replace("\\", "/")
        if name.startswith("/") or os.path.isabs(name) or (
                len(name) > 1 and name[1] == ":" and name[0].isalpha()):
            raise DownloadError(f"refusing archive member with absolute path: {m.name!r}")
        if ".." in name.split("/"):
            raise DownloadError(f"refusing archive member with '..': {m.name!r}")
        if m.issym() or m.islnk():
            link = (m.linkname or "").replace("\\", "/")
            if link.startswith("/") or os.path.isabs(link) or ".." in link.split("/"):
                raise DownloadError(f"refusing archive link that escapes: {m.name!r} -> {m.linkname!r}")
        try:
            (Path(root_abs) / name).resolve().relative_to(Path(root_abs).resolve())
        except (ValueError, OSError):
            raise DownloadError(f"refusing archive member resolving outside target: {m.name!r}") from None


def extract_tarball(tar: Path, root: Path) -> None:
    """Legacy extraction into ``root`` after validating every member path."""
    with tarfile.open(tar, "r:bz2") as tf:
        _check_members(tf, root)
        try:
            tf.extractall(root, filter="data")
        except TypeError:
            print("[models] warning: this Python lacks tarfile extraction filters; "
                  "extracting with validated member paths only")
            tf.extractall(root)


def whisper_model_dir(name: str, models_root: str | Path | None = None) -> Path:
    spec = model_catalog.get_whisper_spec(name)
    root = Path(models_root) if models_root is not None else target_dir("models")
    return root / spec.install_relpath


def whisper_ok(root: Path, name: str) -> bool:
    """Compatibility presence check; complete means every pinned file has its size."""
    spec = model_catalog.get_whisper_spec(name)
    candidates = [
        root / "models" / spec.install_relpath,
        root / spec.install_relpath,
        Path(os.environ.get("APPDATA", "")) / "LANlisten" / "models" / spec.install_relpath,
    ]
    # Previously default large-v3 was written one level too high; read it if complete.
    if name == "large-v3":
        candidates.insert(1, root / "models" / "snapshots" / spec.revision)
    for candidate in candidates:
        try:
            if candidate.is_dir() and not spec.missing_files(candidate):
                return True
        except OSError:
            continue
    return False


def download_whisper(which: str, check: bool) -> None:
    spec = model_catalog.get_whisper_spec(which)
    snap = whisper_model_dir(which)
    missing = spec.missing_files(snap)
    if not missing:
        print(f"whisper {which}: already present")
        return
    print(f"whisper {which}: {spec.repo}@{spec.revision[:12]}  ->  {snap}")
    if check:
        print("  missing: " + ", ".join(missing))
        return
    for item in spec.files:
        if item.name not in missing:
            continue
        dest = snap / item.name
        if dest.exists():
            # The old flow could leave a truncated direct destination; it is not
            # resumable as .part and fails a pinned size expectation.
            dest.unlink(missing_ok=True)
        print(f"  {item.name} ({human(item.size_bytes)})")
        fetch(spec.file_url(item.name), dest)
        verify_sha256(dest, f"whisper:{spec.repo}/{item.name}")


def sherpa_ok(name: str) -> bool:
    for base in (repo_root() / "models-asr", repo_root(), repo_root() / "models"):
        if (base / name).is_dir():
            return True
    return False


def download_sherpa(check: bool) -> None:
    """Legacy offline packages. Streaming models are opt-in via model_wizard."""
    root = target_dir("models-asr")
    for name in SHERPA_PACKAGES:
        if sherpa_ok(name):
            print(f"{name}: already present")
            continue
        print(f"{name}")
        if check:
            continue
        tar = root / f"{name}.tar.bz2"
        fetch(SHERPA_BASE + f"{name}.tar.bz2", tar)
        verify_sha256(tar, f"sherpa:{name}.tar.bz2")
        print("  extracting...")
        extract_tarball(tar, root)
        tar.unlink(missing_ok=True)


def _print_progress(event: Any) -> None:
    if event.phase in ("pull", "download", "extract", "verify"):
        if event.total:
            text = f"{event.completed}/{event.total} ({event.percent:.0f}%)"
        else:
            text = f"{event.completed or ''}"
        tail = f" {event.message}" if event.message else ""
        label = f"{event.item}/{event.message}" if event.phase == "download" and event.message else event.item
        sys.stdout.write(f"\r[{event.component}] {label} {event.phase} {text}{tail if event.phase != 'download' else ''}   ")
        sys.stdout.flush()
        if event.phase in ("done", "error", "cancelled", "finished"):
            sys.stdout.write("\n")
    elif event.phase in ("done", "error", "cancelled", "finished"):
        sys.stdout.write(f"\n[{event.component}] {event.item}: {event.phase} {event.message}\n")
        sys.stdout.flush()


def _run_wizard_cli(args: argparse.Namespace) -> int:
    import json
    from model_wizard import CancelToken, run_wizard

    streaming: Any = ()
    wanted: list[str] = []
    for chunk in args.streaming or []:
        wanted.extend(p.strip() for p in chunk.split(",") if p.strip())
    if any(x.lower() == "all" for x in wanted):
        streaming = True
    else:
        streaming = tuple(wanted)
    try:
        result = run_wizard(
            args.profile or "auto",
            ollama_base=args.ollama_base,
            models_root=None, sherpa_root=None,
            dry_run=bool(args.dry_run or args.check),
            include_offline=not args.skip_sherpa,
            include_whisper=not args.skip_whisper,
            streaming=streaming,
            token=CancelToken(),
            on_progress=None if args.json else _print_progress,
        )
    except ValueError as exc:
        print(f"model setup: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"\nprofile: {result.profile}")
        for action in result.actions:
            print(f"  {action.component:10} {action.item}: {action.status} {action.message or ''}".rstrip())
        print(f"status: {result.status}" + (f" ({result.error})" if result.error else ""))
    return 0 if result.ok else (130 if result.status == "cancelled" else 1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download LANlisten ASR models")
    ap.add_argument("--whisper", default="large-v3", choices=sorted(WHISPER_REPOS))
    ap.add_argument("--skip-whisper", action="store_true")
    ap.add_argument("--skip-sherpa", action="store_true")
    ap.add_argument("--check", action="store_true", help="only report what is missing")
    ap.add_argument("--wizard", action="store_true",
                    help="one-click: detect hardware, plan/pull translation + selected ASR + offline sherpa")
    ap.add_argument("--profile", choices=["auto", "cpu", "low-vram", "gpu-mid", "gpu-high"],
                    default=None, help="forces a wizard tier; implies --wizard")
    ap.add_argument("--dry-run", action="store_true", help="wizard plan only; no download or pull")
    ap.add_argument("--json", action="store_true", help="wizard result as one JSON object")
    ap.add_argument("--ollama-base", default=None, help="wizard Ollama URL (default: config ollama_base)")
    ap.add_argument("--streaming", action="append", default=[], metavar="NAME[,NAME|all]",
                    help="wizard opt-in streaming sherpa models; default none")
    args = ap.parse_args()

    if args.wizard or args.profile is not None:
        return _run_wizard_cli(args)

    if not args.skip_whisper:
        download_whisper(args.whisper, args.check or args.dry_run)
    if not args.skip_sherpa:
        download_sherpa(args.check or args.dry_run)
    print("\ndone. run: python LANlisten.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
