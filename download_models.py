"""Download the ASR models LANlisten needs.

Everything lands next to this script (or into %APPDATA%\\LANlisten when the
folder is not writable), in the layout config.py already searches:

    models/models--Systran--faster-whisper-large-v3/snapshots/<hash>/model.bin
    models-asr/sherpa-onnx-zipformer-ja-en-reazonspeech-2025-01-17/
    models-asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/

Usage:
    python download_models.py            # fetch whatever is missing
    python download_models.py --whisper turbo   # smaller/faster Whisper
    python download_models.py --skip-whisper
    python download_models.py --check    # report only, download nothing
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

WHISPER_SNAP = "snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478"

WHISPER_REPOS = {
    "large-v3": "Systran/faster-whisper-large-v3",
    "turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "medium": "Systran/faster-whisper-medium",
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

# Integrity table: key -> expected sha256 (lowercase hex).
#
# Keys are qualified because the same file name shows up in several releases:
#   "whisper:<owner>/<repo>/<file>"  one entry per name in WHISPER_FILES
#   "sherpa:<package>.tar.bz2"       the release tarball, checked before extraction
#
# Digests computed 2026-12-06 from the upstream artifacts. The whisper large-v3
# `model.bin` digest was cross-checked against the sha256 Hugging Face publishes
# for that file (LFS oid 69f74147...), so the other entries from the same
# snapshot are trustworthy too.
#
# A missing key is recorded in the log, not enforced -- adding a model never
# breaks the download. If upstream re-uploads a file the mismatch is fatal on
# purpose: confirm the new artifact before editing this table.
SHA256: dict[str, str] = {
    # Systran/faster-whisper-large-v3 (WHISPER_SNAP snapshot)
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
    # sherpa-onnx "asr-models" release assets
    "sherpa:sherpa-onnx-zipformer-ja-en-reazonspeech-2025-01-17.tar.bz2":
        "dc03758608c0280e2cbcaac4597467ffcf846ae0b06436f1706738a11da86f5d",
    "sherpa:sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2":
        "f6b2a72ebcb1ac7a764d4cfccd886e6bcb2a95c4657c2199d0ba95ed4b9ea71a",
}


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
    raise SystemExit("No writable directory found for models.")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def verify_sha256(path: Path, key: str) -> None:
    """Check a finished download against SHA256; record the digest when unset."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    actual = h.hexdigest()
    expected = SHA256.get(key)
    if not expected:
        print(f"[models] {path.name} sha256={actual} (no digest configured for {key}, recording only)")
        return
    if actual.lower() != expected.strip().lower():
        print(f"[models] sha256 mismatch: {path.name}", file=sys.stderr)
        print(f"[models]   key      {key}", file=sys.stderr)
        print(f"[models]   expected {expected}", file=sys.stderr)
        print(f"[models]   actual   {actual}", file=sys.stderr)
        print("[models] The file was deleted. If upstream really replaced this "
              "artifact, verify it by hand and update SHA256 in download_models.py.",
              file=sys.stderr)
        path.unlink(missing_ok=True)
        sys.exit(1)
    print(f"[models] {path.name} sha256 ok")


def _check_members(tf: tarfile.TarFile, root: Path) -> None:
    """Refuse archive members that would be written outside ``root``."""
    root_abs = os.path.abspath(root)
    for m in tf.getmembers():
        # Normalise separators: some Windows archivers store backslashes.
        name = m.name.replace("\\", "/")
        if name.startswith("/") or os.path.isabs(name) or (
                len(name) > 1 and name[1] == ":" and name[0].isalpha()):
            raise SystemExit(f"refusing archive member with absolute path: {m.name!r}")
        if ".." in name.split("/"):
            raise SystemExit(f"refusing archive member with '..': {m.name!r}")
        if m.issym() or m.islnk():
            link = (m.linkname or "").replace("\\", "/")
            if link.startswith("/") or os.path.isabs(link) or ".." in link.split("/"):
                raise SystemExit(f"refusing archive link that escapes: {m.name!r} -> {m.linkname!r}")
        try:
            (Path(root_abs) / name).resolve().relative_to(Path(root_abs).resolve())
        except (ValueError, OSError):
            raise SystemExit(f"refusing archive member resolving outside target: {m.name!r}") from None


def extract_tarball(tar: Path, root: Path) -> None:
    """Extract ``tar`` into ``root`` after validating every member path."""
    with tarfile.open(tar, "r:bz2") as tf:
        _check_members(tf, root)
        try:
            tf.extractall(root, filter="data")
        except TypeError:
            # Python < 3.11.4 has no extraction filters; the members are already
            # path-validated above, so fall back and say so out loud.
            print("[models] warning: this Python lacks tarfile extraction filters; "
                  "extracting with validated member paths only")
            tf.extractall(root)


def fetch(url: str, dest: Path) -> None:
    """Download with a simple progress line and resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "LANlisten-setup"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"download failed: {url}\n  {e}") from e

    total = int(resp.headers.get("Content-Length") or 0) + have
    mode = "ab" if have and resp.status == 206 else "wb"
    if mode == "wb":
        have = 0
    done = have
    last = -1
    with open(dest, mode) as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            pct = int(done * 100 / total) if total else 0
            if pct != last:
                last = pct
                sys.stdout.write(f"\r  {dest.name}  {human(done)} / {human(total)}  {pct}%")
                sys.stdout.flush()
    sys.stdout.write("\n")


def whisper_ok(root: Path, name: str) -> bool:
    return (root / "models" / WHISPER_SNAP / "model.bin").exists()


def download_whisper(which: str, check: bool) -> None:
    repo = WHISPER_REPOS[which]
    root = target_dir("models")
    snap = root / WHISPER_SNAP
    if whisper_ok(repo_root(), which):
        print(f"whisper {which}: already present")
        return
    print(f"whisper {which}: {repo}  ->  {snap}")
    if check:
        return
    for fn in WHISPER_FILES:
        url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
        dest = snap / fn
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  {fn}: already present")
            continue
        print(f"  {fn}")
        fetch(url, dest)
        verify_sha256(dest, f"whisper:{repo}/{fn}")


def sherpa_ok(name: str) -> bool:
    for base in (repo_root() / "models-asr", repo_root(), repo_root() / "models"):
        if (base / name).is_dir():
            return True
    return False


def download_sherpa(check: bool) -> None:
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Download LANlisten ASR models")
    ap.add_argument("--whisper", default="large-v3", choices=sorted(WHISPER_REPOS))
    ap.add_argument("--skip-whisper", action="store_true")
    ap.add_argument("--skip-sherpa", action="store_true")
    ap.add_argument("--check", action="store_true", help="only report what is missing")
    args = ap.parse_args()

    if not args.skip_whisper:
        download_whisper(args.whisper, args.check)
    if not args.skip_sherpa:
        download_sherpa(args.check)

    print("\ndone. run: python LANlisten.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
