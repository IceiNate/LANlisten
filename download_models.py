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
        print("  extracting...")
        with tarfile.open(tar, "r:bz2") as tf:
            tf.extractall(root)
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
