#!/usr/bin/env python3
"""Independently audit a built LANlisten release directory (stdlib only).

This does not run PyInstaller or Inno. It verifies files that already exist:
SHA256SUMS.txt, the portable ZIP's contents and CRC, the default model-weight
allowlist, and (when requested) the Inno Setup output. Exit 1 on any problem.

Usage:
  python scripts/check_dist.py release
  python scripts/check_dist.py release --installer --version 1.0.0
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import re
import stat
import sys
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SHA_NAME = "SHA256SUMS.txt"
VERSION = r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
ZIP_RE = re.compile(rf"^LANlisten-(?P<version>{VERSION})-windows-x64-(?P<variant>portable|slim)\.zip$")
MANIFEST_RE = re.compile(r"^([0-9a-f]{64})  ([A-Za-z0-9][A-Za-z0-9._+-]*)$")
RUNTIME_VAD = "LANlisten/_internal/faster_whisper/assets/silero_vad_v6.onnx"
RUNTIME_DATASET = "LANlisten/_internal/onnxruntime/datasets/"
WEIGHT_SUFFIXES = {".onnx", ".pt", ".pth", ".bin", ".ckpt", ".safetensors", ".gguf", ".mlmodel", ".tflite", ".h5", ".pb", ".npz", ".npy"}
# The optional speaker embedder is the only ASR-adjacent weight permitted in the
# default package; its name is pinned here so an accidental swap is caught.
ALLOWED_SPEAKER_MODEL = "LANlisten/_internal/models-speaker/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
CUDA_RUNTIME_DLLS = {
    "cublas64_12.dll", "cublasLt64_12.dll", "nvblas64_12.dll",
    "cudnn64_9.dll", "cudnn_adv64_9.dll", "cudnn_cnn64_9.dll",
    "cudnn_engines_precompiled64_9.dll", "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_engines_tensor_ir64_9.dll", "cudnn_ext64_9.dll", "cudnn_graph64_9.dll",
    "cudnn_heuristic64_9.dll", "cudnn_ops64_9.dll",
    "cudart64_12.dll", "nvrtc64_120_0.dll", "nvrtc64_120_0.alt.dll",
    "nvrtc-builtins64_129.dll",
}
CUDA_RUNTIME_SLIM = {"cublas64_12.dll", "cublasLt64_12.dll"}
REQUIRED_BASE = {
    "LANlisten/LANlisten.exe", "LANlisten/START-HERE.txt", "LANlisten/README.md",
    "LANlisten/LICENSE", "LANlisten/THIRD_PARTY_NOTICES.md", "LANlisten/docs/release.zh-CN.md",
    "LANlisten/licenses/README.md", "LANlisten/licenses/faster-whisper/LICENSE",
    "LANlisten/licenses/pystray/COPYING", "LANlisten/licenses/pystray/COPYING.LGPL",
    "LANlisten/licenses/libsndfile/COPYING", "LANlisten/licenses/libsndfile/soundfile-LICENSE",
    "LANlisten/licenses/silero-vad/LICENSE",
    "LANlisten/licenses/nvidia-cuda/License.txt", "LANlisten/licenses/nvidia-cudnn/LICENSE",
}


class AuditError(RuntimeError):
    pass


def need(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(release: Path) -> dict[str, Path]:
    manifest = release / SHA_NAME
    need(manifest.is_file() and not manifest.is_symlink(), f"Missing regular checksum manifest: {manifest}")
    raw = manifest.read_bytes()
    need(raw and not raw.startswith(b"\xef\xbb\xbf"), "SHA256SUMS.txt must be non-empty UTF-8 without BOM")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise AuditError(f"SHA256SUMS.txt is not UTF-8: {e}") from None
    need("\r" not in text, "SHA256SUMS.txt uses non-canonical CRLF line endings")
    lines = text.splitlines()
    need(lines, "SHA256SUMS.txt has no entries")
    listed: dict[str, Path] = {}
    for number, line in enumerate(lines, 1):
        m = MANIFEST_RE.fullmatch(line)
        need(m is not None, f"Malformed checksum line {number}: {line!r}")
        name = m.group(2)
        need(name not in (SHA_NAME, ".", "..") and name not in listed, f"Invalid or duplicate manifest name: {name!r}")
        artifact = release / name
        need(artifact.is_file() and not artifact.is_symlink(), f"Manifest artifact is missing or a symlink: {name}")
        need(artifact.stat().st_size > 0, f"Manifest artifact is empty: {name}")
        actual = digest(artifact)
        need(actual == m.group(1), f"SHA-256 mismatch for {name}: manifest={m.group(1)} actual={actual}")
        listed[name] = artifact
        print(f"OK  sha256 {actual}  {name}")
    actual_names = {p.name for p in release.iterdir() if p.is_file() and not p.is_symlink()}
    need(not any(p.is_symlink() for p in release.iterdir()), "release directory contains a symlink")
    need(set(listed) == actual_names - {SHA_NAME}, "release directory files do not exactly match checksum manifest: " + ", ".join(sorted((actual_names - {SHA_NAME}) ^ set(listed))))
    return listed


def check_zip(path: Path) -> tuple[str, str]:
    m = ZIP_RE.fullmatch(path.name)
    need(m is not None, f"Unexpected portable archive name: {path.name}")
    version = m.group("version")
    variant = "slim" if m.group("variant") == "slim" else "full"
    cuda_required = CUDA_RUNTIME_SLIM if variant == "slim" else CUDA_RUNTIME_DLLS
    required = REQUIRED_BASE | {f"LANlisten/cuda/{name}" for name in cuda_required}
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        need(len(infos) > 10, "Portable ZIP is unexpectedly small")
        names = [info.filename for info in infos]
        need(len(names) == len(set(names)), "Portable ZIP contains duplicate entries")
        need(not zf.comment, "Portable ZIP contains an unexpected archive comment")
        for info in infos:
            name = info.filename
            parts = PurePosixPath(name).parts
            need(not info.is_dir() and not name.endswith("/") and "\\" not in name and not name.startswith("/"), f"Unsafe or non-regular ZIP entry: {name!r}")
            need(":" not in name and not name.startswith("~") and not any(p in ("", ".", "..") for p in parts) and PurePosixPath(name).as_posix() == name, f"Non-canonical ZIP path: {name!r}")
            need(info.flag_bits & 0x1 == 0, f"Encrypted ZIP entry: {name}")
            need(stat.S_ISREG((info.external_attr >> 16) & 0xFFFF), f"ZIP entry lacks regular-file mode: {name}")
            # setuptools/certifi/httpx ship these zero-byte packaging markers.
            # They are valid payload metadata, not truncated executables/data.
            need(
                info.file_size > 0 or Path(name).name in {"py.typed", "REQUESTED"},
                f"Unexpected empty file in portable ZIP: {name}",
            )
            lower = tuple(p.lower() for p in parts)
            need("models-asr" not in lower, f"Default package contains a models-asr path: {name}")
            need(not name.startswith(RUNTIME_DATASET), f"ONNX Runtime datasets were collected unexpectedly: {name}")
            need(not any(p in (".git", ".github", ".venv", "__pycache__", ".pytest_cache") for p in parts), f"Development metadata in ZIP: {name}")
            if (name not in (RUNTIME_VAD, ALLOWED_SPEAKER_MODEL) and Path(name).suffix.lower() in WEIGHT_SUFFIXES) or Path(name).name.lower() in {"model.bin", ".env"}:
                raise AuditError(f"Default package contains an unexpected weight or secret-like file: {name}")
        actual_cuda = {name[len("LANlisten/cuda/"):] for name in names if name.startswith("LANlisten/cuda/")}
        missing = sorted(required - set(names))
        need(not missing, "Portable ZIP omits required files: " + ", ".join(missing))
        extra_cuda = sorted(actual_cuda - cuda_required)
        need(not extra_cuda, f"{variant} portable ZIP contains unexpected CUDA payload files: " + ", ".join(extra_cuda))
        if variant == "slim":
            # ctranslate2's own wheel ships this tiny loader next to its native
            # module.  It is not one of the removed cuDNN compute libraries.
            bundled_loader = "LANlisten/_internal/ctranslate2/cudnn64_9.dll"
            stray = sorted(name for name in names if Path(name).name in CUDA_RUNTIME_DLLS - CUDA_RUNTIME_SLIM and name != bundled_loader)
            need(not stray, "slim portable ZIP contains excluded CUDA DLLs outside cuda/: " + ", ".join(stray))
        need(RUNTIME_VAD in names, "Portable ZIP omits the approved Silero VAD runtime asset")
        bad = zf.testzip()
        need(bad is None, f"ZIP CRC verification failed for {bad}")
        start = zf.read("LANlisten/START-HERE.txt").decode("utf-8-sig")
        need("\ufffd" not in start and "LANlisten" in start, "START-HERE.txt is not readable UTF-8 guidance")
        if "RELEASE_MODEL_SETUP_PENDING" in (ROOT / "docs" / "release.zh-CN.md").read_text(encoding="utf-8"):
            need("You should be able to skip all model downloads" not in start and "MODEL SETUP STATUS" in start, "START-HERE.txt overclaims the pending first-run flow")
            print("NOTE: first-run model setup is marked pending; package is a preview, not a completed onboarding release.")
        print(f"OK  zip CRC + names + docs + {len(cuda_required)} CUDA runtime DLLs ({variant}): {path.name} ({len(names)} regular files; no ASR weights; only approved runtime ONNX)")
        return version, variant


def check_installer(release: Path, listed: dict[str, Path], version: str) -> None:
    prefix = f"LANlisten-Setup-{version}"
    setup = release / f"{prefix}.exe"
    need(setup.name in listed, f"Installer missing from checksum manifest: {setup.name}")
    slices = sorted(p.name for p in release.iterdir() if re.fullmatch(rf"{re.escape(prefix)}-[0-9]+\.bin", p.name))
    for name in slices:
        need(name in listed, f"Installer payload slice is not checksummed: {name}")
    numbers = sorted(int(re.search(r"-([0-9]+)\.bin$", name).group(1)) for name in slices)
    need(numbers in (list(range(1, len(numbers) + 1)), []), f"Installer slice numbering has gaps: {numbers}")
    expected = {setup.name, f"LANlisten-{version}-windows-x64-portable.zip"}
    need(expected <= set(listed), "Release is missing required EXE/ZIP checksum entries")
    need(all(n in expected or n in slices for n in listed), "Installer release directory contains an unexpected asset")
    print(f"OK  installer outputs present and checksummed: {setup.name} plus {len(slices)} payload slice(s)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("release_dir", nargs="?", default=str(ROOT / "release"))
    parser.add_argument("--installer", action="store_true", help="require the Inno Setup EXE (and optional .bin slices) in the audited release")
    parser.add_argument("--version", help="expected SemVer; otherwise inferred from the one portable ZIP")
    args = parser.parse_args(argv)
    release = Path(args.release_dir).resolve()
    try:
        need(release.is_dir(), f"Release directory does not exist: {release}")
        listed = check_manifest(release)
        zips = [p for p in release.iterdir() if p.is_file() and ZIP_RE.fullmatch(p.name)]
        need(len(zips) == 1, f"Expected exactly one portable ZIP, found {len(zips)}")
        version, variant = check_zip(zips[0])
        if args.version is not None:
            need(args.version == version, f"Expected version {args.version}, archive is {version}")
        if args.installer:
            need(variant == "full", "The slim portable variant has no installer; audit the full release for --installer")
            check_installer(release, listed, version)
        else:
            need(not any(p.name.startswith("LANlisten-Setup-") for p in release.iterdir()), "Installer outputs are present; pass --installer to audit them too")
        print(f"PASS release audit: version {version}, variant {variant}, {len(listed)} checksum(s), {len(zips)} portable ZIP")
        return 0
    except (AuditError, zipfile.BadZipFile, OSError) as e:
        print(f"check_dist.py: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
