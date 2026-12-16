#!/usr/bin/env python3
"""Launch the extracted, model-free portable build in an isolated profile.

Windows only; stdlib only. Does not install the app or touch the user's real
%APPDATA%. Network proxies point at a closed local port to make an accidental
model download fail instead of pulling gigabytes in CI. Default launch args
are `--seconds 6`, the app's existing finite-run switch. No transcript is
created in this fresh profile, so there is nothing to keep during shutdown.

Usage:
  python scripts/smoke_portable.py release
  python scripts/smoke_portable.py release --zip path/to/portable.zip --timeout 45
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = "LANlisten"
BUNDLED_VAD = f"{PAYLOAD}/_internal/faster_whisper/assets/silero_vad_v6.onnx"


class SmokeFailure(RuntimeError):
    pass


def require_gui_archive(path: Path) -> None:
    if not path.is_file():
        raise SmokeFailure(f"Portable archive not found: {path}")
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        required = {f"{PAYLOAD}/LANlisten.exe", f"{PAYLOAD}/START-HERE.txt", BUNDLED_VAD}
        if not required <= names:
            raise SmokeFailure("Archive does not contain the expected LANlisten payload")
        if any("models-asr" in PurePosixPath(n).parts for n in names):
            raise SmokeFailure("Refusing to smoke a package that contains models-asr")
        if len(names) > 20000:
            raise SmokeFailure("Unexpectedly many files in preview archive")
        total = sum(i.file_size for i in zf.infolist())
        if total > 4 * 1024 ** 3:
            raise SmokeFailure("Preview archive expands beyond the 4 GiB smoke-test budget")
        for name in names:
            parts = PurePosixPath(name).parts
            if not name.startswith(PAYLOAD + "/") or name.endswith("/") or "\\" in name or any(p in ("", ".", "..") for p in parts):
                raise SmokeFailure(f"Unsafe archive path: {name!r}")


def tail(path: Path, limit: int = 3500) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return "(no output file)"
    text = data[-limit:].decode("utf-8", errors="replace").strip()
    return text or "(empty)"


def kill_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    # Only the process created here and its descendants. Never kill by image name.
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=15)
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=8)


def run_smoke(zip_path: Path, timeout: float, stable: float) -> None:
    if os.name != "nt":
        raise SmokeFailure("The Windows executable smoke test requires Windows.")
    require_gui_archive(zip_path)
    with tempfile.TemporaryDirectory(prefix="lanlisten-release-smoke-") as temp_name:
        temp = Path(temp_name)
        extracted = temp / "extract"
        extracted.mkdir()
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extracted)
        app_dir = extracted / PAYLOAD
        exe = app_dir / "LANlisten.exe"
        if not exe.is_file():
            raise SmokeFailure("LANlisten.exe was not extracted")
        roaming = temp / "profile-roaming"
        local = temp / "profile-local"
        temp_runtime = temp / "profile-temp"
        profile_user = temp / "profile-user"
        for folder in (roaming, local, temp_runtime, profile_user):
            folder.mkdir()
        output = temp / "launcher-output.bin"
        env = os.environ.copy()
        # Keep OS essentials; do not inherit any service credentials.
        for key in list(env):
            if key.upper() in {"LANLISTEN_API_KEY", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE"} or any(word in key.upper() for word in ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "CREDENTIAL")):
                env.pop(key, None)
        env.update({
            "APPDATA": str(roaming),
            "LOCALAPPDATA": str(local),
            "TEMP": str(temp_runtime),
            "TMP": str(temp_runtime),
            "USERPROFILE": str(profile_user),
            "HOME": str(profile_user),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "LANLISTEN_BUNDLE_MODELS": "0",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
        })
        # Remove duplicate spelling keys left by update above in case of odd casing.
        for key in list(env):
            if key.lower() == "no_proxy":
                env[key] = ""
        command = [str(exe), "--seconds", str(stable + 1)]
        created_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        started = time.monotonic()
        with output.open("wb") as stream:
            proc = subprocess.Popen(command, cwd=str(app_dir), env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, creationflags=created_flags)
            rc = None
            try:
                while time.monotonic() - started < timeout:
                    rc = proc.poll()
                    if rc is not None:
                        break
                    time.sleep(0.25)
                elapsed = time.monotonic() - started
                log_file = roaming / "LANlisten" / "LANlisten.log"
                if rc is not None:
                    if elapsed < stable:
                        raise SmokeFailure(f"Preview exited after only {elapsed:.1f}s (code {rc}); expected --seconds {stable + 1} to stay alive")
                    if rc != 0:
                        raise SmokeFailure(f"Preview exited unexpectedly with code {rc} after {elapsed:.1f}s")
                else:
                    raise SmokeFailure(f"Preview did not exit within {timeout:.0f}s; possible modal error/wizard or shutdown hang. See log below.")
                if not log_file.is_file():
                    raise SmokeFailure("Expected isolated profile log was not created: the packaged app did not reach normal startup logging.")
                text = log_file.read_text(encoding="utf-8", errors="replace")
                if "Traceback (most recent call last)" in text:
                    raise SmokeFailure("Packaged startup/shutdown logged a Python traceback.")
                if "[app] 异常退出" in text:
                    raise SmokeFailure("Packaged app reported an abnormal exit in its log.")
                if "[app] 已退出" not in text:
                    raise SmokeFailure("Packaged app did not log normal shutdown.")
                if not (roaming / "LANlisten").is_dir():
                    raise SmokeFailure("Isolated APPDATA profile was not used by the app")
                print(f"PASS portable smoke: native startup + shutdown, {elapsed:.1f}s, isolated profile only ({zip_path.name})")
                print("Log tail:\n" + tail(log_file, 1500))
            except SmokeFailure as error:
                if proc.poll() is None:
                    kill_tree(proc)
                print(f"Launcher output:\n{tail(output)}", file=sys.stderr)
                log_file = roaming / "LANlisten" / "LANlisten.log"
                if log_file.exists():
                    print(f"Isolated app log:\n{tail(log_file)}", file=sys.stderr)
                raise SmokeFailure(str(error)) from None
            finally:
                if proc.poll() is None:
                    kill_tree(proc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("release_dir", nargs="?", default=str(ROOT / "release"))
    parser.add_argument("--zip", type=Path, help="specific portable ZIP (default: the single matching archive in release_dir)")
    parser.add_argument("--timeout", type=float, default=40.0, help="seconds allowed for startup through clean exit")
    parser.add_argument("--stable", type=float, default=5.0, help="minimum expected lifetime (also sets --seconds stable+1)")
    args = parser.parse_args(argv)
    try:
        if args.timeout <= args.stable or args.stable < 2:
            raise SmokeFailure("--timeout must exceed --stable >= 2")
        if args.zip is not None:
            zip_path = args.zip.resolve()
        else:
            release = Path(args.release_dir).resolve()
            zips = sorted(set(release.glob("LANlisten-*-windows-x64-portable.zip")) | set(release.glob("LANlisten-*-windows-x64-slim.zip")))
            if len(zips) != 1:
                raise SmokeFailure(f"Expected one portable ZIP in {release}, found {len(zips)}")
            zip_path = zips[0]
        run_smoke(zip_path, args.timeout, args.stable)
        return 0
    except (SmokeFailure, OSError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
        print(f"smoke_portable.py: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
