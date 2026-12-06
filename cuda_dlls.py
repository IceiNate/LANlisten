"""Add pip-installed NVIDIA CUDA runtime DLL directories to the search path.

This module must be imported before ctranslate2 / faster_whisper.
"""
from __future__ import annotations

import os
import site
import sys
import sysconfig
from pathlib import Path

_ADDED: list[str] = []


def _site_dirs() -> list[Path]:
    cands = []
    # After PyInstaller packaging, nvidia/*/bin is unpacked under _MEIPASS
    base = getattr(sys, "_MEIPASS", None)
    if base:
        cands.append(Path(base))
    for p in {sysconfig.get_paths().get("purelib"), sysconfig.get_paths().get("platlib")}:
        if p:
            cands.append(Path(p))
    try:
        cands += [Path(p) for p in site.getsitepackages()]
    except Exception:
        pass
    try:
        cands.append(Path(site.getusersitepackages()))
    except Exception:
        pass
    out, seen = [], set()
    for c in cands:
        if c and c.exists() and str(c) not in seen:
            seen.add(str(c))
            out.append(c)
    return out


def _extra_dirs() -> list[Path]:
    """CUDA directories shipped with the package (cuda\\ next to the exe, or _MEIPASS\\cuda)."""
    out = []
    try:
        if getattr(sys, "frozen", False):
            base = Path(sys.executable).resolve().parent
        else:
            base = Path(__file__).resolve().parent
        out.append(base / "cuda")
        mp = getattr(sys, "_MEIPASS", None)
        if mp:
            out.append(Path(mp) / "cuda")
    except Exception:  # noqa: BLE001
        pass
    return [d for d in out if d.is_dir()]


def add_cuda_dlls(verbose: bool = False) -> list[str]:
    if _ADDED:
        return _ADDED
    dirs: list[Path] = []
    for sd in _site_dirs():
        nv = sd / "nvidia"
        if nv.is_dir():
            for sub in nv.iterdir():
                for name in ("bin", "lib"):
                    d = sub / name
                    if d.is_dir():
                        dirs.append(d)
    dirs += _extra_dirs()
    # CUDA installations that may exist on the system
    for env in ("CUDA_PATH", "CUDA_HOME"):
        v = os.environ.get(env)
        if v and (Path(v) / "bin").is_dir():
            dirs.append(Path(v) / "bin")

    for d in dirs:
        try:
            os.add_dll_directory(str(d))
            _ADDED.append(str(d))
        except Exception:
            pass
    if dirs:
        # Also prepend to PATH for modules that use the legacy search order
        os.environ["PATH"] = os.pathsep.join([str(d) for d in dirs]) + os.pathsep + os.environ.get("PATH", "")
    if verbose:
        print(f"[cuda] 注册 DLL 目录 {len(_ADDED)} 个", flush=True)
        for d in _ADDED:
            print("  ", d, flush=True)
    return _ADDED


add_cuda_dlls(verbose=os.environ.get("LANLISTEN_CUDA_VERBOSE") == "1")

if __name__ == "__main__":
    for d in _ADDED:
        print(d)
    print("count:", len(_ADDED))
