"""Cheap, dependency-free hardware probe used by the LANlisten setup wizard.

Only the standard library is used.  In particular this module deliberately does
not import torch / faster-whisper: detection must be fast enough for a GUI
worker and must also work in the frozen executable before any ASR backend is
loaded.

``detect()`` is read-only.  Every probe can be replaced by passing a mapping to
``detect(probes={...})``; this is how the boundary/fallback tests run without
NVIDIA hardware or a particular Windows version.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Mapping

MiB = 1024 * 1024
GiB = 1024 * MiB


@dataclass(frozen=True)
class HardwareInfo:
    """A JSON-friendly snapshot.  Unknown measurements are ``None``, not zero."""

    gpu_name: str | None = None
    vram_mb: int | None = None
    free_vram_mb: int | None = None
    gpu_driver: str | None = None
    cpu_name: str | None = None
    physical_cores: int | None = None
    logical_cores: int | None = None
    ram_total_mb: int | None = None
    ram_available_mb: int | None = None
    disk_free_gb: float | None = None
    warnings: tuple[str, ...] = ()

    @property
    def has_nvidia_gpu(self) -> bool:
        return bool(self.gpu_name and self.vram_mb is not None and self.vram_mb > 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


def _positive_int(value: Any) -> int | None:
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n > 0 else None


def _run_nvidia_smi(runner: Callable[..., Any] | None = None) -> tuple[list[dict[str, Any]], str | None]:
    """Return parsed GPUs and an optional diagnostic.  Never raises."""
    run = runner or subprocess.run
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 4,
        "check": False,
    }
    # Avoid a console flash when launched from a windowed/frozen executable.
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        try:
            proc = run(cmd, **kwargs)
        except TypeError as exc:
            # A test double may implement only the original (timeout, capture_output, text).
            if "creationflags" not in str(exc) and "unexpected keyword" not in str(exc):
                raise
            kwargs.pop("creationflags", None)
            proc = run(cmd, **kwargs)
    except (FileNotFoundError, PermissionError, OSError):
        # Most commonly: this is a machine without the NVIDIA driver/tool.
        return [], None
    except subprocess.TimeoutExpired:
        return [], "nvidia-smi timed out; VRAM unknown"
    except Exception as exc:  # noqa: BLE001 - detection must never take the app down
        return [], f"nvidia-smi probe failed: {type(exc).__name__}"

    if getattr(proc, "returncode", 1) != 0:
        return [], "nvidia-smi returned an error; VRAM unknown"
    output = getattr(proc, "stdout", "") or ""
    if isinstance(output, bytes):
        output = output.decode("utf-8", "replace")
    gpus: list[dict[str, Any]] = []
    for raw in output.splitlines():
        if not raw.strip():
            continue
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 3:
            continue
        name = parts[0]
        total = _positive_int(parts[1])
        free = _positive_int(parts[2]) if len(parts) > 2 else None
        driver = parts[3] if len(parts) > 3 and parts[3] else None
        if name and total is not None:
            gpus.append({"name": name, "vram_mb": total,
                         "free_vram_mb": free, "driver": driver})
    if not gpus:
        return [], "nvidia-smi returned no usable GPU rows"
    return gpus, None


def _windows_memory() -> tuple[int | None, int | None]:
    """Total/available physical RAM in MiB via kernel32 (no WMI/PowerShell)."""
    if os.name != "nt":
        return None, None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        fn = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
        fn.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
        fn.restype = wintypes.BOOL
        if not fn(ctypes.byref(stat)):
            return None, None
        return (int(stat.ullTotalPhys // MiB) or None,
                int(stat.ullAvailPhys // MiB) or None)
    except Exception:  # noqa: BLE001 - e.g. restricted API on an unusual build
        return None, None


def _windows_physical_cores() -> int | None:
    """Count physical packages' cores without requiring psutil.

    GetLogicalProcessorInformationEx(RelationProcessorCore) returns one record
    per physical core (SMT siblings share a record on Windows 7+).
    """
    if os.name != "nt":
        return None
    try:
        fn = ctypes.WinDLL("kernel32", use_last_error=True).GetLogicalProcessorInformationEx
        fn.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
        fn.restype = wintypes.BOOL
        for capacity in (1024 * 64, 1024 * 1024):
            buf = ctypes.create_string_buffer(capacity)
            size = wintypes.DWORD(capacity)
            if not fn(0, ctypes.cast(buf, ctypes.c_void_p), ctypes.byref(size)):
                # ERROR_INSUFFICIENT_BUFFER = 122; retry with the reported size.
                if ctypes.get_last_error() == 122 and capacity != 1024 * 1024:
                    continue
                return None
            raw = bytes(buf[:min(size.value, capacity)])
            offset = 0
            count = 0
            while offset + 8 <= len(raw):
                # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX:
                # DWORD Relationship; DWORD Size; variable-length union.
                _relationship, entry_size = _unpack("II", raw, offset)
                if entry_size < 8 or offset + entry_size > len(raw):
                    return None
                count += 1
                offset += entry_size
            return count or None
    except Exception:  # noqa: BLE001
        return None
    return None


def _unpack(fmt: str, raw: bytes, offset: int) -> tuple[int, ...]:
    import struct
    return struct.unpack_from("<" + fmt, raw, offset)


def _windows_cpu_name() -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
        return " ".join(str(value).split()) or None
    except Exception:  # noqa: BLE001
        return None


def _safe_probe(name: str, fn: Callable[[], Any], warnings: list[str]) -> Any:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"{name} probe failed: {type(exc).__name__}")
        return None


def _coerce_gpu(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, GpuInfo):
        return {"name": value.name, "vram_mb": value.vram_mb,
                "free_vram_mb": value.free_vram_mb, "driver": value.driver}
    if isinstance(value, Mapping):
        name = value.get("name") or value.get("gpu_name")
        total = value.get("vram_mb", value.get("memory_total_mb"))
        if name and total is not None:
            return {"name": str(name), "vram_mb": _positive_int(total),
                    "free_vram_mb": _positive_int(value.get("free_vram_mb")),
                    "driver": value.get("driver") or value.get("gpu_driver")}
        return None
    if isinstance(value, (list, tuple)):
        return _coerce_gpu(value[0]) if value else None
    raise TypeError("gpu probe must return a mapping, GpuInfo, list, or None")


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_mb: int | None
    free_vram_mb: int | None = None
    driver: str | None = None


def detect(probes: Mapping[str, Callable[[], Any]] | None = None, *,
           nvidia_smi_runner: Callable[..., Any] | None = None,
           disk_path: str | os.PathLike[str] | None = None) -> HardwareInfo:
    """Detect the machine cheaply.  This function never raises on probe failure.

    Injectable ``probes`` keys (all optional):
      gpu -> GpuInfo / {"name","vram_mb","free_vram_mb","driver"} / list / None
      cpu_name, physical_cores, logical_cores, memory -> (total_mb, avail_mb),
      disk_free_gb -> float.  Missing keys use the real Windows probes.
    """
    probes = dict(probes or {})
    warnings: list[str] = []

    if "gpu" in probes and nvidia_smi_runner is None:
        raw_gpu = _safe_probe("gpu", probes["gpu"], warnings)
        gpu = _coerce_gpu(raw_gpu)
    else:
        gpus, note = _run_nvidia_smi(nvidia_smi_runner)
        if note:
            warnings.append(note)
        # A laptop with hybrid graphics: choose the GPU with the most VRAM.
        gpu = max(gpus, key=lambda g: int(g.get("vram_mb") or 0), default=None)

    logical_raw = probes.get("logical_cores", lambda: os.cpu_count())
    logical = _positive_int(_safe_probe("logical_cores", logical_raw, warnings))
    if logical is None and "logical_cores" not in probes:
        logical = _positive_int(os.environ.get("NUMBER_OF_PROCESSORS"))

    physical = None
    if "physical_cores" in probes:
        physical = _positive_int(_safe_probe("physical_cores", probes["physical_cores"], warnings))
    else:
        physical = _windows_physical_cores()
        if physical is None and logical is not None:
            # Safe lower-bound fallback; unknown SMT is preferable to guessing wrong.
            physical = None

    cpu_name = None
    if "cpu_name" in probes:
        cpu_name = _safe_probe("cpu_name", probes["cpu_name"], warnings)
    else:
        cpu_name = _windows_cpu_name()
        if not cpu_name:
            try:
                cpu_name = os.environ.get("PROCESSOR_IDENTIFIER") or os.environ.get("PROCESSOR_ARCHITECTURE")
            except Exception:  # noqa: BLE001
                cpu_name = None
    if isinstance(cpu_name, bytes):
        cpu_name = cpu_name.decode("utf-8", "replace")
    if cpu_name is not None:
        cpu_name = str(cpu_name).strip() or None

    total_ram = avail_ram = None
    if "memory" in probes:
        mem = _safe_probe("memory", probes["memory"], warnings)
        if isinstance(mem, Mapping):
            total_ram = _positive_int(mem.get("total_mb", mem.get("total")))
            avail_ram = _positive_int(mem.get("available_mb", mem.get("available")))
        elif isinstance(mem, (tuple, list)) and len(mem) >= 2:
            total_ram, avail_ram = _positive_int(mem[0]), _positive_int(mem[1])
    else:
        total_ram, avail_ram = _windows_memory()
        if total_ram is None and os.name != "nt":
            total_ram, avail_ram = _posix_memory()

    disk_free = None
    if "disk_free_gb" in probes:
        value = _safe_probe("disk_free_gb", probes["disk_free_gb"], warnings)
        try:
            disk_free = round(float(value), 2) if value is not None else None
        except (TypeError, ValueError):
            disk_free = None
    else:
        try:
            path = Path(disk_path) if disk_path else Path(__file__).resolve().parent
            # If running from a read-only/removable build, still ask the drive.
            disk_free = round(shutil.disk_usage(path).free / GiB, 2)
        except Exception:  # noqa: BLE001
            disk_free = None

    return HardwareInfo(
        gpu_name=(gpu or {}).get("name") or None,
        vram_mb=_positive_int((gpu or {}).get("vram_mb")),
        free_vram_mb=_positive_int((gpu or {}).get("free_vram_mb")),
        gpu_driver=(gpu or {}).get("driver") or None,
        cpu_name=cpu_name,
        physical_cores=physical,
        logical_cores=logical,
        ram_total_mb=total_ram,
        ram_available_mb=avail_ram,
        disk_free_gb=disk_free,
        warnings=tuple(warnings),
    )


def _posix_memory() -> tuple[int | None, int | None]:
    """Small fallback for tests/dev on Linux/macOS; Windows never uses it."""
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    info[key] = int(rest.strip().split()[0]) // 1024
        return info.get("MemTotal"), info.get("MemAvailable")
    except Exception:  # noqa: BLE001
        return None, None


if __name__ == "__main__":
    print(json.dumps(detect().to_dict(), ensure_ascii=False, indent=2))
