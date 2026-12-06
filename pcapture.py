"""Process-scoped audio loopback capture (Windows 10 2004+ ActivateAudioInterfaceAsync / ProcessLoopback).

Captures only audio from the given process (or its process tree), not system
notifications or other applications. Needs Win10 20348+ / Win11; verified on 22631.
"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import (POINTER, Structure, Union, byref, c_int, c_int64,
                    c_ubyte, c_uint32, c_ushort, c_void_p, cast)
from ctypes import wintypes as W

from capture import FRAME, SR, _decimate

HRESULT = ctypes.c_long

AUDCLNT_SHAREMODE_SHARED = 0
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_STREAMFLAGS_EVENTCALLBACK = 0x00040000

AUDCLNT_BUFFERFLAGS_SILENT = 0x2

AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1
PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0
PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE = 1

VT_BLOB = 65
WAVE_FORMAT_IEEE_FLOAT = 0x0003


class GUID(Structure):
    _fields_ = [("Data1", c_uint32), ("Data2", c_ushort),
                ("Data3", c_ushort), ("Data4", c_ubyte * 8)]


def _guid(s: str) -> GUID:
    g = GUID()
    ctypes.oledll.ole32.CLSIDFromString(s, byref(g))
    return g


IID_IAudioClient = "{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}"
IID_IAudioCaptureClient = "{C8ADBD64-E71E-48a0-A4DE-185C395CD317}"
IID_IActivateAudioInterfaceAsyncOperation = "{72A22D78-CDE4-431D-B8CC-843A71199B6D}"
IID_IActivateAudioInterfaceCompletionHandler = "{41D949AB-9862-444A-80F6-C261334DA5EB}"
DEVICE_PROCESS_LOOPBACK = "VAD\\Process_Loopback"


class _PROC_PARAMS(Structure):
    _fields_ = [("TargetProcessId", c_uint32), ("ProcessTree", c_int)]


class _ACT_PARAMS_U(Union):
    _fields_ = [("ProcessLoopbackParams", _PROC_PARAMS)]


class AUDIOCLIENT_ACTIVATION_PARAMS(Structure):
    _fields_ = [("ActivationType", c_int), ("u", _ACT_PARAMS_U)]


class WAVEFORMATEX(Structure):
    _fields_ = [("wFormatTag", c_ushort), ("nChannels", c_ushort),
                ("nSamplesPerSec", c_uint32), ("nAvgBytesPerSec", c_uint32),
                ("nBlockAlign", c_ushort), ("wBitsPerSample", c_ushort),
                ("cbSize", c_ushort)]


class _BLOB(Structure):
    _fields_ = [("cbSize", c_uint32), ("pBlobData", c_void_p)]


class _PROPVARIANT_U(Union):
    _fields_ = [("blob", _BLOB), ("pwszVal", c_void_p), ("ulVal", c_uint32)]


class PROPVARIANT(Structure):
    _fields_ = [("vt", c_ushort), ("wReserved1", c_ushort),
                ("wReserved2", c_ushort), ("wReserved3", c_ushort),
                ("u", _PROPVARIANT_U)]


def _vt(ptr):
    return cast(ptr, POINTER(POINTER(c_void_p)))[0]


def _m(ptr, idx, *argtypes):
    proto = ctypes.WINFUNCTYPE(HRESULT, c_void_p, *argtypes)
    return proto(_vt(ptr)[idx])


def _release(ptr):
    try:
        _m(ptr, 2)(ptr)
    except Exception:  # noqa: BLE001
        pass


class _Handler:
    """ctypes implementation of IActivateAudioInterfaceCompletionHandler."""
    _QF = ctypes.WINFUNCTYPE(HRESULT, c_void_p, c_void_p, c_void_p)
    _AF = ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)
    _RF = ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)
    _CF = ctypes.WINFUNCTYPE(HRESULT, c_void_p, c_void_p)

    def __init__(self):
        self.done = threading.Event()
        self.op = c_void_p()
        self.vt = (c_void_p * 4)()
        self._cbs = [
            self._QF(self._qi), self._AF(self._addref),
            self._RF(self._rel), self._CF(self._activate),
        ]
        for i, cb in enumerate(self._cbs):
            self.vt[i] = cast(cb, c_void_p)
        self.refc = 1
        self._obj_vt = cast(self.vt, c_void_p)
        self.ptr = ctypes.addressof(ctypes.c_void_p(0))
        self._mem = (c_void_p * 2)()
        self._mem[0] = self._obj_vt
        self._mem[1] = 1
        self.this = cast(self._mem, c_void_p)

    def _qi(self, this, riid, ppv):
        try:
            cast(ppv, POINTER(c_void_p))[0] = c_void_p(self.this.value)
            self.refc += 1
            return 0
        except Exception:  # noqa: BLE001
            return -2147467262

    def _addref(self, this):
        self.refc += 1
        return self.refc

    def _rel(self, this):
        self.refc -= 1
        return max(self.refc, 0)

    def _activate(self, this, op):
        self.op = op
        self.done.set()
        return 0


def _activate(pid: int, include_tree: bool = True):
    """Return (IAudioClient ptr, handler); raises on failure."""
    params = AUDIOCLIENT_ACTIVATION_PARAMS()
    params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK
    params.u.ProcessLoopbackParams.TargetProcessId = pid
    params.u.ProcessLoopbackParams.ProcessTree = (
        PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE if include_tree
        else PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE
    )

    pv = PROPVARIANT()
    pv.vt = VT_BLOB
    pv.u.blob.cbSize = ctypes.sizeof(params)
    pv.u.blob.pBlobData = cast(byref(params), c_void_p)

    h = _Handler()
    iid = _guid(IID_IAudioClient)
    dev = ctypes.c_wchar_p(DEVICE_PROCESS_LOOPBACK)
    op = c_void_p()
    hr = ctypes.windll.Mmdevapi.ActivateAudioInterfaceAsync(
        dev, byref(iid), byref(pv), h.this, byref(op)
    )
    if hr < 0:
        raise OSError(f"ActivateAudioInterfaceAsync 失败 0x{hr & 0xFFFFFFFF:08X}")
    if not h.done.wait(5.0):
        raise OSError("ActivateAudioInterfaceAsync 超时")

    res = c_int(0)
    iface = c_void_p()
    try:
        op = h.op
        _m(h.op, 3, POINTER(c_int), POINTER(c_void_p))(op, byref(res), byref(iface))
    finally:
        if h.op:
            _release(h.op)
    if res.value < 0:
        raise OSError(f"进程回环激活失败 0x{res.value & 0xFFFFFFFF:08X}")
    return iface


def _make_fmt(sr: int, ch: int) -> WAVEFORMATEX:
    fmt = WAVEFORMATEX()
    fmt.wFormatTag = WAVE_FORMAT_IEEE_FLOAT
    fmt.nChannels = ch
    fmt.nSamplesPerSec = sr
    fmt.wBitsPerSample = 32
    fmt.nBlockAlign = ch * 4
    fmt.nAvgBytesPerSec = sr * ch * 4
    fmt.cbSize = 0
    return fmt


class ProcessLoopbackCapture:
    """Same interface as capture.LoopbackCapture: start/stop, 20 ms / 320 sample callbacks."""

    def __init__(self, pid: int, on_frame=None, verbose: bool = True,
                 tree: bool = True, device_name: str | None = None, **_):
        self.pid = int(pid)
        self.on_frame = on_frame
        self.verbose = verbose
        self.tree = tree
        self.started = threading.Event()
        self._stop = threading.Event()
        self._th: threading.Thread | None = None
        self.fmt = None
        self.sr = SR
        self._dbg_pkts = 0
        self._dbg_silent = 0
        self._dbg_loud = 0

    def start(self):
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()
        return True

    def stop(self):
        self._stop.set()
        th = self._th
        if th is not None and th.is_alive():
            th.join(timeout=3.0)

    def _open(self):
        iface = _activate(self.pid, self.tree)
        for sr, ch in ((16000, 1), (48000, 2), (44100, 2)):
            fmt = _make_fmt(sr, ch)
            hr = _m(iface, 3, c_int, c_uint32, c_int64, c_int64,
                    POINTER(WAVEFORMATEX), c_void_p)(
                iface, AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_LOOPBACK, 2_000_000, 2_000_000,
                byref(fmt), None)
            if hr >= 0:
                self.fmt, self.sr = fmt, sr
                if self.verbose:
                    print(f"[pcapture] {sr}Hz x{ch}ch 打开成功 (pid={self.pid})", flush=True)
                return iface
        _release(iface)
        raise OSError("进程回环 Initialize 三次都失败（该进程可能没有音频）")

    def _run(self):
        iface = None
        cap = None
        try:
            try:
                ctypes.windll.ole32.CoInitializeEx(None, 0x2)  # STA
            except Exception:  # noqa: BLE001
                pass
            iface = self._open()
            ptr = c_void_p()
            iid = _guid(IID_IAudioCaptureClient)
            _m(iface, 14, POINTER(GUID), POINTER(c_void_p))(iface, byref(iid), byref(ptr))
            if not ptr.value:
                raise OSError("GetService(IAudioCaptureClient) 失败")
            cap = ptr
            _m(iface, 10)(iface)  # Start
            self.started.set()
            self._loop(iface, cap)
        except Exception as e:  # noqa: BLE001
            print(f"[pcapture] 异常: {e}", flush=True)
        finally:
            try:
                if iface:
                    _m(iface, 11)(iface)
            except Exception:  # noqa: BLE001
                pass
            if cap:
                _release(cap)
            if iface:
                _release(iface)
            self.started.set()

    def _loop(self, iface, cap):
        ch = self.fmt.nChannels
        buf = (c_ubyte * (1 << 20))()
        pend = c_uint32()
        acc = bytearray()
        while not self._stop.is_set():
            hr = _m(cap, 5, POINTER(c_uint32))(cap, byref(pend))
            if hr < 0:
                time.sleep(0.02)
                continue
            if pend.value == 0:
                time.sleep(0.005)
                continue
            while pend.value > 0:
                data = c_void_p()
                frames = c_uint32()
                flags = c_uint32()
                hr = _m(cap, 3, POINTER(c_void_p), POINTER(c_uint32),
                        POINTER(c_uint32), POINTER(ctypes.c_uint64),
                        POINTER(ctypes.c_uint64))(
                    cap, byref(data), byref(frames), byref(flags), None, None)
                if hr < 0 or frames.value == 0:
                    break
                n = frames.value
                silent = bool(flags.value & AUDCLNT_BUFFERFLAGS_SILENT) or not data.value
                self._dbg_pkts += 1
                if silent:
                    self._dbg_silent += 1
                    acc.extend(b"\x00" * (n * ch * 4))
                else:
                    self._dbg_loud += 1
                    ctypes.memmove(buf, data.value, n * ch * 4)
                    acc.extend(bytes(buf[: n * ch * 4]))
                if self.verbose and self._dbg_pkts % 200 == 0:
                    print(f"[pcapture] pkts={self._dbg_pkts} "
                          f"silent={self._dbg_silent} loud={self._dbg_loud} "
                          f"flags=0x{flags.value:x}", flush=True)
                _m(cap, 4, c_uint32)(cap, n)
                _m(cap, 5, POINTER(c_uint32))(cap, byref(pend))
                self._drain(acc, ch)
            time.sleep(0.004)

    def _drain(self, acc: bytearray, ch: int):
        import numpy as np

        nbytes = SR * ch * 4
        while len(acc) >= nbytes:
            raw = bytes(acc[:nbytes])
            del acc[:nbytes]
            a = np.frombuffer(raw, dtype="<f4")
            if ch > 1:
                a = a.reshape(-1, ch).mean(axis=1)
            x = np.ascontiguousarray(a, dtype="float32").ravel()
            if self.sr != SR:
                x = _decimate(x, self.sr, SR)
            for i in range(0, x.size - FRAME + 1, FRAME):
                if self._stop.is_set():
                    return
                if self.on_frame:
                    self.on_frame(np.ascontiguousarray(x[i:i + FRAME]))


class _PROCESSENTRY32(Structure):
    _fields_ = [("dwSize", W.DWORD), ("cntUsage", W.DWORD),
                ("th32ProcessID", W.DWORD),
                ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
                ("th32ModuleID", W.DWORD), ("cntThreads", W.DWORD),
                ("th32ParentProcessID", W.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", W.DWORD),
                ("szExeFile", ctypes.c_char * 260)]


def iter_processes():
    """List (pid, exe_name). Uses a Toolhelp snapshot, so it does not depend on tasklist output formatting."""
    k32 = ctypes.windll.kernel32
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    if snap == -1:
        return
    try:
        pe = _PROCESSENTRY32()
        pe.dwSize = ctypes.sizeof(pe)
        ok = k32.Process32First(snap, byref(pe))
        while ok:
            name = pe.szExeFile.decode("mbcs", "replace")
            yield int(pe.th32ProcessID), name
            ok = k32.Process32Next(snap, byref(pe))
    finally:
        k32.CloseHandle(snap)


def find_pid(name: str) -> int | None:
    """Find a process pid by exe name (the ".exe" suffix is optional; a bare pid string also works)."""
    key = str(name).strip().lower()
    if key.isdigit():
        return int(key)
    key = key.removesuffix(".exe")
    exact, fuzzy = [], []
    for pid, exe in iter_processes():
        e = exe.lower().removesuffix(".exe")
        if e == key:
            exact.append(pid)
        elif key in e:
            fuzzy.append(pid)
    hits = exact or fuzzy
    return hits[0] if hits else None
