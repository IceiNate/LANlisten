"""WASAPI loopback capture: grabs the audio the system is playing and converts it to 16 kHz mono float32."""
from __future__ import annotations

import threading
import time

import numpy as np
import soundcard as sc

SR = 16000
FRAME_MS = 20
FRAME = SR * FRAME_MS // 1000  # 320 samples


def _decimate(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Downsample by an integer or non-integer ratio. 48k->16k averages 3 points before decimating."""
    if sr_in == sr_out:
        return x
    ratio = sr_in / sr_out
    if abs(ratio - round(ratio)) < 1e-6:
        k = int(round(ratio))
        if k > 1:
            # Short anti-aliasing FIR (k-point mean), then decimate
            ker = np.ones(k, dtype=np.float32) / k
            y = np.convolve(x, ker, mode="same")
            return y[::k].astype(np.float32)
    # Non-integer ratio: linear interpolation (degraded but usable)
    n_out = int(len(x) * sr_out / sr_in)
    xi = np.linspace(0, len(x) - 1, n_out, dtype=np.float32)
    return np.interp(xi, np.arange(len(x), dtype=np.float32), x).astype(np.float32)


class LoopbackCapture:
    """Continuously capture loopback audio from the default output device and emit 20 ms frames through callback(frames: np.ndarray[float32])."""

    def __init__(self, device_name: str | None = None, on_frame=None, verbose: bool = True):
        self.on_frame = on_frame
        self.verbose = verbose
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.device_name = device_name
        self.err: str | None = None
        self.started = threading.Event()

    # ---- device selection ----
    def _pick(self):
        mics = sc.all_microphones(include_loopback=True)
        lo = [m for m in mics if m.isloopback]
        if not lo:
            raise RuntimeError("没有找到任何回环（loopback）录音设备")
        if self.device_name:
            key = self.device_name.lower()
            for m in lo:
                if key in (m.name or "").lower() or key in str(m.id).lower():
                    return m
        # Prefer the loopback named after the default speaker
        try:
            spk = sc.default_speaker()
            if spk is not None:
                for m in lo:
                    if str(m.id) == str(spk.id):
                        return m
                for m in lo:
                    if (m.name or "").split("(")[-1] == (spk.name or "").split("(")[-1]:
                        return m
        except Exception:
            pass
        return lo[0]

    # ---- lifecycle ----
    def start(self):
        self._thread = threading.Thread(target=self._run, name="loopback", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run(self):
        try:
            self._pick_and_capture()
        except Exception as e:  # noqa: BLE001
            self.err = f"采集线程异常: {e}"
            print(f"[capture] {self.err}", flush=True)

    def _pick_and_capture(self):
        mic = self._pick()
        self.device_name = mic.name
        if self.verbose:
            print(f"[capture] 设备: {mic.name}", flush=True)
        # Ask for 16k first (WASAPI converts), fall back to 48k with our own decimation
        for req_sr, ch in ((SR, 1), (48000, 2), (44100, 2)):
            try:
                self._capture_loop(mic, req_sr, ch)
                return
            except Exception as e:  # noqa: BLE001
                self.err = f"{req_sr}Hz/{ch}ch 失败: {e}"
                print(f"[capture] {self.err}", flush=True)
                if self._stop.is_set():
                    return
        print("[capture] 所有采样率均失败，放弃", flush=True)

    def _capture_loop(self, mic, req_sr: int, ch: int):
        need = SR * FRAME_MS / 1000
        pending = np.zeros(0, dtype=np.float32)
        with mic.recorder(samplerate=req_sr, channels=ch, blocksize=int(req_sr * FRAME_MS / 1000)) as rec:
            self.started.set()
            print(f"[capture] 启动 {req_sr}Hz x{ch}ch  ({mic.name})", flush=True)
            while not self._stop.is_set():
                block = rec.record(numframes=int(req_sr * FRAME_MS / 1000))
                if block is None or len(block) == 0:
                    continue
                a = np.asarray(block, dtype=np.float32)
                if a.ndim > 1:
                    a = a.mean(axis=1)
                if req_sr != SR:
                    a = _decimate(a, req_sr, SR)
                pending = np.concatenate((pending, a)) if pending.size else a
                while pending.size >= need:
                    n = int(need)
                    frame = pending[:n].copy()
                    pending = pending[n:]
                    if self.on_frame is not None:
                        try:
                            self.on_frame(frame)
                        except Exception as e:  # noqa: BLE001
                            print(f"[capture] on_frame 异常: {e}", flush=True)


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x))) + 1e-12)
    return 20.0 * np.log10(r + 1e-12)


def list_loopback_devices() -> list[str]:
    out = []
    for m in sc.all_microphones(include_loopback=True):
        if m.isloopback:
            out.append(f"{m.id}\t{m.name}")
    return out


if __name__ == "__main__":
    import sys

    if "--list" in sys.argv:
        for d in list_loopback_devices():
            print(d)
        raise SystemExit(0)

    stop = threading.Event()
    meter: list[float] = []

    def cb(f):
        meter.append(rms_db(f))

    cap = LoopbackCapture(on_frame=cb)
    cap.start()
    print("采集 6 秒，请让目标程序播放声音…", flush=True)
    t0 = time.time()
    while time.time() - t0 < 6:
        time.sleep(1.0)
        if meter:
            print(f"  {len(meter)} 帧, 峰值 {max(meter):.1f} dBFS, 均值 {sum(meter)/len(meter):.1f} dBFS", flush=True)
            meter.clear()
    cap.stop()
