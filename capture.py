"""WASAPI capture: system loopback, the microphone, or both mixed, all down to 16 kHz mono float32."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable

import numpy as np
import soundcard as sc

SR = 16000
FRAME_MS = 20
FRAME = SR * FRAME_MS // 1000  # 320 samples

MIC_MODES = ("off", "mix", "only")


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


def _soft_limit(x: np.ndarray, ceiling: float = 0.98, knee: float = 0.55) -> np.ndarray:
    """Soft-knee limiter: transparent below `knee`, asymptotic to `ceiling` above it.

    Mixing loopback and microphone can reach 2.0 and would clip hard (which sounds like
    crackle and hurts ASR), so the sum is squashed instead of truncated. The curve is
    monotonic and C1 at the knee, so quiet speech is untouched.
    """
    a = np.abs(x)
    if a.size == 0 or float(a.max()) <= knee:
        return x
    room = max(ceiling - knee, 1e-6)
    y = x.astype(np.float32, copy=True)
    over = a > knee
    y[over] = np.sign(x[over]) * (knee + room * np.tanh((a[over] - knee) / room))
    return y.astype(np.float32)


def _to_mono(block) -> np.ndarray:
    a = np.asarray(block, dtype=np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    return a.reshape(-1)


class _MixBus:
    """Assemble 16 kHz frames from one or two sources, summing them when both are live.

    Only the *master* source clocks the output: a frame is emitted the moment the master
    has `need` samples. The other source contributes whatever it happens to have (zero
    padded), so a silent or slow microphone can never stall the captions. Both recorders
    run at 20 ms blocks already, so in practice the two buffers stay in step; if a device
    clock drifts the secondary buffer is trimmed like an elastic buffer.
    """

    def __init__(self, need: int, master: str = "loopback", gain: float = 1.0,
                 ceiling: float = 0.98):
        self.need = int(need)
        self.master = master
        self.gain = float(gain or 1.0)
        self.ceiling = float(ceiling)
        self._lock = threading.Lock()
        self._buf = {"loopback": np.zeros(0, dtype=np.float32),
                     "mic": np.zeros(0, dtype=np.float32)}
        self.sources: set[str] = {master}
        self.frames = 0
        self.peak = 0.0

    @property
    def mixing(self) -> bool:
        return len(self.sources) > 1

    def add_source(self, src: str) -> None:
        with self._lock:
            self.sources.add(src)

    def drop_source(self, src: str) -> None:
        with self._lock:
            self.sources.discard(src)
            self._buf[src] = np.zeros(0, dtype=np.float32)

    def push(self, src: str, x) -> list[np.ndarray]:
        """Append captured audio; return the frames that became complete (usually 0 or 1)."""
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        out: list[np.ndarray] = []
        with self._lock:
            buf = self._buf[src]
            self._buf[src] = np.concatenate((buf, x)) if buf.size else x
            if src != self.master:
                # Elastic buffer: never let a fast device build up latency
                cap = self.need * 8
                if self._buf[src].size > cap:
                    self._buf[src] = self._buf[src][-cap:]
                return []
            while self._buf[self.master].size >= self.need:
                n = self.need
                frame = self._buf[self.master][:n].copy()
                self._buf[self.master] = self._buf[self.master][n:]
                if len(self.sources) > 1:
                    other = "mic" if self.master == "loopback" else "loopback"
                    sec = self._buf[other]
                    if sec.size >= n:
                        frame = frame + sec[:n] * self.gain
                        self._buf[other] = sec[n:]
                    elif sec.size:
                        pad = np.zeros(n, dtype=np.float32)
                        pad[: sec.size] = sec * self.gain
                        frame = frame + pad
                        self._buf[other] = np.zeros(0, dtype=np.float32)
                    frame = _soft_limit(frame, self.ceiling)
                elif self.master == "mic":
                    frame = _soft_limit(frame * self.gain, self.ceiling)
                self.frames += 1
                p = float(np.abs(frame).max()) if frame.size else 0.0
                if p > self.peak:
                    self.peak = p
                out.append(frame)
        return out


class LoopbackCapture:
    """Continuously capture audio and emit 20 ms frames through callback(frames: np.ndarray[float32]).

    `mic_mode` decides what gets captured:
      * ``off``  – system loopback only (default, the original behaviour)
      * ``mix``  – loopback plus microphone, summed per frame with a soft limiter
      * ``only`` – microphone only (talk over the stream yourself)
    """

    def __init__(self, device_name: str | None = None, on_frame=None, verbose: bool = True,
                 mic_mode: str = "off", mic_device: str | None = None, mic_gain: float = 1.0,
                 on_error: Callable[[str], None] | None = None,
                 stall_timeout_s: float = 5.0):
        self.on_frame = on_frame
        self.on_error = on_error
        self.verbose = verbose
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.device_name = device_name
        self.err: str | None = None
        # A non-fatal notice (e.g. "microphone unavailable, still capturing system audio").
        # Kept separate from `err` so the UI can tell a degraded capture from a dead one.
        self.warn: str | None = None
        self.last_read_error: str | None = None
        self.started = threading.Event()
        # The error callback must fire exactly once, no matter which thread notices first.
        self._err_lock = threading.Lock()
        self._err_reported = False
        try:
            self.stall_timeout_s = float(stall_timeout_s)
        except (TypeError, ValueError):
            self.stall_timeout_s = 5.0
        if not self.stall_timeout_s > 0:   # also rejects NaN
            self.stall_timeout_s = 5.0
        self.mic_mode = str(mic_mode or "off").lower()
        if self.mic_mode not in MIC_MODES:
            self.mic_mode = "off"
        self.mic_device = mic_device or None
        try:
            self.mic_gain = float(mic_gain)
        except (TypeError, ValueError):
            self.mic_gain = 1.0
        if self.mic_gain <= 0:
            self.mic_gain = 1.0
        self.mic_name = ""
        master = "mic" if self.mic_mode == "only" else "loopback"
        self._bus = _MixBus(SR * FRAME_MS / 1000, master=master, gain=self.mic_gain)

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

    def _pick_mic(self):
        mics = list(sc.all_microphones(include_loopback=False))
        if not mics:
            raise RuntimeError("没有找到任何麦克风设备")
        if self.mic_device:
            key = self.mic_device.lower()
            for m in mics:
                if key in (m.name or "").lower() or key in str(m.id).lower():
                    return m
        try:
            d = sc.default_microphone()
            if d is not None:
                for m in mics:
                    if str(m.id) == str(d.id):
                        return m
        except Exception:
            pass
        return mics[0]

    # ---- lifecycle ----
    def start(self):
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run(self):
        try:
            if self.mic_mode == "only":
                self._pick_and_capture_mic()
            else:
                self._pick_and_capture()
        except Exception as e:  # noqa: BLE001
            self._report_error(f"采集线程异常: {e}")

    def _report_error(self, msg: str):
        """Record a fatal capture error, surfacing it to the UI exactly once.

        `self.err` always carries the latest message (the existing external contract), but
        the print and the `on_error` callback happen only on the first report: a dead device
        can otherwise produce one message per 20 ms block until the user notices.
        """
        self.err = msg
        with self._err_lock:
            if self._err_reported:
                return
            self._err_reported = True
        print(f"[capture] {msg}", flush=True)
        cb = self.on_error
        if cb is not None:
            try:
                cb(msg)
            except Exception as e:  # noqa: BLE001
                # A broken handler must never take down the capture thread.
                print(f"[capture] on_error 异常: {e}", flush=True)

    def _warn(self, msg: str):
        """Record a non-fatal capture problem (degradation).  Never calls `on_error`."""
        self.warn = msg
        print(f"[capture] {msg}", flush=True)

    def _stalled(self, last_data: float) -> bool:
        return (time.monotonic() - last_data) >= self.stall_timeout_s

    def _stall_message(self, what: str) -> str:
        return (f"采集设备似乎已断开（{self.stall_timeout_s:g} 秒没有数据），"
                f"请检查{what}")

    def _emit(self, frame: np.ndarray):
        if self.on_frame is not None:
            try:
                self.on_frame(frame)
            except Exception as e:  # noqa: BLE001
                print(f"[capture] on_frame 异常: {e}", flush=True)

    def _pick_and_capture(self):
        mic = self._pick()
        self.device_name = mic.name
        if self.verbose:
            print(f"[capture] 设备: {mic.name}", flush=True)
        if self.mic_mode == "mix":
            self._spawn_mic()
        # Ask for 16k first (WASAPI converts), fall back to 48k with our own decimation.
        # A failed attempt only means "try the next format"; the capture is reported dead
        # once every format has failed, so one bad guess does not consume the one-shot
        # error callback.
        last = ""
        for req_sr, ch in ((SR, 1), (48000, 2), (44100, 2)):
            try:
                self._capture_loop(mic, req_sr, ch)
                return
            except Exception as e:  # noqa: BLE001
                last = f"{req_sr}Hz/{ch}ch 失败: {e}"
                if self._stop.is_set():
                    return
        self._report_error(f"系统声回路打不开，所有采样率均失败（{last}），采集已停止")

    def _pick_and_capture_mic(self):
        mic = self._pick_mic()
        self.mic_name = mic.name
        self.device_name = mic.name
        print(f"[capture] 麦克风: {mic.name}", flush=True)
        last = ""
        for req_sr, ch in ((SR, 1), (48000, 1)):
            try:
                self._mic_capture(mic, req_sr, ch)
                return
            except Exception as e:  # noqa: BLE001
                last = f"麦克风 {req_sr}Hz/{ch}ch 失败: {e}"
                if self._stop.is_set():
                    return
        # mic_mode="only": the microphone *is* the clock, so this is fatal.
        self._report_error(f"麦克风打不开，采集已停止（{last}）")

    def _spawn_mic(self):
        """Open the microphone on its own thread; on failure fall back to loopback only."""
        try:
            mic = self._pick_mic()
        except Exception as e:  # noqa: BLE001
            # Degradation, not failure: system audio still clocks the captions.
            self._warn(f"找不到麦克风（{e}），只抓系统声音")
            return
        self.mic_name = mic.name
        self._bus.add_source("mic")
        print(f"[capture] 麦克风混入: {mic.name}", flush=True)

        def run():
            last = ""
            for req_sr, ch in ((SR, 1), (48000, 1)):
                try:
                    self._mic_capture(mic, req_sr, ch)
                    return
                except Exception as e:  # noqa: BLE001
                    last = f"麦克风 {req_sr}Hz/{ch}ch 失败: {e}"
                    if self._stop.is_set():
                        return
            self._bus.drop_source("mic")
            self._warn(f"麦克风不可用（{last}），混音降级为只听系统声音")

        threading.Thread(target=run, name="mic", daemon=True).start()

    def _read(self, rec, n: int):
        """One block from the device, or None when the read yields no audio.

        A recorder that raises is a device that has gone away; the exception is swallowed
        here so the stall watchdog can decide, rather than burning through the list of
        sample rates in a tight retry loop.
        """
        try:
            block = rec.record(numframes=n)
        except Exception as e:  # noqa: BLE001
            self.last_read_error = f"{type(e).__name__}: {e}"
            return None
        if block is None or len(block) == 0:
            return None
        return block

    def _capture_loop(self, mic, req_sr: int, ch: int):
        n = int(req_sr * FRAME_MS / 1000)
        with mic.recorder(samplerate=req_sr, channels=ch, blocksize=n) as rec:
            self.started.set()
            print(f"[capture] 启动 {req_sr}Hz x{ch}ch  ({mic.name})", flush=True)
            last_data = time.monotonic()
            while not self._stop.is_set():
                block = self._read(rec, n)
                a = _to_mono(block) if block is not None else None
                if a is None or a.size == 0:
                    if self._stalled(last_data):
                        # Unplugged / switched output / audio service restarted. Report once
                        # and leave the loop instead of retrying every 20 ms forever.
                        self._report_error(self._stall_message("输出设备"))
                        return
                    if self._stop.wait(FRAME_MS / 1000.0):
                        return
                    continue
                # Any block, silent or not, means the device is alive: silence is not deafness.
                last_data = time.monotonic()
                if req_sr != SR:
                    a = _decimate(a, req_sr, SR)
                for frame in self._bus.push("loopback", a):
                    self._emit(frame)

    def _mic_capture(self, mic, req_sr: int, ch: int):
        n = int(req_sr * FRAME_MS / 1000)
        with mic.recorder(samplerate=req_sr, channels=ch, blocksize=n) as rec:
            if self.mic_mode == "only":
                self.started.set()
            last_data = time.monotonic()
            while not self._stop.is_set():
                block = self._read(rec, n)
                a = _to_mono(block) if block is not None else None
                if a is None or a.size == 0:
                    if self._stalled(last_data):
                        if self.mic_mode == "only":
                            # The microphone clocks the stream, so losing it is fatal.
                            self._report_error(self._stall_message("麦克风"))
                        else:
                            # System audio still clocks it: just drop the dead microphone.
                            self._bus.drop_source("mic")
                            self._warn(f"麦克风 {self.stall_timeout_s:g} 秒没有数据，"
                                       f"混音降级为只听系统声音")
                        return
                    if self._stop.wait(FRAME_MS / 1000.0):
                        return
                    continue
                last_data = time.monotonic()
                if req_sr != SR:
                    a = _decimate(a, req_sr, SR)
                for frame in self._bus.push("mic", a):
                    self._emit(frame)


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(x))) + 1e-12)
    return 20.0 * np.log10(r + 1e-12)


def list_loopback_devices() -> list[str]:
    out = []
    for m in sc.all_microphones(include_loopback=True):
        if m.isloopback:
            out.append(f"{m.id}\t{m.name}")
    return out


def list_mic_devices() -> list[str]:
    out = []
    for m in sc.all_microphones(include_loopback=False):
        out.append(f"{m.id}\t{m.name}")
    return out


if __name__ == "__main__":
    import sys

    if "--list" in sys.argv:
        print("回环设备:")
        for d in list_loopback_devices():
            print(" ", d)
        print("麦克风:")
        for d in list_mic_devices():
            print(" ", d)
        raise SystemExit(0)

    stop = threading.Event()
    meter: list[float] = []

    def cb(f):
        meter.append(rms_db(f))

    mode = "off"
    for i, a in enumerate(sys.argv):
        if a == "--mic" and i + 1 < len(sys.argv):
            mode = sys.argv[i + 1]
    cap = LoopbackCapture(on_frame=cb, mic_mode=mode)
    cap.start()
    print(f"采集 6 秒（mic_mode={mode}），请让目标程序播放声音…", flush=True)
    t0 = time.time()
    while time.time() - t0 < 6:
        time.sleep(1.0)
        if meter:
            print(f"  {len(meter)} 帧, 峰值 {max(meter):.1f} dBFS, 均值 {sum(meter)/len(meter):.1f} dBFS",
                  flush=True)
            meter.clear()
    cap.stop()
