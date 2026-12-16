"""LANlisten — listens to system audio in real time and overlays the original text plus its Chinese translation on screen.

Run from source:
    LANlisten.cmd
    LANlisten.cmd --lang ja
    LANlisten.cmd --list
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import os
import queue
import re
import shutil
import sys
import threading
import time

import numpy as np

import cuda_dlls  # noqa: F401  must be imported first: registers the CUDA runtime DLL directory


def _safe_stdio():
    """The console code page may be GBK; printing Korean/Japanese can raise UnicodeEncodeError.

    Only errors is overridden here, not encoding, so the output does not get garbled even worse.
    """
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001
            pass


_safe_stdio()


import config as C
from asr_router import AsrRouter, ModelNotInstalledError
from capture import LoopbackCapture, list_loopback_devices, list_mic_devices
from hot import Replacer
from norm import apply as tidy_text
from mt import Ctx, LocalTranslator, clean_out, is_junk, load_token, make_translator
from overlay import SubtitleOverlay, display_mode
from liveview import LiveView
from live_features import LiveFeatures
import obs
import terms as glossary_file
from vadseg import SileroSegmenter

DBG = bool(os.environ.get("LANLISTEN_DEBUG"))
MIN_PARTIAL_CHARS = 5
SILENCE_MS = 320
APP = "LANlisten"
# 日志轮转上限（MB）：_redirect_log() 在 C.load() 之前执行，读不到配置，只能用常量
LOG_MAX_MB = 5
# 统计样本上限：partial/asr/mt/e2e 是纯 append，长时间挂机（几万句）会一直涨
STATS_MAX = 20000


def _optional_kw(fn, name: str, value) -> dict:
    """只在 ``fn`` 认识这个关键字时返回 ``{name: value}``，否则返回空字典。

    capture.py 的 on_error、tray.py 的 on_clear_log 由并行协作者实现：在它们落地前
    把关键字硬塞进去会让启动直接 TypeError。这里问一次签名，不支持就静默降级，
    等对方合并后同样的调用会自动接上（也接受 **kwargs 形式）。
    """
    try:
        params = inspect.signature(fn).parameters
        if name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD
                                 for p in params.values()):
            return {name: value}
    except (TypeError, ValueError):
        pass
    return {}


def _norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", s or "")


def _lcp(a: str, b: str) -> str:
    """Longest common prefix."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return a[:i]


def _fmt_ts(t: float, vtt: bool = False) -> str:
    """Seconds → SRT (comma) / VTT (dot) timestamp."""
    if t < 0:
        t = 0.0
    total = int(round(t * 1000))
    h, total = divmod(total, 3600000)
    m, total = divmod(total, 60000)
    s, ms = divmod(total, 1000)
    sep = "." if vtt else ","
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _cue_state(path) -> tuple[int, float]:
    """Read an existing SRT and return (last cue index, last cue end time)."""
    n, last = 0, 0.0
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.isdigit():
                n = max(n, int(s))
            elif " --> " in s:
                e = s.split(" --> ")[-1].strip().replace(",", ".")
                try:
                    hh, mm, ss = e.split(":")
                    last = int(hh) * 3600 + int(mm) * 60 + float(ss)
                except Exception:  # noqa: BLE001
                    pass
    except FileNotFoundError:
        pass
    except Exception:  # noqa: BLE001
        pass
    return n, last


class Pipeline:
    """System audio → segmentation → Whisper → translation → subtitle overlay."""

    def __init__(self, cfg: dict, overlay: SubtitleOverlay, on_state=None, on_seg=None,
                 glossary: glossary_file.Glossary | None = None):
        self.cfg = cfg
        self.overlay = overlay
        self.on_state = on_state
        self.on_seg = on_seg

        self.silence_ms = int(self.cfg.get("silence_ms") or SILENCE_MS)
        # Draft cadence (see config.py): 100 ms VAD tick + 0.3 s between drafts is the
        # sweet spot measured on this machine, and it is what WhisperLiveKit/LiveCaptions use.
        self.tick_ms = max(20, int(self.cfg.get("tick_ms") or 100))
        self.partial_interval_s = max(0.1, float(self.cfg.get("partial_interval_s") or 0.30))
        self.min_partial_chars = max(1, int(self.cfg.get("min_partial_chars") or MIN_PARTIAL_CHARS))
        # A new draft also needs this much extra speech; on its own the time gap would
        # re-run ASR on the same audio during quiet pauses (see partial_min_growth_ms).
        self.partial_min_growth_s = max(0.02, float(self.cfg.get("partial_min_growth_ms") or 150) / 1000)
        self.seg = SileroSegmenter(silence_ms=self.silence_ms, tick_ms=self.tick_ms,
                                   partial_interval_s=self.partial_interval_s,
                                   partial_min_growth_s=self.partial_min_growth_s)
        self.asr: Asr | None = None
        self.translator: Translator | None = None
        # App 持有同一对象并交给面板：保存术语后 invalidate，下一条字幕直接读新文件
        self.glossary = glossary or glossary_file.Glossary(glossary_file.terms_path(self.cfg))
        self.ctx = Ctx()
        try:
            self.token = load_token(self.cfg)
        except Exception as e:  # noqa: BLE001
            self.token = ""
            print(f"[mt] cloud token unavailable (local backend is unaffected): {e}", flush=True)

        self.asr_q: queue.Queue = queue.Queue(maxsize=3)
        # Hotword dictionary + post-ASR replacement (hotwords.txt + config), reusable
        self.replacer = Replacer.from_config(self.cfg, verbose=DBG)
        if self.replacer.active:
            print(f"[hot] 规则就绪：{len(self.replacer)} 条替换、{len(self.replacer.hotwords)} 个热词", flush=True)
        # Number normalisation (zh/ja) and Japanese punctuation restoration
        self.normalize_numbers = bool(self.cfg.get("normalize_numbers", True))
        self.ja_punctuate = bool(self.cfg.get("ja_punctuate", True))
        self.last_partial_src = ""
        self.last_final_src = ""
        # Stable prefix: source text confirmed final / previous frame's partial hypothesis
        self._utt_committed = ""
        self._utt_last_hyp = ""
        self._pending: tuple | None = None
        self._cur_item: tuple | None = None
        self._cur_task = None
        # Exit handling: the consumer takes _pending under this lock so shutdown can
        # take whatever is left and write it out instead of losing the sentence.
        self._pend_lock = threading.Lock()
        self._closing = False
        self._warmed = False
        # Set by stop() once the outstanding translations are done; the translation thread
        # waits for it so the event loop is not torn down under an in-flight request.
        self._mt_drained = threading.Event()
        self._last_mt: tuple[str, str] | None = None
        # 翻译后端整体失败只提示一次，避免每句弹一次同样的错
        self._mt_err_notified = False
        # Completed translation of the previous sentence: keep showing it during partials so the box height doesn't jump
        self._last_out = ""; self._last_src = ""
        self._reused = 0
        self.stats = {"seg": 0, "asr": [], "e2e": [], "mt": [], "partial": [], "partial_gap": []}
        self.dropped = 0
        self._last_partial_emit = 0.0
        self._stop = threading.Event()
        self._last_show = time.perf_counter()
        self._cleared = False
        # Accumulated state of the subtitle files (SRT/VTT)
        self._t0 = time.perf_counter()
        self._cue_i = 0
        self._prev_end = 0.0
        self._cue_init = False
        self.session_dir = None
        # 字幕目录建不出来（权限/磁盘满）时置真：之后不再每句按新时间戳重试建目录
        self._session_failed = False
        self.live: LiveView | None = None
        # Optional streaming ASR / speaker labels / searchable subtitle library
        self.features = LiveFeatures(self.cfg)
        # OBS 干净字幕源（obs.py）：状态一直在，HTTP 服务按配置起停
        self.obs_state = obs.ObsState()
        self.obs_server: obs.ObsServer | None = None
        self.exit_after_file = False
        self.cap: LoopbackCapture | None = None
        self._feeder = None
        self._asr_thread: threading.Thread | None = None
        self._asr_done = threading.Event()
        # Bumped whenever queued audio becomes stale (pause / clear).  An item
        # already being decoded is discarded at the next epoch check.
        self._asr_epoch = 0
        self.paused = False
        self._dbg_frames = os.environ.get("LANLISTEN_DEBUG_FRAMES") or None
        self._dbg_n = 0

    # ---------------- Stats ----------------
    def _push_stat(self, key: str, value) -> None:
        """往统计列表追加一个样本，超过 STATS_MAX 就砍掉前半，只留最近一半。

        这些列表只用于退出时算均值/分位数；无上限的话，挂一夜就是几十万个 float。
        """
        xs = self.stats.get(key)
        if xs is None:
            return
        xs.append(value)
        if len(xs) > STATS_MAX:
            del xs[:len(xs) - STATS_MAX // 2]

    # ---------------- Startup ----------------
    def boot(self, file_path: str | None = None, speed: float = 1.0):
        threading.Thread(target=self._boot, args=(file_path, speed),
                         name="boot", daemon=True).start()

    def _boot(self, file_path, speed):
        try:
            self.overlay.start()
            self.overlay.set_subtitle("", "LANlisten · 正在加载语音模型…", provisional=True)
            self._obs_start()

            lang = self.cfg.get("lang") or None
            if lang == "auto":
                lang = None
            dev = self.cfg.get("device") or "cuda"
            self.asr = AsrRouter(self.cfg, lang=lang, device=dev)
            print(f"[boot] 加载识别引擎（{self.asr.pick()}）...", flush=True)
            self.asr.warmup()
            print(f"[boot] 识别引擎就绪 {self.asr.engine}", flush=True)
            self.features.warm(self.asr)

            _backend = str(self.cfg.get("mt_backend") or "local").lower()
            _tip = "LANlisten · 正在唤醒本地模型…" if _backend == "local" else "LANlisten · 正在连接翻译服务…"
            self.overlay.set_subtitle("", _tip, provisional=True)
            self.mt_loop = asyncio.new_event_loop()
            self.mt_ready = threading.Event()
            threading.Thread(target=self._mt_worker, daemon=True).start()
            self.mt_ready.wait(20)

            self._asr_thread = threading.Thread(target=self._asr_worker, daemon=True)
            self._asr_thread.start()
            threading.Thread(target=self._idle_watch, daemon=True).start()

            if file_path:
                self._start_file(file_path, speed)
            else:
                self.cap = self._make_capture()
                self.cap.start()
                if self.cap.started.wait(6.0):
                    print(f"[boot] 采集设备 = {self.cap.device_name}", flush=True)
                else:
                    raise RuntimeError(f"无法打开系统声音采集设备：{getattr(self.cap, 'err', '未知原因')}")

            self.overlay.clear()
            self._state("running")
        except ModelNotInstalledError as e:
            # Missing weights are the normal first run of a model-free build,
            # not an unhandled Python crash. Keep an actionable single line
            # (no scary traceback in the durable log); the library wizard in
            # the tray/panel remains available for installing and applying it.
            print(f"[boot] 未找到语音模型：{e} 请在“硬件与模型…”中补齐并应用，然后重启。", flush=True)
            self._state("error", str(e))
            self.overlay.set_subtitle("", f"启动失败：{e}", provisional=True)
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            self._state("error", str(e))
            self.overlay.set_subtitle("", f"启动失败：{e}", provisional=True)

    # ---------------- OBS clean source ----------------
    def _obs_push(self, kind: str, src: str, dst: str = ""):
        """Publish one line to the OBS page; never raise into the pipeline."""
        try:
            self.obs_state.push(kind, src, dst)
        except Exception:  # noqa: BLE001
            pass

    def _obs_start(self):
        if not bool(self.cfg.get("obs_source", True)):
            return
        if self.obs_server is None:
            tok = str(self.cfg.get("obs_token") or "")
            self.obs_server = obs.ObsServer(self.obs_state,
                                            port=int(self.cfg.get("obs_port") or 8765),
                                            token=tok)
            if not tok:
                # 第一次运行：把令牌存进 settings.json，粘进 OBS 的地址重启后依然有效
                self.cfg["obs_token"] = self.obs_server.token
                try:
                    C.save(self.cfg)
                except Exception as e:  # noqa: BLE001
                    print(f"[obs] 令牌保存失败: {e}", flush=True)
        if self.obs_server.running or self.obs_server.start():
            print(f"[obs] 供 OBS 使用：{obs.mask_url(self.obs_server.url())}", flush=True)
        else:
            print("[obs] 字幕源未启动（端口都被占用？）", flush=True)

    def _obs_stop(self):
        srv, self.obs_server = self.obs_server, None
        if srv is not None:
            try:
                srv.stop()
            except Exception as e:  # noqa: BLE001
                print(f"[obs] 停止失败: {e}", flush=True)

    def _obs_restart(self):
        """Config changed: off stops the server, on (re)binds, a new port rebinds."""
        if not bool(self.cfg.get("obs_source", True)):
            self._obs_stop()
            print("[obs] 已关闭字幕源", flush=True)
            return
        port = int(self.cfg.get("obs_port") or 8765)
        if self.obs_server is None:
            self._obs_start()
        elif self.obs_server.running and self.obs_server.port == port:
            return
        else:
            self.obs_server.restart(port)

    def obs_url(self, show: str = "partial", lang: str = "both") -> str:
        if self.obs_server is not None:
            return self.obs_server.url(show, lang)
        port = int(self.cfg.get("obs_port") or 8765)
        return f"http://127.0.0.1:{port}/?show={show}&lang={lang}"

    def _state(self, state, msg=None):
        if self.on_state:
            try:
                self.on_state(state, msg)
            except Exception:  # noqa: BLE001
                pass

    def _make_capture(self):
        """System-audio loopback, or a single process only (capture_mode=process)."""
        mode = str(self.cfg.get("capture_mode") or "system").lower()
        target = self.cfg.get("target_process") or ""
        if mode == "process" and target:
            import pcapture

            pid = int(target) if str(target).isdigit() else pcapture.find_pid(str(target))
            if not pid:
                print(f"[boot] 找不到进程 {target!r}，退回系统声音", flush=True)
            else:
                print(f"[boot] 进程级捕获 pid={pid} ({target})", flush=True)
                cap = pcapture.ProcessLoopbackCapture(
                    pid, on_frame=self._on_frame,
                    verbose=bool(os.environ.get("LANLISTEN_DEBUG_FRAMES")),
                    tree=bool(self.cfg.get("target_tree", True)),
                )
                cap.device_name = f"进程 {target} (pid={pid})"
                if str(self.cfg.get("mic_mode") or "off") != "off":
                    print("[boot] 进程级捕获不支持混入麦克风，已忽略 mic_mode", flush=True)
                return cap
        mic_mode = str(self.cfg.get("mic_mode") or "off").lower()
        if mic_mode not in ("off", "mix", "only"):
            mic_mode = "off"
        return LoopbackCapture(device_name=self.cfg.get("device"),
                               on_frame=self._on_frame, verbose=False,
                               mic_mode=mic_mode,
                               mic_device=self.cfg.get("mic_device") or None,
                               mic_gain=self.cfg.get("mic_gain") or 1.0,
                               # 采集失败/掉线时回调一次（capture.py 支持后自动接上）
                               **_optional_kw(LoopbackCapture, "on_error",
                                              self._on_capture_error))

    def _on_capture_error(self, msg):
        """采集链路断了（设备被拔/驱动重置）：说清楚，别让字幕就那样空着。"""
        msg = str(msg or "未知错误")
        print(f"[capture] 采集中断: {msg}", flush=True)
        self._state("error", f"采集中断：{msg}")
        try:
            self.overlay.set_subtitle("", "采集中断：" + msg, provisional=True)
        except Exception:  # noqa: BLE001
            pass

    def _start_file(self, path: str, speed: float = 1.0):
        import soundfile as sf

        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            k = int(round(sr / 16000))
            n = (audio.size // k) * k
            audio = audio[:n].reshape(-1, k).mean(axis=1)
        print(f"[file] {path}  {audio.size/16000:.1f}s", flush=True)
        self._feeder = threading.Thread(target=self._feed_file,
                                        args=(audio, 0.020 / max(speed, 1e-6)), daemon=True)
        self._feeder.start()

    def _feed_file(self, audio, delay):
        for i in range(0, audio.size - 320, 320):
            if self._stop.is_set():
                return
            self._on_frame(np.ascontiguousarray(audio[i: i + 320]))
            time.sleep(delay)
        self._emit_tail()
        if self.exit_after_file:
            # Wait for the last sentence to finish translating and hit disk before exiting
            time.sleep(float(self.cfg.get("exit_after_file_wait", 3.0) or 3.0))
            self._stop.set()

    def _emit_tail(self):
        tail = self.seg.flush()
        if tail is not None and len(tail) > 0:
            self._submit("final", tail)

    # ---------------- Audio thread ----------------
    def _on_frame(self, frame):
        if self.paused or self._stop.is_set():
            return
        if self._dbg_frames is not None:
            self._dbg_n += 1
            if self._dbg_n % 100 == 0:
                import numpy as _np

                print(f"[dbg] frames={self._dbg_n} "
                      f"peak={float(_np.abs(frame).max()):.4f}", flush=True)
        for kind, audio in self.seg.feed(frame):
            self._submit(kind, audio)

    # ---------------- Control ----------------
    def set_paused(self, paused: bool):
        self.paused = paused
        if paused:
            self.seg.reset()
            self.features.reset_stream()
            self._drop_all_queued_asr()
            self.overlay.clear()
            self.obs_state.clear()
            print("[ui] 已暂停", flush=True)
        else:
            self.features.warm(self.asr)
            self.last_partial_src = ""
            self.last_final_src = ""
            self._utt_committed = ""
            self._utt_last_hyp = ""
            self._last_out = ""; self._last_src = ""
            print("[ui] 继续监听", flush=True)

    def clear_subtitle(self):
        self.features.reset_stream()
        self.features.warm(self.asr)
        self.overlay.clear()
        self.obs_state.clear()
        self.last_partial_src = ""
        self.last_final_src = ""
        self._utt_committed = ""
        self._utt_last_hyp = ""
        self._last_out = ""; self._last_src = ""

    def _restart_capture(self):
        """重建采集设备，让 mic_mode / mic_device / mic_gain 真正生效。

        以前 apply_settings 只是把这三个键存进 cfg，正在跑的采集流还是老设备，
        界面上改了没有任何反应也没有提示，等于设置失效。
        """
        cap = self.cap
        if cap is None:
            # 文件模式（--file）没有实时采集，只存配置
            print("[capture] 文件模式，麦克风设置已保存（下次监听生效）", flush=True)
            return
        try:
            started = getattr(cap, "started", None)
            if started is None or started.is_set():
                try:
                    cap.stop()
                except Exception as e:  # noqa: BLE001
                    print(f"[capture] 停止旧采集失败: {e}", flush=True)
            new = self._make_capture()
            self.cap = new
            new.start()
            if not new.started.wait(6.0):
                raise RuntimeError(getattr(new, "err", "") or "采集未就绪")
            # The new device is a new acoustic stream.  Do not let the decoder
            # align its first samples against the previous microphone's tail.
            self.features.reset_stream()
            self._drop_all_queued_asr()
            self.features.warm(self.asr)
            print(f"[capture] 麦克风设置已生效：mode={self.cfg.get('mic_mode') or 'off'} "
                  f"device={self.cfg.get('mic_device') or '默认'} "
                  f"gain={self.cfg.get('mic_gain') or 1.0}", flush=True)
        except Exception as e:  # noqa: BLE001
            # 重建失败不能把整个程序带走：说清楚，等用户再改一次
            print(f"[capture] 麦克风设置未能生效: {e}", flush=True)
            self._state("error", f"麦克风设置未能生效：{e}")

    def apply_settings(self, patch: dict):
        # Older callers only send show_original; fold it into the display mode
        if "subtitle_mode" not in patch and "show_original" in patch:
            patch = dict(patch)
            patch["subtitle_mode"] = "both" if patch["show_original"] else "trans"
        if "export_mode" in patch:
            patch = dict(patch, export_mode=C.normalize_export(patch["export_mode"]))
        if "lang" in patch:
            new = patch["lang"]
            self.cfg["lang"] = new
            v = None if new in (None, "auto") else new
            if self.asr is not None and v != self.asr.lang:
                # Release the streaming decoder before routing: while attached
                # it owns Whisper's raw model and the router must not evict it
                # underneath a live decoder. Reattach only if the new route
                # still uses Whisper.
                self.features.reset_stream()
                self.asr.set_lang(v)
                self.features.warm(self.asr)
                self.last_partial_src = ""
                self.last_final_src = ""
                self._utt_committed = ""
                self._utt_last_hyp = ""
                self._last_out = ""; self._last_src = ""
                print(f"[ui] 识别语言 → {new}", flush=True)
        for k in ("font_scale", "bg_opacity", "width_ratio", "max_height_ratio",
                  "max_lines", "history_count", "show_original", "subtitle_mode",
                  "export_mode", "anchor_x", "anchor_y", "idle_clear_s",
                  "tick_ms", "partial_interval_s", "min_partial_chars", "partial_min_growth_ms",
                  "hotwords", "replace_rules", "hotword_fuzzy", "hotword_fuzzy_sim",
                  "normalize_numbers", "ja_punctuate",
                  "hotkeys", "obs_source", "obs_port", "mic_mode", "mic_device", "mic_gain",
                  "target_langs", "asr_max_engines"):
            if k in patch and patch[k] is not None:
                self.cfg[k] = patch[k]
        if any(k in patch and patch[k] is not None
               for k in ("mic_mode", "mic_device", "mic_gain")):
            # 这三项只存配置不会改变正在跑的采集流，必须重建设备
            self._restart_capture()
        self.cfg["show_original"] = self.cfg.get("subtitle_mode", "both") in ("both", "orig")
        # Draft cadence can be retuned live; no need to rebuild the segmenter
        self.tick_ms = max(20, int(self.cfg.get("tick_ms") or 100))
        self.partial_interval_s = max(0.1, float(self.cfg.get("partial_interval_s") or 0.30))
        self.min_partial_chars = max(1, int(self.cfg.get("min_partial_chars") or MIN_PARTIAL_CHARS))
        self.partial_min_growth_s = max(0.02, float(self.cfg.get("partial_min_growth_ms") or 150) / 1000)
        self.seg.set_params(tick_ms=self.tick_ms, partial_interval_s=self.partial_interval_s,
                            partial_min_growth_s=self.partial_min_growth_s)
        # Hotword/replacement edits (settings page or the dictionary file) take effect now
        if any(k in patch for k in ("hotwords", "replace_rules", "hotword_fuzzy", "hotword_fuzzy_sim")):
            self.replacer = Replacer.from_config(self.cfg, verbose=DBG)
            print(f"[hot] 规则更新：{len(self.replacer)} 条替换、{len(self.replacer.hotwords)} 个热词",
                  flush=True)
        # Text-tidying switches can be flipped live too
        if any(k in patch for k in ("normalize_numbers", "ja_punctuate")):
            self.normalize_numbers = bool(self.cfg.get("normalize_numbers", True))
            self.ja_punctuate = bool(self.cfg.get("ja_punctuate", True))
            print(f"[norm] 数字规范化={self.normalize_numbers}、日语句读={self.ja_punctuate}", flush=True)
        if any(k in patch for k in ("obs_source", "obs_port")):
            self._obs_restart()
        # Switching from source-only to a translated mode: warm the model now, so the first
        # sentence doesn't pay the full load. Startup skips the warm-up in source-only mode.
        if display_mode(self.cfg) != "orig" and not self._warmed:
            self._request_warm()
        self.overlay.apply_cfg()

    def _request_warm(self):
        """Ask the translation thread to warm the model, if it is up and we are not already warm."""
        loop = getattr(self, "mt_loop", None)
        if loop is None or getattr(self, "translator", None) is None or self._warmed:
            return
        try:
            loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._warm_local()))
        except Exception:  # noqa: BLE001
            pass

    def _drop_pending_partials(self):
        """Draft-first: when the ASR falls behind, stale drafts are worthless, keep only the newest."""
        keep = []
        while True:
            try:
                item = self.asr_q.get_nowait()
            except queue.Empty:
                break
            if item[0] == "final":
                keep.append(item)
            else:
                self.dropped += 1
        for item in keep:
            try:
                self.asr_q.put_nowait(item)
            except queue.Full:
                pass

    def _drop_all_queued_asr(self):
        """Discard queued audio from before a pause/clear boundary."""
        self._asr_epoch += 1
        while True:
            try:
                self.asr_q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                break

    def _submit(self, kind, audio):
        if kind == "partial":
            self._drop_pending_partials()
        epoch = self._asr_epoch
        try:
            self.asr_q.put_nowait((kind, audio, time.perf_counter(), epoch))
        except queue.Full:
            try:
                self.asr_q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self.asr_q.put_nowait((kind, audio, time.perf_counter(), epoch))
            except queue.Full:
                pass

    # ---------------- ASR ----------------
    def _asr_worker(self):
        while True:
            # Let a final flushed by stop() through, then retire once the queue
            # is empty.  Waiting on an Event rather than polling the stop flag
            # closes the race where the worker exits just before the flush.
            if self._asr_done.is_set() and self.asr_q.empty():
                break
            try:
                item = self.asr_q.get(timeout=0.1)
            except queue.Empty:
                continue
            kind, audio, t_recv = item[:3]
            epoch = item[3] if len(item) > 3 else self._asr_epoch
            if epoch != self._asr_epoch:
                self.dropped += 1
                continue
            try:
                self._handle(kind, audio, t_recv, epoch)
            except Exception as e:  # noqa: BLE001
                print(f"[asr] 异常: {e}", flush=True)

    def _target_langs(self) -> list[str]:
        """Configured translation targets, deduplicated and capped at two.

        Empty means "simplified Chinese", which is what every version before this one
        did, so an untouched settings.json keeps the old single-line behaviour.
        """
        raw = self.cfg.get("target_langs") or []
        if isinstance(raw, str):
            raw = raw.replace(",", " ").replace(";", " ").split()
        out: list[str] = []
        for item in raw:
            code = str(item).strip().lower()
            if code and code not in out:
                out.append(code)
        if len(out) > 2:
            print(f"[mt] target_langs 最多显示两种译文，已忽略 {out[2:]}", flush=True)
        return out[:2]

    def _handle(self, kind, audio, t_recv, epoch=None):
        """Draft with streaming ASR when enabled; finalise with whole-slice ASR.

        Streaming output is always a draft, including its ``is_final`` events.
        The latter only mean that decoder's own rolling window ended; promoting
        their greedy text to the durable subtitle would bypass the router's
        normal whole-sentence decode and lower final quality.
        """
        if self.asr is None:
            return
        if epoch is None:
            epoch = self._asr_epoch
        if self.features.mode in ("on", "true", "1", "yes", "whisper", "auto", "sherpa"):
            t0 = time.perf_counter()
            updates = self.features.feed(kind, audio)
            if updates is not None:
                if epoch != self._asr_epoch:
                    return
                lang = self.features.detected_lang
                if lang == "auto":
                    lang = None
                for update in updates:
                    confirmed_len = getattr(update, "committed_len", len(update.stable_text))
                    bright = update.stable_text[:confirmed_len]
                    self._consume_asr(
                        "partial", audio, t_recv,
                        {
                            "text": update.text,
                            "_stable": bright,
                            "lang": lang,
                            "ms": (time.perf_counter() - t0) * 1000.0,
                        },
                    )
                if kind == "final":
                    res = self.asr.transcribe(audio, partial=False)
                    if epoch == self._asr_epoch and res:
                        self._consume_asr("final", audio, t_recv, res)
                return
        res = self.asr.transcribe(audio, partial=(kind == "partial"))
        if not res or epoch != self._asr_epoch:
            return
        self._consume_asr(kind, audio, t_recv, res)

    def _consume_asr(self, kind, audio, t_recv, res):
        text = clean_out(res.get("text") or "")
        if not text or is_junk(text):
            return

        # --- number normalisation / Japanese punctuation ------------------------
        # Runs before the hotword pass so rules, overlay, transcript and MT all see
        # the same string; the draft branch below re-anchors the committed prefix.
        if self.normalize_numbers or self.ja_punctuate:
            text = tidy_text(text, res.get("lang") or self.cfg.get("lang") or "",
                             numbers=self.normalize_numbers, punctuate_ja=self.ja_punctuate)
            if not text or is_junk(text):
                return

        # --- hotwords / replacement rules -------------------------------------
        # Applied right after clean_out(), before the overlay, the translator and any
        # file write, so screen / history / archive / MT input all see the same text.
        # A dict is kept only when a rule actually fired, so the common case stays cheap.
        if self.replacer.active:
            raw = text
            text = self.replacer.apply(text)
            if text != raw:
                # The confirmed prefix must be *the same characters of the same output*,
                # not the same count: a rule that shortened the sentence would otherwise
                # leave the last character or two un-highlighted. Recommitting (grow-only)
                # restores the two-colour split without ever letting text go backwards.
                self._utt_committed = _lcp(self._utt_committed, text)
                self._utt_last_hyp = text
        stable_raw = res.get("_stable")
        stable = ""
        if kind == "partial" and stable_raw is not None:
            stable = clean_out(str(stable_raw))
            if (self.normalize_numbers or self.ja_punctuate) and stable:
                stable = tidy_text(stable, res.get("lang") or self.cfg.get("lang") or "",
                                   numbers=self.normalize_numbers, punctuate_ja=self.ja_punctuate)
            if self.replacer.active and stable:
                stable = self.replacer.apply(stable)
        if not text or is_junk(text):
            return

        # "orig" never draws or saves a translation, so don't pay for the MT model at all
        orig_only = display_mode(self.cfg) == "orig"

        if kind == "partial":
            same_draft = text == self.last_partial_src
            if text == self.last_final_src:
                return
            # A streaming baseline can stay character-for-character identical
            # while its hold-back finishes and more of the prefix turns bright.
            # Repaint that change, but do not re-run recognition statistics or
            # draft translation for text the user already saw.
            if same_draft and len(stable) <= len(self._utt_committed):
                return
            if len(_norm(text)) < self.min_partial_chars:
                return
            # Stable prefix: only the common prefix with the previous frame's hypothesis counts as confirmed.
            # The confirmed part only ever grows and is never rewritten; everything else may change each frame.
            if stable and text.startswith(stable):
                # Stream ASR already tells us which prefix is stable; never
                # mark the changing provisional suffix as committed.
                self._utt_committed = stable if len(stable) >= len(self._utt_committed) else self._utt_committed
            else:
                lcp = _lcp(self._utt_last_hyp, text)
                if len(lcp) > len(self._utt_committed):
                    self._utt_committed = lcp
            if not text.startswith(self._utt_committed):
                self._utt_committed = _lcp(self._utt_committed, text)
            self._utt_last_hyp = text
            self.last_partial_src = text
            # With history subtitles on, the previous translation is already dimmed above, so don't reserve a placeholder here
            placeholder = ("" if orig_only or int(self.cfg.get("history_count") or 0) > 0
                           else self._last_out)
            self.overlay.set_subtitle(text, placeholder, provisional=True,
                                      committed_len=len(self._utt_committed))
            self._obs_push("partial", text, "")
            # Cadence instrumentation: how often a new draft actually reaches the screen
            now = time.perf_counter()
            self._push_stat("partial", res["ms"])
            if self._last_partial_emit:
                self._push_stat("partial_gap", now - self._last_partial_emit)
            self._last_partial_emit = now
            # Don't translate mid-sentence: saves tokens, keeps the translation stable, no latency cost
            if same_draft or orig_only or not self.cfg.get("translate_partial", False):
                return
        else:
            if text == self.last_final_src:
                return
            self.last_final_src = text
            self.last_partial_src = ""
            self._utt_committed = ""
            self._utt_last_hyp = ""
            self.stats["seg"] += 1
            self._push_stat("asr", res["ms"])
            self.features.label_for(self.stats["seg"], audio)

        lang = res.get("lang") or self.cfg.get("lang") or "en"
        dur = (len(audio) / 16000.0) if (kind == "final" and audio is not None) else 0.0
        if orig_only:
            # Source-only mode: show and save straight away, no translation request
            self._emit_final(text, "", lang, t_recv, res["ms"], 0.0, dur, seq=self.stats["seg"])
            return
        seq = self.stats["seg"] if kind == "final" else None
        self.mt_loop.call_soon_threadsafe(
            self._mt_enqueue, (kind, text, lang, t_recv, res["ms"], dur, seq)
        )

    # ---------------- Translation scheduling ----------------
    def _mt_enqueue(self, item):
        if len(item) == 6:
            item = (*item, None)
        kind, text, lang, t_recv, asr_ms, dur, seq = item
        norm = _norm(text)

        if kind == "final" and self._last_mt is not None and self._last_mt[0] == norm:
            with self._pend_lock:
                self._pending = None
            self._reused += 1
            self._emit_final(text, self._last_mt[1], lang, t_recv, asr_ms, mt_ms=0.0, dur=dur, seq=seq)
            return

        with self._pend_lock:
            cur = self._pending
        if cur is not None and cur[0] == "final" and kind == "partial":
            return
        if kind == "final":
            self.overlay.set_subtitle(text, "", provisional=True)
        with self._pend_lock:
            self._pending = item

        if (
            kind == "final"
            and self._cur_task is not None
            and not self._cur_task.done()
            and self._cur_item is not None
            and self._cur_item[0] == "partial"
        ):
            self._cur_task.cancel()

    async def _mt_consumer(self):
        while True:
            with self._pend_lock:
                item, self._pending = self._pending, None
            if item is None:
                await asyncio.sleep(0.02)
                continue
            self._cur_item = item
            self._cur_task = asyncio.ensure_future(self._do_translate(*item))
            try:
                await self._cur_task
            except asyncio.CancelledError:
                pass
            except Exception as e:  # noqa: BLE001
                print(f"[mt] 翻译异常: {e}", flush=True)
            finally:
                self._cur_task = None
                self._cur_item = None

    async def _do_translate(self, kind, text, lang, t_recv, asr_ms, dur=0.0, seq=None):
        if self.translator is None:
            # 翻译后端没起来（最常见的是 ollama 不在）时以前直接 return：这句既不
            # 显示也不落盘，用户看到的就是"一直没识别出东西"。
            self._show_source_only(kind, text, lang, t_recv, asr_ms, dur, seq=seq)
            return
        if DBG:
            print(f"[dbg] MT <<{text}>> lang={lang} asr={asr_ms:.0f}ms", flush=True)
        t0 = time.perf_counter()
        out = await self.translator.translate(text, lang, self.ctx, self._target_langs())
        mt_ms = (time.perf_counter() - t0) * 1000
        # A dict here means "this translation was made from longer/shorter text than
        # `text`": the video ran on without the audio (see _emit_tail) and the picture
        # has moved past the sentence, so the line is dropped instead of shown late.
        if isinstance(out, dict):
            self.dropped += 1
            # 正文不进日志（打包版的 stdout 就是 LANlisten.log）
            print("[mt] 跳过（画面已越过这一句）", flush=True)
            return
        if not out:
            # 译文为空（None 或空串）时同样不能吞掉原文：退回"只显示原文"。
            if out is None and not self._mt_err_notified:
                self._mt_err_notified = True
                self._state("error", "[mt] 翻译失败，字幕只显示原文")
            self._show_source_only(kind, text, lang, t_recv, asr_ms, dur, seq=seq)
            return
        self._last_mt = (_norm(text), out)
        if DBG:
            print(f"[dbg] MT => {out!r} ({mt_ms:.0f}ms)", flush=True)

        if kind == "final":
            self._emit_final(text, out, lang, t_recv, asr_ms, mt_ms, dur, seq=seq)
        else:
            self.overlay.set_subtitle(text, out, provisional=True)
            self._obs_push("partial", text, out)

    def _show_source_only(self, kind, text, lang, t_recv, asr_ms, dur=0.0, seq=None):
        """Translation unavailable: show and save the original instead of dropping it."""
        if kind == "final":
            self._emit_final(text, "", lang, t_recv, asr_ms, 0.0, dur, seq=seq)
        else:
            self.overlay.set_subtitle(text, "", provisional=True)
            self._obs_push("partial", text, "")

    def _emit_final(self, text, out, lang, t_recv, asr_ms, mt_ms, dur=0.0, seq=None):
        if out and self.ctx:
            self.ctx.push(text, out)
        # What goes into history is the previous sentence; the current one stays highlighted so it doesn't show twice
        if self._last_src:
            self.overlay.push_history(self._last_src, self._last_out)
        self._last_src = text
        self._last_out = out
        e2e = (time.perf_counter() - t_recv) * 1000 + self.silence_ms
        self._push_stat("e2e", e2e)
        if out:
            self._push_stat("mt", mt_ms)
        # 这一行会落进 %APPDATA%\LANlisten\LANlisten.log：只写耗时，字幕正文一律不写
        cost = f"切句 0.3s + ASR {asr_ms/1000:.2f}s"
        if out:
            cost += f" + 译 {mt_ms/1000:.2f}s"
        print(f"[{self.stats['seg']:03d}] ({lang}) {cost} + 端到端 {e2e/1000:.2f}s",
              flush=True)
        if DBG:
            print(f"[dbg] {text}" + (f"   =>   {out}" if out else ""), flush=True)
        speaker_display = self.features.speaker_for(seq)[1]
        self.overlay.set_subtitle(text, out, provisional=False, speaker=speaker_display)
        self._obs_push("final", text, out)
        self._save_transcript(lang, text, out)
        self._save_cues(lang, text, out, t_recv, dur)
        if seq is None:
            seq = self.stats["seg"]
        self.features.record_final(
            seq, self.session_dir, lang, text, out,
            end_s=t_recv - self._t0, dur_s=dur,
        )
        self._last_show = time.perf_counter()
        if self.on_seg:
            try:
                self.on_seg(self.stats["seg"])
            except Exception:  # noqa: BLE001
                pass

    def _session_dir(self):
        """Subtitle directory for this run: transcripts/2026-12-06_143012/

        建不出来时返回 None 并记住失败：以前每写一句都会拿新时间戳再建一次目录，
        权限不足或磁盘满时会不停重试、不停失败，日志被刷满。调用方都要能容忍 None。
        """
        if self.session_dir is not None:
            return self.session_dir
        if self._session_failed:
            return None
        try:
            d = C.data_dir() / "transcripts" / time.strftime("%Y-%m-%d_%H%M%S")
            d.mkdir(parents=True, exist_ok=True)
        except Exception as e:  # noqa: BLE001
            self._session_failed = True
            print(f"[transcript] 建不了字幕目录，本次不再写文件: {e}", flush=True)
            return None
        self.session_dir = d
        self.live = LiveView(d)
        return self.session_dir

    def _save_transcript(self, lang: str, src: str, dst: str):
        """Append to transcript.txt and refresh the Markdown / HTML views (follows export_mode)."""
        if not self.cfg.get("save_transcript", True):
            return
        mode = C.resolve_export(self.cfg)
        text = (src or "") if mode in ("both", "orig") else ""
        trans = (dst or "") if mode in ("both", "trans") else ""
        if not text and not trans:
            return
        t = time.time()
        try:
            d = self._session_dir()
            if d is None:
                return
            p = d / "transcript.txt"
            with open(p, "a", encoding="utf-8", buffering=1) as f:
                f.write(f"[{time.strftime('%H:%M:%S')}] ({lang}) {text or trans}\n")
                if text and trans:
                    f.write(f"                        {trans}\n")
            if self.live is not None:
                self.live.add(lang, text, trans, t)
                self.live.write()
        except Exception as e:  # noqa: BLE001
            print(f"[transcript] 写入失败: {e}", flush=True)

    def _save_cues(self, lang: str, src: str, dst: str, t_recv: float, dur: float = 0.0):
        """Write each sentence as SRT + VTT (one set per run, timed from this launch)."""
        # save_transcript 是总开关：PRIVACY.md 承诺它为 false 时一个字节都不写
        if not self.cfg.get("save_transcript", True):
            return
        if not self.cfg.get("save_subtitle_file", True):
            return
        try:
            d = self._session_dir()
            if d is None:
                return
            sp, vp = d / "subtitle.srt", d / "subtitle.vtt"
            if not self._cue_init:
                self._cue_init = True

            end = max(self._prev_end + 0.2, t_recv - self._t0)
            start = max(self._prev_end, end - max(0.6, dur))
            if end - start > 12.0:
                start = end - 12.0
            self._cue_i += 1
            self._prev_end = end

            mode = C.resolve_export(self.cfg)
            parts = []
            if mode in ("both", "trans") and (dst or "").strip():
                parts.append(dst.strip())
            if mode in ("both", "orig") and (src or "").strip():
                parts.append(src.strip())
            body = "\n".join(parts) or (src or "").strip() or (dst or "").strip()

            with open(sp, "a", encoding="utf-8", buffering=1) as f:
                f.write(f"{self._cue_i}\n{_fmt_ts(start)} --> {_fmt_ts(end)}\n{body}\n\n")
            if not vp.exists():
                vp.write_text("WEBVTT\n\n", encoding="utf-8")
            with open(vp, "a", encoding="utf-8", buffering=1) as f:
                f.write(f"{self._cue_i}\n{_fmt_ts(start, True)} --> {_fmt_ts(end, True)}\n{body}\n\n")
        except Exception as e:  # noqa: BLE001
            print(f"[subtitle] 写入失败: {e}", flush=True)

    def finalize_transcript(self) -> tuple:
        """Return (directory, cue count). Returns (None, 0) if nothing was written."""
        return (self.session_dir, self._cue_i) if self.session_dir else (None, 0)

    # ---------------- Idle clearing ----------------
    def _idle_watch(self):
        self._last_show = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(0.5)
            idle_s = float(self.cfg.get("idle_clear_s", 7.0) or 7.0)
            if time.perf_counter() - self._last_show > idle_s and not self._cleared:
                self.overlay.clear()
                self._cleared = True
                self._last_show = time.perf_counter()
            elif time.perf_counter() - self._last_show <= idle_s:
                self._cleared = False

    def _mt_worker(self):
        asyncio.set_event_loop(self.mt_loop)
        try:
            self.ctx = Ctx()

            async def runner():
                self.translator = make_translator(self.cfg, self.token, glossary=self.glossary)
                await self.translator.__aenter__()
                asyncio.ensure_future(self._mt_consumer())
                self.mt_ready.set()
                # Source-only mode never asks for a translation, so don't spend 8 s of VRAM on the warmup
                if hasattr(self.translator, "warm") and display_mode(self.cfg) != "orig":
                    asyncio.ensure_future(self._warm_local())
                while not self._stop.is_set():
                    await asyncio.sleep(0.2)
                # Keep the loop alive while the main thread flushes the last translations,
                # otherwise the consumer dies mid-request and the final line is lost.
                try:
                    grace = float(self.cfg.get("exit_drain_s", 6.0) or 0.0) + 2.0
                except (TypeError, ValueError):
                    grace = 8.0
                try:
                    await asyncio.to_thread(self._mt_drained.wait, grace)
                except Exception:  # noqa: BLE001
                    pass
                if self.cfg.get("unload_model_on_exit", True):
                    await self._unload_model()
                await self.translator.__aexit__()

            self.mt_loop.run_until_complete(runner())
        except Exception as e:  # noqa: BLE001
            print(f"[mt] 翻译线程退出: {e}", flush=True)
            self.mt_ready.set()

    async def _warm_local(self):
        """Warm the local model + system prompt into VRAM in the background so the first sentence doesn't wait an extra 5 s."""
        t0 = time.perf_counter()
        try:
            ok, msg = await self.translator.warm()
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t0
        if ok:
            self._warmed = True
            print(f"[mt] 本地模型就绪 {dt:.1f}s（{msg}）", flush=True)
        else:
            print(f"[mt] 本地模型唤醒失败 {msg}", flush=True)
            try:
                if self.stats["seg"] == 0:
                    self.overlay.set_subtitle("", "LANlisten · 本地模型未就绪，将改用云端", provisional=True)
            except Exception:  # noqa: BLE001
                pass

    async def _unload_model(self):
        """Drop the local model from VRAM on exit (the ollama service keeps running).

        Ollama would otherwise hold the weights for ``ollama_keep_alive`` (24h by default),
        which is several GB of VRAM doing nothing after the window is closed.
        """
        fn = getattr(getattr(self, "translator", None), "unload", None)
        if fn is None:
            return
        try:
            if await fn():
                self._warmed = False
                print("[mt] 已卸载本地模型，显存已释放（ollama 服务仍在）", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[mt] 卸载本地模型失败: {e}", flush=True)

    # ---------------- Teardown ----------------
    def _drain_pending(self) -> None:
        """Give the last sentence a chance to finish translating, then write the rest untranslated.

        Without this the translation consumer is torn down mid-flight and the last lines
        never reach transcript.txt even though they were recognised: they simply had no
        translation yet. Waiting briefly keeps the file complete; the fallback write makes
        sure a slow model costs a translation, not the whole sentence.
        """
        try:
            wait_s = float(self.cfg.get("exit_drain_s", 6.0) or 0.0)
        except (TypeError, ValueError):
            wait_s = 6.0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < wait_s:
            with self._pend_lock:
                idle = self._pending is None
            if idle and self._cur_task is None:
                break
            time.sleep(0.02)
        with self._pend_lock:
            left, self._pending = self._pending, None
        if left is None:
            return
        try:
            _kind, text, lang, t_recv, asr_ms, dur = left[:6]
            _seq = left[6] if len(left) > 6 else None
        except (TypeError, ValueError):
            return
        if _kind != "final":
            # A leftover draft is not a sentence: the final it belongs to either came
            # through already or is being written by the consumer. Drop it silently.
            return
        print("[app] 退出前仍有句子未译完，先按原文写入字幕文件", flush=True)
        try:
            self._emit_final(text, "", lang, t_recv, asr_ms, 0.0, dur, seq=_seq)
        except Exception as e:  # noqa: BLE001
            print(f"[app] 补写失败: {e}", flush=True)

    def stop(self):
        self._stop.set()
        self._closing = True
        try:
            if self.cap is not None:
                self.cap.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._feeder is not None:
                self._feeder.join(timeout=0.3)
        except Exception:  # noqa: BLE001
            pass
        # Finish the sentence that was still in the VAD segmenter.  Its whole
        # slice goes through the authoritative offline decoder above.
        try:
            if not self.paused and getattr(self, "seg", None) is not None:
                tail = self.seg.flush()
                if tail is not None and len(tail) > 0:
                    self._submit("final", tail)
        except Exception as e:  # noqa: BLE001
            print(f"[asr] 退出前收尾失败: {e}", flush=True)
        try:
            self._asr_done.set()
            t = getattr(self, "_asr_thread", None)
            if t is not None and t is not threading.current_thread():
                t.join(timeout=30.0)
                if t.is_alive():
                    print("[asr] 等待尾部识别超时", flush=True)
            # Translation enqueue is posted to the event loop from the ASR
            # thread; a round trip guarantees the final has become _pending
            # before _drain_pending decides there is nothing left to wait for.
            loop = getattr(self, "mt_loop", None)
            if loop is not None and not loop.is_closed():
                synced = threading.Event()
                loop.call_soon_threadsafe(synced.set)
                synced.wait(timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        # Audio is stopped, so the queue can only shrink: let the last translations land,
        # then tell the translation thread it may tear the loop down.
        self._drain_pending()
        self._mt_drained.set()
        try:
            if self.overlay is not None:
                self.overlay.clear()
        except Exception:  # noqa: BLE001
            pass
        a, e, m = self.stats["asr"], self.stats["e2e"], self.stats["mt"]
        print(f"\n[app] 结束  句数={self.stats['seg']}  复用={self._reused}  丢弃={self.dropped}"
              f"  ASR均值={np.mean(a) if a else 0:.0f}ms"
              f"  翻译均值={np.mean(m) if m else 0:.0f}ms"
              f"  端到端均值={np.mean(e) if e else 0:.0f}ms", flush=True)
        gaps, pd = self.stats.get("partial_gap") or [], self.stats.get("partial") or []
        if gaps:
            def _pct(xs, q):
                xs = sorted(xs)
                return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]
            print(f"[app] 草稿更新间隔 n={len(gaps)}"
                  f"  p50={_pct(gaps, 0.5) * 1000:.0f}ms  p95={_pct(gaps, 0.95) * 1000:.0f}ms"
                  f"  草稿ASR均值={np.mean(pd):.0f}ms  max={max(pd):.0f}ms", flush=True)
        if self.replacer.active:
            print(f"[hot] 本次统计：{self.replacer.summary()}", flush=True)
        # Drop the streaming decoder's model reference before asking the router
        # to unload; otherwise the pinned engine cannot actually leave VRAM.
        try:
            self.features.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            if getattr(self, "asr", None) is not None:
                self.asr.unload_all()
                self.asr = None
                print("[asr] 已释放识别引擎", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[asr] 释放识别引擎失败: {e}", flush=True)


# ---------------- Process-level helpers ----------------
_INSTANCE_HANDLE = None


def _single_instance() -> bool:
    global _INSTANCE_HANDLE
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateMutexW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.CreateMutexW(None, True, C.MUTEX_NAME)
        if not h:
            return True
        if ctypes.get_last_error() == 183:
            k32.CloseHandle(h)
            return False
        _INSTANCE_HANDLE = h
        return True
    except Exception:  # noqa: BLE001
        return True


def _mb(msg: str, title: str = APP) -> None:
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, msg, title, 0x10)
    except Exception:  # noqa: BLE001
        pass


class _Null:
    """Stand-in used when there is no console and no log file, so print() never blows up."""

    def write(self, s):  # noqa: D401
        return len(s) if s else 0

    def flush(self):
        pass

    def isatty(self):
        return False

    def close(self):
        pass


def _redirect_log():
    # A real console (launched from cmd/PowerShell) keeps its own output.
    # Redirected pipes/files are not a console: without this distinction,
    # launching from CI or a shortcut with redirected stdio suppresses the
    # durable %APPDATA%\LANlisten\LANlisten.log entirely.
    try:
        if sys.stdout is not None and sys.stderr is not None and sys.stdout.isatty() and sys.stderr.isatty():
            return None
    except (AttributeError, OSError, ValueError):
        pass
    try:
        p = C.log_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        # 此时还没读配置，只能用常量上限：超过 LOG_MAX_MB 就把旧日志挪成 .1（覆盖上一份）
        try:
            if p.exists() and p.stat().st_size > LOG_MAX_MB * 1024 * 1024:
                os.replace(p, p.with_name(p.name + ".1"))
        except Exception:  # noqa: BLE001
            pass  # 轮转失败不该连日志都写不了
        f = open(p, "a", encoding="utf-8", buffering=1)
    except Exception:  # noqa: BLE001
        f = _Null()
    sys.stdout = sys.stderr = f
    try:
        print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} 启动 =====", flush=True)
    except Exception:  # noqa: BLE001
        pass
    return f


class App:
    def __init__(self, cfg: dict, args):
        self.cfg = cfg
        self.args = args
        # build_ui 先于 Pipeline 创建；面板保存术语时要能失效翻译线程正在用的同一份缓存
        self.glossary = glossary_file.Glossary(glossary_file.terms_path(self.cfg))
        self.quit_evt = threading.Event()
        self.overlay: SubtitleOverlay | None = None
        self.pipeline: Pipeline | None = None
        self.tray = None
        self.panel = None
        self.hotkeys = None
        self._save_timer = None
        self._save_lock = threading.Lock()
        self._library_window = None
        self._setup_dialog = None

    # ---- Persistence ----
    def save_now(self):
        C.save(self.cfg)

    def save_soon(self, delay: float = 0.6):
        with self._save_lock:
            if self._save_timer is not None:
                try:
                    self._save_timer.cancel()
                except Exception:  # noqa: BLE001
                    pass
            t = threading.Timer(delay, self.save_now)
            t.daemon = True
            t.start()
            self._save_timer = t

    # ---- UI callbacks ----
    def on_adjust_change(self, on: bool):
        if self.tray:
            self.tray.set_adjust(on)
        if self.panel:
            self.panel.set_adjust(on)

    def toggle_adjust(self):
        if not self.overlay:
            return
        self.overlay.toggle_adjust_mode()

    def set_mode(self, mode: str):
        """Display mode: "both" (source + translation), "orig" (source only), "trans"."""
        mode = mode if mode in ("both", "orig", "trans") else "both"
        self.cfg["subtitle_mode"] = mode
        self.cfg["show_original"] = mode in ("both", "orig")
        if self.pipeline:
            self.pipeline.apply_settings({"subtitle_mode": mode})
        elif self.overlay:
            self.overlay.apply_cfg({"subtitle_mode": mode})
        if self.tray:
            self.tray.set_mode(mode)
        if self.panel:
            self.panel.sync(self.cfg)
        self.save_soon()

    def toggle_orig(self):
        self.set_mode("trans" if self.cfg.get("show_original", True) else "both")

    def toggle_hist(self):
        """History subtitles: when on, use the configured line count (default 3); 0 when off."""
        want = 0 if int(self.cfg.get("history_count") or 0) > 0 else int(
            self.cfg.get("history_saved") or 3)
        self.cfg["history_saved"] = want if want > 0 else int(self.cfg.get("history_saved") or 3)
        self.cfg["history_count"] = want
        if self.pipeline:
            self.pipeline.apply_settings({"history_count": want})
        elif self.overlay:
            self.overlay.apply_cfg({"history_count": want})
        if self.tray:
            self.tray.set_hist(bool(want))
        if self.panel:
            self.panel.sync(self.cfg)
        self.save_soon()

    def on_settings(self, patch: dict):
        if "export_mode" in patch:
            patch = dict(patch, export_mode=C.normalize_export(patch["export_mode"]))
        if "subtitle_mode" in patch:
            mode = str(patch["subtitle_mode"])
            mode = mode if mode in ("both", "orig", "trans") else "both"
            patch = dict(patch, subtitle_mode=mode,
                         show_original=mode in ("both", "orig"))
        if self.pipeline:
            self.pipeline.apply_settings(patch)
        elif self.overlay:
            self.overlay.cfg.update(patch)
            self.overlay.apply_cfg()
        if "subtitle_mode" in patch and self.tray:
            self.tray.set_mode(str(patch["subtitle_mode"]))
        elif "show_original" in patch and self.tray:
            self.tray.set_show_orig(bool(patch["show_original"]))
        self.save_soon()

    def on_state(self, state: str, msg=None):
        if self.tray:
            self.tray.set_state(state)
            if state == "error" and msg:
                self.tray.notify(f"启动失败：{msg}")
            elif state == "running":
                self.tray.notify("正在监听系统声音，字幕会出现在屏幕上")

    def on_seg(self, n: int):
        if self.tray:
            self.tray.set_count(n)

    # ---- Construction ----
    def build_ui(self):
        from tray import Tray

        self.tray = Tray(
            on_toggle=lambda paused: self.pipeline and self.pipeline.set_paused(paused),
            on_clear=lambda: self.pipeline and self.pipeline.clear_subtitle(),
            on_quit=lambda: self.quit_evt.set(),
            on_adjust=self.toggle_adjust,
            on_orig=self.toggle_orig,
            on_hist=self.toggle_hist,
            on_mode=self.set_mode,
            on_settings=lambda: self.panel and self.panel.open(),
            on_open_log=self.open_log,
            on_open_dir=self.open_data_dir,
            on_transcripts=self.open_transcripts,
            on_live=self.open_live_text,
            on_obs=self.copy_obs_url,
            on_library=self.open_library,
            on_setup=self.open_model_setup,
            state="boot",
            # 托盘「清空日志」菜单项（tray.py 支持后自动接上）
            **_optional_kw(Tray, "on_clear_log", self.clear_log),
        )
        mode = str(self.cfg.get("subtitle_mode") or "both")
        self.tray.mode = mode if mode in ("both", "orig", "trans") else "both"
        self.tray.show_orig = self.tray.mode in ("both", "orig")
        self.tray.start()

        try:
            from panel import Panel

            self.panel = Panel(on_change=self.on_settings, on_adjust=self.toggle_adjust,
                               on_terms=self.glossary.invalidate,
                               on_library=self.open_library, on_setup=self.open_model_setup)
            self.panel.start()
            self.panel.sync(self.cfg)
        except Exception as e:  # noqa: BLE001
            print(f"[ui] 设置面板不可用: {e}", flush=True)
            self.panel = None

    def open_library(self):
        """Open the local subtitle library. May be called from tray or Tk."""
        if not self.panel:
            return
        self.panel.post(self._show_library)

    def _show_library(self):
        if not self.pipeline:
            return
        win = self._library_window
        try:
            if win is not None and win.winfo_exists():
                win.deiconify()
                win.lift()
                return
        except Exception:  # noqa: BLE001
            pass
        lib = self.pipeline.features.library_for_ui()
        if lib is None:
            return
        from library_ui import open_library_window

        def closed():
            self._library_window = None

        self._library_window = open_library_window(
            self.panel.root, lib, on_close=closed)

    def open_model_setup(self):
        if not self.panel:
            return
        self.panel.post(self._show_model_setup)

    def _show_model_setup(self):
        win = self._setup_dialog
        try:
            if win is not None and win.winfo_exists():
                win.deiconify()
                win.lift()
                return
        except Exception:  # noqa: BLE001
            pass
        from model_setup_ui import ModelSetupDialog
        self._setup_dialog = ModelSetupDialog(
            self.panel.root, self.cfg, on_apply=self.apply_hardware_profile,
            on_close=lambda: setattr(self, "_setup_dialog", None))

    def apply_hardware_profile(self, profile_cfg: dict):
        """Persist a wizard-selected hardware route; takes effect next launch."""
        keys = ("ollama_model", "ollama_num_ctx", "device", "asr_engine",
                "asr_max_engines", "hardware_profile", "asr_strategy", "asr_model",
                "asr_compute_type", "asr_cpu_threads", "asr_model_dir")
        for key in keys:
            if key in profile_cfg:
                self.cfg[key] = profile_cfg[key]
        self.save_now()
        if self.panel:
            self.panel.sync(self.cfg)
        print(f"[hardware] 已保存配置档 {self.cfg.get('hardware_profile')}；重启后生效", flush=True)

    def open_log(self):
        try:
            p = C.log_path()
            if not p.exists():
                p.touch()
            os.startfile(str(p))  # noqa: S606
        except Exception as e:  # noqa: BLE001
            print(f"[ui] 打开日志失败: {e}", flush=True)

    def clear_log(self):
        """清空 %APPDATA%\\LANlisten\\LANlisten.log（托盘菜单与 clear_log_on_exit 共用）。

        打包版里 sys.stdout 就指向这个文件，不能关掉别人正在用的句柄：先 flush，
        再用 "w" 截断即可（追加模式打开的句柄在截断后仍能继续写）。日志只有耗时统计，
        不含字幕正文，所以清空是安全的。
        """
        try:
            for s in (sys.stdout, sys.stderr):
                try:
                    s.flush()
                except Exception:  # noqa: BLE001
                    pass
            p = C.log_path()
            with open(p, "w", encoding="utf-8"):
                pass
            return True
        except Exception as e:  # noqa: BLE001
            print(f"[log] 清空日志失败: {e}", flush=True)
            return False

    def open_data_dir(self):
        try:
            os.startfile(str(C.data_dir()))  # noqa: S606
        except Exception as e:  # noqa: BLE001
            print(f"[ui] 打开目录失败: {e}", flush=True)

    def open_transcripts(self):
        """Open this run's transcript folder, creating it even before the first sentence."""
        try:
            d = self.pipeline._session_dir() if self.pipeline else None
            if d is None:
                # 目录建不出来或还在启动：退回到 transcripts 根目录
                d = C.data_dir() / "transcripts"
                d.mkdir(parents=True, exist_ok=True)
            os.startfile(str(d))  # noqa: S606
        except Exception as e:  # noqa: BLE001
            print(f"[ui] 打开字幕文件夹失败: {e}", flush=True)

    def copy_obs_url(self):
        """Put the OBS browser-source URL on the clipboard (tray entry)."""
        url = ""
        try:
            if self.pipeline:
                url = self.pipeline.obs_url()
        except Exception:  # noqa: BLE001
            url = ""
        if not url:
            url = f"http://127.0.0.1:{int(self.cfg.get('obs_port') or 8765)}/?show=partial&lang=both"
        ok = False
        try:
            import tkinter as tk

            r = tk.Tk()
            r.withdraw()
            r.clipboard_clear()
            r.clipboard_append(url)
            r.update()
            r.destroy()
            ok = True
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            try:
                import subprocess

                subprocess.run(["clip"], input=url.encode("utf-16-le"),
                               check=False, creationflags=0x08000000)
                ok = True
            except Exception:  # noqa: BLE001
                ok = False
        if not ok:
            # 两条复制路径都断了。以前这里会退回「把整条地址打进日志」，
            # 但日志里不该留明文令牌，所以改成开一个窗口让用户自己抄。
            try:
                import tkinter as tk
                from tkinter import messagebox

                r = tk.Tk()
                r.withdraw()
                messagebox.showinfo("OBS 源地址",
                                    "自动复制失败，请手动抄下这个地址：\n\n" + url,
                                    parent=r)
                r.destroy()
            except Exception:  # noqa: BLE001
                pass
        print(f"[obs] OBS 浏览器源地址（已{'复制' if ok else '生成'}）：{obs.mask_url(url)}", flush=True)
        if self.tray and ok:
            self.tray.notify(f"已复制 OBS 源地址：\n{url}")

    def open_live_text(self):
        """Open the auto-refreshing full-text view; a browser needs HTML, not raw Markdown."""
        try:
            d = self.pipeline._session_dir() if self.pipeline else None
            view = self.pipeline.live if self.pipeline else None
            if view is None:
                if d is None:
                    # 本次还没建目录（或建失败）：退回到 transcripts 根目录
                    d = C.data_dir() / "transcripts"
                    d.mkdir(parents=True, exist_ok=True)
                view = LiveView(d)
            p = view.ensure()
            os.startfile(str(p))  # noqa: S606
        except Exception as e:  # noqa: BLE001
            print(f"[ui] 打开实时全文失败: {e}", flush=True)

    # ---- Run ----
    def _prune_transcripts(self):
        """按 transcript_keep_days 删掉过期会话目录（0 = 永久保留）。

        每次启动建一个 transcripts\\<时间戳>\\，一年下来就是几千个目录、几百 MB 明文。
        保留期为正数时在启动阶段清一次；这里绝不能挡住启动，所以任何异常只留一行警告。
        """
        try:
            keep = int(self.cfg.get("transcript_keep_days") or 0)
        except (TypeError, ValueError):
            keep = 0
        if keep <= 0:
            return
        try:
            root = C.data_dir() / "transcripts"
            if not root.is_dir():
                return
            cutoff = time.time() - keep * 86400
            gone = 0
            for d in root.iterdir():
                if not d.is_dir():
                    continue
                # 目录名就是启动时间（本地时区），比 mtime 可靠：复制/移动不会改名字
                try:
                    stamp = time.mktime(time.strptime(d.name, "%Y-%m-%d_%H%M%S"))
                except (ValueError, OverflowError, OSError):
                    try:
                        stamp = d.stat().st_mtime
                    except OSError:
                        continue
                if stamp < cutoff:
                    shutil.rmtree(d, ignore_errors=True)
                    gone += 1
            if gone:
                print(f"[transcript] 清理 {gone} 个过期会话目录（保留 {keep} 天）", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[transcript] 清理过期目录失败: {e}", flush=True)

    def run(self) -> int:
        self.overlay = SubtitleOverlay(self.cfg, save_cb=self.save_soon,
                                       on_adjust_change=self.on_adjust_change)
        self.overlay.start()
        print(f"[app] 字幕层就绪 {self.overlay.hwnd}", flush=True)

        self.build_ui()

        self.pipeline = Pipeline(self.cfg, self.overlay,
                                 on_state=self.on_state, on_seg=self.on_seg,
                                 glossary=self.glossary)
        # 启动前清一次过期会话目录；放在主线程，避免和 _boot 线程里的落盘抢目录
        self._prune_transcripts()
        self.pipeline.boot(file_path=self.args.file, speed=self.args.speed)
        self.pipeline.exit_after_file = bool(self.args.file)
        self._start_hotkeys()

        t0 = time.time()
        while not self.quit_evt.wait(0.2):
            if self.args.seconds and time.time() - t0 > self.args.seconds:
                break
            if self.pipeline._stop.is_set():
                break

        print("[app] 正在退出…", flush=True)
        self.shutdown()
        return 0

    # ---- Global hotkeys ----
    def _start_hotkeys(self):
        """Register the configured combos; a combo already taken by another app is only logged."""
        try:
            from hotkey import HotkeyManager
        except Exception as e:  # noqa: BLE001
            print(f"[hotkey] 模块不可用: {e}", flush=True)
            return
        m = HotkeyManager()
        m.bind("pause", self._hk_pause)
        m.bind("mode", self._hk_mode)
        m.bind("hist", self.toggle_hist)
        m.bind("clear", lambda: self.pipeline and self.pipeline.clear_subtitle())
        m.bind("quit", lambda: self.quit_evt.set())
        m.add_config(self.cfg.get("hotkeys"))
        if not m._want:
            return
        self.hotkeys = m
        if m.start(1.5):
            print(f"[hotkey] 已注册: {', '.join(m.ok)}", flush=True)
        for why in m.failed:
            print(f"[hotkey] 未注册 {why}", flush=True)
        if m.failed:
            # 热键不生效是静默失败：用户按了没反应，只能靠这里说出来
            try:
                self.on_state("error", "热键未注册：" + ", ".join(m.failed))
            except Exception:  # noqa: BLE001
                pass

    def _hk_pause(self):
        if not self.pipeline:
            return
        want = not self.pipeline.paused
        self.pipeline.set_paused(want)
        if self.tray:
            self.tray.paused = want
            self.tray.set_state("paused" if want else "running")
        print(f"[hotkey] {'暂停' if want else '继续'}监听", flush=True)

    def _hk_mode(self):
        order = ("both", "orig", "trans")
        cur = str(self.cfg.get("subtitle_mode") or "both")
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "both"
        self.set_mode(nxt)
        print(f"[hotkey] 显示模式 → {nxt}", flush=True)

    def _ask_keep_transcript(self):
        """Ask on exit whether to keep or delete this run's transcripts."""
        if not self.cfg.get("ask_keep_transcript", True):
            return
        if getattr(self.args, "file", None):
            return
        try:
            d, n = self.pipeline.finalize_transcript() if self.pipeline else (None, 0)
        except Exception:  # noqa: BLE001
            return
        if not d or n <= 0:
            return
        try:
            import tkinter as tk
            from tkinter import messagebox

            r = tk.Tk()
            r.withdraw()
            r.attributes("-topmost", True)
            keep = messagebox.askyesno(
                "LANlisten",
                f"本次共 {n} 句字幕：\n{d}\n\n要保留吗？\n（选「否」会删除这些文件）",
                parent=r,
            )
            r.destroy()
        except Exception as e:  # noqa: BLE001
            print(f"[transcript] 询问失败（默认保留）: {e}", flush=True)
            return
        if not keep:
            try:
                import shutil

                shutil.rmtree(d, ignore_errors=True)
                print(f"[transcript] 已删除 {d}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[transcript] 删除失败: {e}", flush=True)

    def shutdown(self):
        try:
            if self.tray:
                self.tray.set_state("boot")
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.pipeline:
                self.pipeline._obs_stop()
                self.pipeline.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.overlay:
                self.overlay.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.panel:
                self.panel.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.tray:
                self.tray.stop()
        except Exception as e:  # noqa: BLE001
            print(f"[app] tray: {e}", flush=True)
        try:
            if self.hotkeys:
                self.hotkeys.stop()
        except Exception:  # noqa: BLE001
            pass
        self._ask_keep_transcript()
        self.save_now()
        if self.cfg.get("clear_log_on_exit"):
            # 清空后不再写重要内容，只留下下面这行收尾标记
            self.clear_log()
        print("[app] 已退出", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog=APP, add_help=True)
    ap.add_argument("--lang", default=None, choices=["ja", "en", "ko", "zh", "auto"])
    ap.add_argument("--no-orig", action="store_true", help="只显示译文（不显示原文）")
    ap.add_argument("--orig-only", action="store_true", help="只显示原文（不显示译文）")
    ap.add_argument("--max-lines", type=int, default=None,
                    help="原文/译文各自最多几行（1~12）")
    ap.add_argument("--export", default=None, choices=["auto", "both", "orig", "trans"],
                    help="导出内容：auto=跟随显示模式，否则强制原文+译文/仅原文/仅译文")
    ap.add_argument("--list", action="store_true", help="列出可采集的回环设备")
    ap.add_argument("--device", default=None)
    ap.add_argument("--process", default=None, help="只抓这个进程的声音（exe 名或 pid）")
    ap.add_argument("--mic", default=None, choices=["off", "mix", "only"],
                    help="麦克风：off 只抓系统声音 / mix 系统声音+麦克风 / only 只听麦克风")
    ap.add_argument("--mic-device", default=None, help="麦克风名字片段或设备 id")
    ap.add_argument("--target-langs", default=None,
                    help="译文语言，逗号分隔；给两个就同时显示两种（如 zh,ja）")
    ap.add_argument("--model", action="append", default=None)
    ap.add_argument("--file", default=None, help="用音频文件代替系统声音（调试）")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--reset", action="store_true", help="重置配置后启动")
    args = ap.parse_args(argv)

    if args.list:
        print("回环设备:")
        for d in list_loopback_devices():
            print(" ", d)
        print("麦克风:")
        for d in list_mic_devices():
            print(" ", d)
        return 0

    _redirect_log()
    print(f"[app] {APP} 启动  argv={sys.argv}", flush=True)

    if not _single_instance():
        print(f"[app] 已有 {APP} 在运行，本次退出", flush=True)
        _mb(f"{APP} 已经在运行了。\n\n请看系统托盘里的图标。")
        return 0

    cfg = C.load()
    if args.reset:
        cfg = dict(C.DEFAULTS)
        C.save(cfg)
    if args.lang is not None:
        cfg["lang"] = args.lang
    if args.no_orig:
        cfg["subtitle_mode"] = "trans"
    if args.orig_only:
        cfg["subtitle_mode"] = "orig"
    if args.max_lines:
        cfg["max_lines"] = max(1, min(12, args.max_lines))
    if args.export:
        cfg["export_mode"] = C.normalize_export(args.export)
    cfg["show_original"] = cfg.get("subtitle_mode", "both") in ("both", "orig")
    if args.device:
        cfg["device"] = args.device
    if args.process:
        cfg["capture_mode"] = "process"
        cfg["target_process"] = args.process
    if args.mic:
        cfg["mic_mode"] = args.mic
    if args.mic_device:
        cfg["mic_device"] = args.mic_device
    if args.target_langs is not None:
        cfg["target_langs"] = [p for p in args.target_langs.replace(",", " ").split() if p]
    if args.model:
        cfg["models"] = args.model

    app = App(cfg, args)
    try:
        return app.run()
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        _mb(f"{APP} 异常退出：\n\n{e}\n\n日志：{C.log_path()}")
        try:
            app.shutdown()
        except Exception:  # noqa: BLE001
            pass
        return 1
    finally:
        # Safety net: make sure no thread/window keeps the process alive
        time.sleep(0.2)
        os._exit(0)


if __name__ == "__main__":
    main()
