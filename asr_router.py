"""ASR engine routing: pick whisper or sherpa-onnx per language, with an LRU model pool.

Priority (config: asr_engine)
  auto    ja→sherpa-ja   zh/yue→sensevoice   others (incl. ko, auto-detect)→whisper
  whisper all use whisper large-v3
  sherpa  ja→sherpa-ja   others→sensevoice

Note: Korean does not use SenseVoice — on short VAD-trimmed segments it inserts
spaces between syllables ("조 금만 생각 을" instead of "조금만 생각을"); whisper has no such issue.

Model pool (config: asr_max_engines, default 2)
  Engines are kept resident and reused, so switching back to a language you just used costs
  nothing. When a third engine would be needed the least recently used one is unloaded —
  unless it is in the middle of a sentence, which is never interrupted.
"""
from __future__ import annotations

import gc
import threading
import time

import numpy as np

import config as C

SR = 16000
DEFAULT_MAX_ENGINES = 2


class ModelNotInstalledError(RuntimeError):
    """No local ASR weights were found; the user needs the model wizard."""


class _Entry:
    """One resident engine plus its bookkeeping for the LRU pool."""

    __slots__ = ("kind", "impl", "used", "busy")

    def __init__(self, kind: str, impl):
        self.kind = kind
        self.impl = impl
        self.used = 0     # monotonic tick of the last use; higher is more recent
        self.busy = 0     # >0 while a sentence is being transcribed on this engine


class AsrRouter:
    def __init__(self, cfg: dict, lang: str | None = None, device: str | None = None,
                 verbose: bool = True):
        self.cfg = cfg or {}
        self.lang = lang
        self.device = device or "cuda"
        self.verbose = verbose
        self._engines: dict[str, _Entry] = {}
        self._kind: str | None = None
        self._tick = 0
        self._lock = threading.RLock()
        self.load_ms = 0.0
        self.failed: dict[str, str] = {}

    # ---------------- Selection ----------------
    def pick(self, lang: str | None = None) -> str:
        lang = lang if lang is not None else self.lang
        mode = str(self.cfg.get("asr_engine") or "auto").lower()
        if mode == "whisper":
            return "whisper"
        if mode == "sherpa":
            return "ja" if lang == "ja" else "sensevoice"
        # auto
        if lang == "ja":
            return "ja"
        if lang in ("zh", "yue"):
            return "sensevoice"
        return "whisper"

    @property
    def max_engines(self) -> int:
        raw = self.cfg.get("asr_max_engines", DEFAULT_MAX_ENGINES)
        try:
            n = int(raw)
        except (TypeError, ValueError):
            n = DEFAULT_MAX_ENGINES
        return max(1, min(4, n))

    @property
    def resident(self) -> list[str]:
        """Engine kinds currently in memory, least recently used first."""
        with self._lock:
            return [e.kind for e in sorted(self._engines.values(), key=lambda e: e.used)]

    # ---------------- Construction ----------------
    def _build(self, kind: str):
        t0 = time.perf_counter()
        if kind == "whisper":
            from asr import Asr

            model_dir = self.cfg.get("asr_model_dir") or C.find_model_dir(self.cfg)
            if not model_dir:
                raise ModelNotInstalledError(
                    "找不到 whisper large-v3 模型目录。\n"
                    "请把 models 文件夹放到 exe 同级，或用 config 里的 model_dir 指定；"
                    "也可从托盘/面板的“硬件与模型…”补齐。"
                )
            if self.verbose:
                print(f"[asr] whisper 模型 {model_dir}", flush=True)
            compute = str(self.cfg.get("asr_compute_type") or
                          ("float16" if self.device == "cuda" else "int8"))
            try:
                threads = max(1, int(self.cfg.get("asr_cpu_threads") or 6))
            except (TypeError, ValueError):
                threads = 6
            impl = Asr(model_dir, lang=self.lang, device=self.device,
                       compute_type=compute, cpu_threads=threads)
        else:
            from asr_sherpa import SherpaAsr

            impl = SherpaAsr(kind, lang=self.lang, verbose=self.verbose)
        impl.warmup()
        self.load_ms = (time.perf_counter() - t0) * 1000
        if self.verbose:
            print(f"[asr] 引擎 {kind} 就绪 {self.load_ms/1000:.1f}s", flush=True)
        return impl

    def _lru_victim(self) -> _Entry | None:
        idle = [e for e in self._engines.values() if e.busy == 0]
        if not idle:
            return None
        return min(idle, key=lambda e: e.used)

    def _evict(self, entry: _Entry) -> None:
        entry.impl = None
        del self._engines[entry.kind]
        if self.verbose:
            print(f"[asr] 卸载引擎 {entry.kind}（LRU，常驻 {len(self._engines)}/{self.max_engines}）",
                  flush=True)
        # whisper large-v3 holds several GB of VRAM; drop it for real before the next load
        gc.collect()
        try:
            import torch  # noqa: F401

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def _ensure(self, kind: str | None = None) -> _Entry:
        kind = kind or self.pick()
        with self._lock:
            entry = self._engines.get(kind)
            if entry is not None:
                self._tick += 1
                entry.used = self._tick
                self._kind = kind
                return entry

            # Make room first: never unload an engine that is mid-sentence
            while len(self._engines) >= self.max_engines:
                victim = self._lru_victim()
                if victim is None:
                    if self.verbose:
                        print("[asr] 引擎都在处理句子，暂不卸载（临时超出常驻上限）", flush=True)
                    break
                self._evict(victim)

            self._kind = kind
            try:
                impl = self._build(kind)
            except Exception as e:  # noqa: BLE001
                self.failed[kind] = f"{type(e).__name__}: {e}"
                if self.verbose:
                    print(f"[asr] 引擎 {kind} 失败: {self.failed[kind]}", flush=True)
                if kind != "whisper" and "whisper" not in self._engines:
                    # Fall back to whisper; it is the one engine that always works
                    print("[asr] 退回 whisper", flush=True)
                    self._kind = "whisper"
                    impl = self._build("whisper")
                    kind = "whisper"
                elif kind != "whisper" and "whisper" in self._engines:
                    self._kind = "whisper"
                    entry = self._engines["whisper"]
                    self._tick += 1
                    entry.used = self._tick
                    return entry
                else:
                    raise

            self._tick += 1
            entry = _Entry(kind, impl)
            entry.used = self._tick
            self._engines[kind] = entry
            return entry

    # ---------------- Public interface ----------------
    @property
    def impl(self):
        entry = self._engines.get(self._kind or "")
        return entry.impl if entry is not None else None

    def warmup(self):
        self._ensure(self.pick())

    def transcribe(self, audio: np.ndarray, partial: bool = False) -> dict | None:
        entry = self._ensure(self.pick())
        with self._lock:
            entry.busy += 1
        try:
            return entry.impl.transcribe(audio, partial=partial)
        finally:
            with self._lock:
                entry.busy -= 1

    def set_lang(self, lang: str | None):
        if lang == self.lang:
            return
        self.lang = lang
        kind = self.pick()
        entry = self._engines.get(kind)
        if entry is None:
            if self.verbose:
                print(f"[asr] 切换引擎 → {kind}", flush=True)
            self._ensure(kind)
        else:
            self._tick += 1
            entry.used = self._tick
            self._kind = kind
            impl = entry.impl
            if impl is not None and hasattr(impl, "set_lang"):
                impl.set_lang(lang)

    def unload_all(self):
        with self._lock:
            for entry in list(self._engines.values()):
                entry.impl = None
            self._engines.clear()
            self._kind = None

    @property
    def avg_ms(self) -> float:
        impl = self.impl
        return getattr(impl, "avg_ms", 0.0) if impl is not None else 0.0

    @property
    def engine(self) -> str:
        return self._kind or "(未加载)"
