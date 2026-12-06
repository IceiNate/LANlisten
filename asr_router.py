"""ASR engine routing: pick whisper or sherpa-onnx per language, loading only the one needed.

Priority (config: asr_engine)
  auto    ja→sherpa-ja   zh/yue→sensevoice   others (incl. ko, auto-detect)→whisper
  whisper all use whisper large-v3
  sherpa  ja→sherpa-ja   others→sensevoice

Note: Korean does not use SenseVoice — on short VAD-trimmed segments it inserts
spaces between syllables ("조 금만 생각 을" instead of "조금만 생각을"); whisper has no such issue.
"""
from __future__ import annotations

import time

import numpy as np

import config as C

SR = 16000


class AsrRouter:
    def __init__(self, cfg: dict, lang: str | None = None, device: str | None = None,
                 verbose: bool = True):
        self.cfg = cfg or {}
        self.lang = lang
        self.device = device or "cuda"
        self.verbose = verbose
        self._impl = None
        self._kind: str | None = None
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

    # ---------------- Construction ----------------
    def _build(self, kind: str):
        t0 = time.perf_counter()
        if kind == "whisper":
            from asr import Asr

            model_dir = C.find_model_dir(self.cfg)
            if not model_dir:
                raise RuntimeError(
                    "找不到 whisper large-v3 模型目录。\n"
                    "请把 models 文件夹放到 exe 同级，或用 config 里的 model_dir 指定。"
                )
            if self.verbose:
                print(f"[asr] whisper 模型 {model_dir}", flush=True)
            impl = Asr(model_dir, lang=self.lang, device=self.device)
        else:
            from asr_sherpa import SherpaAsr

            impl = SherpaAsr(kind, lang=self.lang, verbose=self.verbose)
        impl.warmup()
        self.load_ms = (time.perf_counter() - t0) * 1000
        if self.verbose:
            print(f"[asr] 引擎 {kind} 就绪 {self.load_ms/1000:.1f}s", flush=True)
        return impl

    def _ensure(self):
        kind = self.pick()
        if kind == self._kind and self._impl is not None:
            return
        # Release the old engine (whisper holds VRAM)
        self._impl = None
        self._kind = kind
        try:
            self._impl = self._build(kind)
        except Exception as e:  # noqa: BLE001
            self.failed[kind] = f"{type(e).__name__}: {e}"
            if self.verbose:
                print(f"[asr] 引擎 {kind} 失败: {self.failed[kind]}", flush=True)
            if kind != "whisper":
                # Fall back to whisper
                print("[asr] 退回 whisper", flush=True)
                self._kind = "whisper"
                self._impl = self._build("whisper")
            else:
                raise

    # ---------------- Public interface ----------------
    def warmup(self):
        self._ensure()

    def transcribe(self, audio: np.ndarray, partial: bool = False) -> dict | None:
        if self._impl is None:
            self._ensure()
        return self._impl.transcribe(audio, partial=partial)

    def set_lang(self, lang: str | None):
        if lang == self.lang:
            return
        self.lang = lang
        if self.pick() != self._kind:
            if self.verbose:
                print(f"[asr] 切换引擎 → {self.pick()}", flush=True)
            self._kind = None
            self._ensure()
        else:
            impl = self._impl
            if impl is not None and hasattr(impl, "set_lang"):
                impl.set_lang(lang)

    @property
    def avg_ms(self) -> float:
        return getattr(self._impl, "avg_ms", 0.0) if self._impl is not None else 0.0

    @property
    def engine(self) -> str:
        return self._kind or "(未加载)"
