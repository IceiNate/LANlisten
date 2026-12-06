"""sherpa-onnx offline recognition engine (CPU, INT8).

Supports two models:
  - zipformer-ja: ReazonSpeech, Japanese-specific (also handles English), ~70MB
  - sensevoice: single model for Chinese/English/Japanese/Korean/Cantonese, ~228MB

Public interface matches asr.Asr:
  warmup() / transcribe(audio, partial=False) -> dict|None / avg_ms / set_lang()
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import config as C

SR = 16000


def _find_dir(name: str) -> Path | None:
    """Find a model directory within the model search paths."""
    for base in C.model_search_dirs():
        p = base / name
        if p.is_dir():
            return p
        # models-asr subdirectory
        p2 = base / "models-asr" / name
        if p2.is_dir():
            return p2
    return None


class SherpaAsr:
    def __init__(self, kind: str, lang: str | None = None, num_threads: int = 4,
                 use_itn: bool = True, verbose: bool = True):
        import sherpa_onnx

        self.kind = kind            # "ja" | "sensevoice"
        self.lang = lang
        self.verbose = verbose
        self.ms: list[float] = []
        self._rec = None
        self._num_threads = num_threads
        self._use_itn = use_itn
        self.dir = None

        if kind == "ja":
            self.dir = _find_dir("sherpa-onnx-zipformer-ja-en-reazonspeech-2025-01-17")
        elif kind == "sensevoice":
            self.dir = _find_dir("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17")
        if self.dir is None:
            searched = "; ".join(str(d) for d in C.model_search_dirs())
            raise FileNotFoundError(
                f"找不到 sherpa 模型目录: {kind}（已搜索: {searched}）"
            )

    # ---------------- Loading ----------------
    def _build(self):
        import sherpa_onnx

        d = self.dir
        if self.kind == "ja":
            enc = d / "encoder-epoch-35-avg-1.int8.onnx"
            dec = d / "decoder-epoch-35-avg-1.int8.onnx"
            joi = d / "joiner-epoch-35-avg-1.int8.onnx"
            # Fall back to fp32 when int8 isn't available
            if not enc.exists():
                enc = d / "encoder-epoch-35-avg-1.onnx"
                dec = d / "decoder-epoch-35-avg-1.onnx"
                joi = d / "joiner-epoch-35-avg-1.onnx"
            self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(enc),
                decoder=str(dec),
                joiner=str(joi),
                tokens=str(d / "tokens.txt"),
                num_threads=self._num_threads,
                sample_rate=SR,
                feature_dim=80,
                decoding_method="greedy_search",
            )
        else:
            m = d / "model.int8.onnx"
            if not m.exists():
                m = d / "model.onnx"
            self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(m),
                tokens=str(d / "tokens.txt"),
                num_threads=self._num_threads,
                use_itn=self._use_itn,
                language=self.lang or "auto",
            )

    def warmup(self):
        t0 = time.perf_counter()
        self._build()
        # Run one second of silence to warm up the onnx runtime
        dummy = np.zeros(SR, dtype=np.float32)
        try:
            self._decode(dummy)
        except Exception:  # noqa: BLE001
            pass
        if self.verbose:
            print(f"[asr-sherpa] {self.kind} 就绪 {time.perf_counter()-t0:.2f}s", flush=True)

    # ---------------- Recognition ----------------
    def _decode(self, audio: np.ndarray):
        stream = self._rec.create_stream()
        stream.accept_waveform(SR, audio.astype(np.float32))
        self._rec.decode_stream(stream)
        return stream.result

    def transcribe(self, audio: np.ndarray, partial: bool = False) -> dict | None:
        if self._rec is None:
            self._build()
        if audio is None or len(audio) < int(SR * 0.3):
            return None
        t0 = time.perf_counter()
        try:
            r = self._decode(audio)
        except Exception as e:  # noqa: BLE001
            if self.verbose:
                print(f"[asr-sherpa] 识别失败: {type(e).__name__}: {e}", flush=True)
            return None
        dt = (time.perf_counter() - t0) * 1000
        self.ms.append(dt)
        text = (getattr(r, "text", "") or "").strip()
        lang = getattr(r, "lang", "") or (self.lang or "")
        # sensevoice reports lang as "<|ko|>", strip the markers
        lang = lang.strip("<|> ").strip("<|>")
        if lang in ("unk", "auto", ""):
            lang = self.lang or ""
        return {
            "text": text,
            "lang": lang,
            "prob": 1.0,
            "dur": len(audio) / SR,
            "ms": dt,
            "partial": partial,
        }

    def set_lang(self, lang: str | None):
        if self.kind == "sensevoice" and lang != self.lang:
            self.lang = lang
            try:
                self._build()
            except Exception:  # noqa: BLE001
                pass

    @property
    def avg_ms(self) -> float:
        return sum(self.ms) / max(1, len(self.ms))
