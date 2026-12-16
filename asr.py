"""Real-time transcription with faster-whisper.

Key points:
- Partial results must be fast: beam_size=1, no timestamps
- Final results must be accurate: beam_size=2
- condition_on_previous_text is off, to avoid repetition loops
- A per-language initial_prompt nudges the model into emitting punctuation
"""
from __future__ import annotations

import difflib
import re
import time

import numpy as np

import cuda_dlls  # noqa: F401  must be imported before faster_whisper to register the CUDA DLL dir

SR = 16000

PUNCT_PROMPT = {
    "ja": "これは日本語の字幕です。句読点をつけてください。",
    "zh": "这是中文字幕，请加标点。",
    "ko": "한국어 자막입니다. 문장 부호를 넣어 주세요.",
    "en": "This is an English subtitle. Use proper punctuation.",
}

# Common whisper hallucinations on silence/music
HALLUC = [
    "ご視聴ありがとうございました",
    "ご視聴ありがとう",
    "チャンネル登録",
    "字幕は自動",
    "ご視聴いただき",
    "Thanks for watching",
    "Thank you for watching",
    "Please subscribe",
    "시청해주셔서 감사",
    "구독과 좋아요",
    # Punctuation-prompt echoes: large-v3 feeds initial_prompt back on music/silence
    "字幕由",
    "字幕提供",
    "这是中文字幕",
    "這是中文字幕",
    "请加标点",
    "請加標點",
    "請不吝點贊",
    "明镜与点点",
]


def load_whisper(path: str, device: str = "cuda", compute_type: str = "float16", cpu_threads: int = 6):
    from faster_whisper import WhisperModel

    t0 = time.monotonic()
    try:
        m = WhisperModel(path, device=device, compute_type=compute_type, cpu_threads=cpu_threads, num_workers=1)
        print(f"[asr] {device}/{compute_type} 载入完成 {time.monotonic()-t0:.1f}s", flush=True)
        return m
    except Exception as e:  # noqa: BLE001
        print(f"[asr] {device}/{compute_type} 失败: {e} → 退回 CPU int8", flush=True)
        m = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=cpu_threads, num_workers=1)
        print(f"[asr] cpu/int8 载入完成 {time.monotonic()-t0:.1f}s", flush=True)
        return m


def _norm(s: str) -> str:
    s = (s or "").replace("\u200b", "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _core(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", s or "", flags=re.UNICODE)


def _lang_key(lang: str) -> str:
    return (lang or "").replace("_", "-").split("-")[0].strip().lower()


def is_prompt_echo(text: str, lang: str) -> bool:
    """Detect whisper echoing its own initial_prompt.

    On music/silence large-v3 tends to emit the prompt itself ("这是中文字幕，请加标点。")
    or a variant ("中文字幕由…提供"), which downstream translation turns into a
    plausible-looking credit line. Anything close to the prompt is not speech.
    """
    prompt = PUNCT_PROMPT.get(_lang_key(lang))
    if not prompt:
        return False
    core = _core(text)
    want = _core(prompt)
    if len(core) < 4:
        return False
    if core in want or want in core:
        return True
    return difflib.SequenceMatcher(None, core, want).ratio() >= 0.55


def is_halluc(text: str, lang: str) -> bool:
    t = _norm(text)
    if not t:
        return True
    if is_prompt_echo(t, lang):
        return True
    for h in HALLUC:
        if h in t:
            return True
    core = _core(t)
    if len(core) <= 1:
        return True
    # Pathological repetition of a single character/word
    if len(t) >= 12:
        for unit in (1, 2, 3):
            if len(set(t[i:i + unit] for i in range(0, len(t) - unit + 1, unit))) == 1:
                return True
    return False


class Asr:
    def __init__(self, model_path: str, lang: str | None = None, device: str = "cuda",
                 compute_type: str = "float16", cpu_threads: int = 6):
        self.model = load_whisper(model_path, device, compute_type, cpu_threads)
        self.lang = lang
        self.lang_locked = bool(lang)
        self.ms = 0.0
        self.n = 0
        self._warmed = False
        self._votes: dict[str, int] = {}

    def warmup(self):
        if self._warmed:
            return
        t0 = time.monotonic()
        try:
            segments, _info = self.model.transcribe(
                (np.random.default_rng(1).standard_normal(SR).astype(np.float32) * 0.003),
                language=self.lang, beam_size=1, temperature=0.0,
                without_timestamps=True, condition_on_previous_text=False, vad_filter=False,
            )
            # faster-whisper's transcribe is a generator: merely calling it does
            # not touch CTranslate2/CUDA.  Consume one real decode so a missing
            # cuBLAS/cuDNN DLL cannot be reported as a successful warm-up.
            segments = iter(segments)
            next(segments, None)
            self._warmed = True
            print(f"[asr] 预热完成 {time.monotonic()-t0:.2f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[asr] 预热失败（忽略）: {e}", flush=True)

    def set_lang(self, lang: str | None):
        """Switch the recognition language at runtime; lang=None means auto-detect."""
        self.lang = lang
        self.lang_locked = bool(lang)
        self._votes.clear()

    def transcribe(self, audio: np.ndarray, partial: bool = False) -> dict | None:
        if audio is None or len(audio) < SR * 0.3:
            return None
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        # Normalize the volume; whisper is sensitive to loudness
        peak = float(np.max(np.abs(audio)) + 1e-9)
        if peak > 0.98:
            audio = audio * (0.98 / peak)

        t0 = time.monotonic()
        segments, info = self.model.transcribe(
            audio,
            language=self.lang,
            beam_size=1 if partial else 2,
            best_of=1 if partial else 2,
            temperature=0.0,
            without_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            vad_filter=False,
            initial_prompt=PUNCT_PROMPT.get(self.lang or "", None),
        )
        parts = []
        for s in segments:
            parts.append(s.text)
        text = _norm("".join(parts))
        dt = (time.monotonic() - t0) * 1000
        self.ms += dt
        self.n += 1

        lang = getattr(info, "language", self.lang)
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)

        if is_halluc(text, lang or ""):
            text = ""

        # Language lock: leading noise/music segments are often misjudged (Chinese
        # content detected as en), so require real text + a long enough segment + enough
        # confidence, confirmed twice in a row; a wrong lock would garble everything after.
        if (
            not self.lang_locked
            and not partial
            and lang
            and len(text) >= 6
            and len(audio) >= SR * 1.5
            and prob >= 0.70
        ):
            self._votes[lang] = self._votes.get(lang, 0) + 1
            if self._votes[lang] >= 2:
                self.lang = lang
                self.lang_locked = True
                print(f"[asr] 锁定语言 {lang} (p={prob:.2f})", flush=True)

        return {
            "text": text,
            "lang": lang,
            "prob": prob,
            "dur": len(audio) / SR,
            "ms": dt,
            "partial": partial,
        }

    @property
    def avg_ms(self) -> float:
        return self.ms / max(1, self.n)


def selftest(path: str, model_path: str, lang: str | None = None):
    import sys
    import wave

    with wave.open(path, "rb") as w:
        n_ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise SystemExit("只支持 16bit wav")
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        a = a.reshape(-1, n_ch).mean(axis=1)
    if sr != SR:
        import capture as cap
        a = cap._decimate(a, sr, SR)
    print(f"音频 {len(a)/SR:.2f}s @ {SR}Hz", flush=True)

    asr = Asr(model_path, lang=lang)
    asr.warmup()
    for chunk in (3, 6, 10):
        seg = a[: SR * chunk]
        r = asr.transcribe(seg, partial=True)
        print(f"  {chunk:2d}s -> {r['ms']:6.0f}ms  x{chunk/(r['ms']/1000+1e-9):5.1f} 实速 | {r['text']}", flush=True)
    r = asr.transcribe(a, partial=False)
    print(f"\n最终: {r['text']}\nlang={r['lang']} p={r['prob']:.2f} {r['ms']:.0f}ms", flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3:
        selftest(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        print("用法: python asr.py <wav> <model_path> [lang]")
