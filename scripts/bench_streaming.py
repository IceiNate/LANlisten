"""Reproducible real-audio benchmark for LANlisten's Whisper streaming draft.

This is an acceptance/benchmark script, not part of the application runtime.
It feeds a fixed 16 kHz mono WAV through the exact WhisperLocalAgreement
decoder used by the app, compares its released text with the authoritative
beam-search decode, reports fixed-reference CER/WER, and records wall time,
throughput, process memory and (when available) per-process GPU memory.

No audio is captured and no network request is made.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import asr  # noqa: E402
from stream_asr import WhisperLocalAgreement  # noqa: E402


# Published test-set transcripts for the fixed upstream SenseVoice wavs.
# https://k2-fsa.github.io/sherpa/onnx/sense-voice/python-api.html
KNOWN_REFERENCES = {
    "en.wav": "The tribal chieftain called for the boy and presented him with 50 pieces of gold.",
    "zh.wav": "开放时间早上9点至下午5点。",
}

SR = 16000


def read_wav(path: Path, target_sr: int = SR) -> np.ndarray:
    """Read mono PCM16 and return float32 in [-1, 1] at ``target_sr``."""
    with wave.open(str(path), "rb") as f:
        channels = f.getnchannels()
        sample_rate = f.getframerate()
        width = f.getsampwidth()
        frames = f.getnframes()
        if width != 2:
            raise ValueError(f"{path}: expected 16-bit PCM, got {width * 8}-bit")
        pcm = np.frombuffer(f.readframes(frames), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if sample_rate != target_sr:
        # Deterministic linear resample; benchmark fixtures are already 16 kHz.
        n = round(len(pcm) * target_sr / sample_rate)
        pcm = np.interp(
            np.linspace(0, len(pcm) - 1, n, dtype=np.float64),
            np.arange(len(pcm), dtype=np.float64),
            pcm,
        ).astype(np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32)


def normalize_for_metric(text: str, language: str = "") -> str:
    text = (text or "").strip().lower()
    if language.lower().startswith("zh"):
        return re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)
    return " ".join(re.sub(r"[\W_]+", " ", text, flags=re.UNICODE).split())


def _tokens(text: str, language: str) -> list[str]:
    if language.lower().startswith("zh"):
        return list(normalize_for_metric(text, language))
    return normalize_for_metric(text, language).split()


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    """Leaky-bucket Levenshtein distance (O(min(n,m)) memory)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def error_rate(reference: str, hypothesis: str, language: str) -> float | None:
    ref = _tokens(reference, language)
    hyp = _tokens(hypothesis, language)
    if not ref:
        return None
    return edit_distance(ref, hyp) / len(ref)


def similarity(reference: str, hypothesis: str, language: str) -> float | None:
    e = error_rate(reference, hypothesis, language)
    return None if e is None else max(0.0, 1.0 - e)


if os.name == "nt":
    class _ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    _PSAPI = ctypes.WinDLL("psapi", use_last_error=True)
    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _PSAPI.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCountersEx),
        wintypes.DWORD,
    ]
    _PSAPI.GetProcessMemoryInfo.restype = wintypes.BOOL
    _KERNEL32.GetCurrentProcess.restype = wintypes.HANDLE


def process_memory() -> dict[str, int]:
    """Current and peak process memory, no optional third-party module."""
    if os.name != "nt":
        return {}
    counters = _ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    ok = _PSAPI.GetProcessMemoryInfo(
        _KERNEL32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not ok:
        return {}
    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
        "private_bytes": int(counters.PrivateUsage),
        "peak_private_bytes": int(counters.PeakPagefileUsage),
    }


def _nvidia(*query: str) -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-{query[0]}={query[1]}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
            check=False,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_memory_own_process() -> int | None:
    """Per-process used MiB when the driver exposes it; None means unavailable."""
    text = _nvidia("compute-apps", "pid,used_gpu_memory")
    for line in text.splitlines():
        fields = [x.strip() for x in line.split(",")]
        if len(fields) >= 2 and fields[0] == str(os.getpid()):
            try:
                return int(fields[1])
            except ValueError:
                return None
    return None


def gpu_memory_total() -> dict[str, int] | None:
    text = _nvidia("gpu", "memory.used,memory.total")
    first = text.splitlines()[0] if text else ""
    fields = [x.strip() for x in first.split(",")]
    if len(fields) < 2:
        return None
    try:
        return {"used_mib": int(fields[0]), "total_mib": int(fields[1])}
    except ValueError:
        return None


class ResourceSampler:
    """Cheap process-memory sampling plus low-frequency GPU queries."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_working_set_bytes = 0
        self.peak_private_bytes = 0
        self.gpu_own_mib: int | None = None

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, name="bench-memory", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        next_gpu = 0.0
        while not self._stop.wait(self.interval_s):
            mem = process_memory()
            self.peak_working_set_bytes = max(
                self.peak_working_set_bytes, mem.get("working_set_bytes", 0)
            )
            self.peak_private_bytes = max(
                self.peak_private_bytes, mem.get("private_bytes", 0)
            )
            now = time.monotonic()
            if now >= next_gpu:
                own = gpu_memory_own_process()
                if own is not None:
                    self.gpu_own_mib = max(self.gpu_own_mib or 0, own)
                next_gpu = now + 1.0


def transcribe_offline(model, audio: np.ndarray, language: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    segments, _info = model.transcribe(
        audio,
        language=language or None,
        beam_size=2,
        best_of=2,
        temperature=0.0,
        condition_on_previous_text=False,
        without_timestamps=True,
        vad_filter=False,
        initial_prompt=asr.PUNCT_PROMPT.get(asr._lang_key(language)),
    )
    text = "".join(seg.text for seg in segments).strip()
    return text, time.perf_counter() - t0


def run_stream(
    model,
    audio: np.ndarray,
    language: str,
    *,
    chunk_samples: int,
    realtime: bool,
    loops: int,
    warmup_s: float = 0.0,
    min_decode_s: float = 0.5,
    min_step_s: float = 0.25,
    holdback_tokens: int = 2,
) -> dict:
    """Feed contiguous audio, collecting first-text/final latency and wall time."""
    runs = []
    for loop in range(loops):
        decoder = WhisperLocalAgreement(
            model, lang=language or None,
            min_decode_s=min_decode_s, min_step_s=min_step_s,
            holdback_tokens=holdback_tokens,
        )
        t0 = time.perf_counter()
        feed_wall = 0.0
        calls = 0
        updates = 0
        first_text_wall = None
        first_text_audio = None
        finals = []
        final_wall = None
        final_audio = None
        peak_rss = process_memory().get("working_set_bytes", 0)
        for pos in range(0, len(audio), chunk_samples):
            chunk = audio[pos:pos + chunk_samples]
            if realtime:
                target = t0 + (pos + len(chunk)) / SR
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            tc = time.perf_counter()
            batch = decoder.feed(chunk)
            dt = time.perf_counter() - tc
            feed_wall += dt
            calls += 1
            text = "".join(u.text for u in batch if u.text)
            if text and first_text_wall is None:
                # Output becomes displayable only after feed() returns.
                first_text_wall = time.perf_counter() - t0
                first_text_audio = (pos + len(chunk)) / SR
            for u in batch:
                updates += 1
                if u.is_final:
                    finals.append(u)
                    if final_wall is None:
                        final_wall = time.perf_counter() - t0
                        final_audio = (pos + len(chunk)) / SR
            peak_rss = max(peak_rss, process_memory().get("working_set_bytes", 0))
        # Even when audio ended exactly at a chunk boundary, force release/trim.
        tc = time.perf_counter()
        tail = decoder.feed(None, final=True)
        feed_wall += time.perf_counter() - tc
        calls += 1
        for u in tail:
            updates += 1
            if u.is_final:
                if final_wall is None:
                    final_wall = time.perf_counter() - t0
                finals.append(u)
                final_audio = len(audio) / SR
        peak_rss = max(peak_rss, process_memory().get("working_set_bytes", 0))
        wall = time.perf_counter() - t0
        text = "".join(u.stable_text for u in finals[-1:]).strip()
        runs.append({
            "loop": loop + 1,
            "audio_s": len(audio) / SR,
            "wall_s": wall,
            "feed_wall_s": feed_wall,
            "decode_rtf": feed_wall / (len(audio) / SR),
            "chunk_ms": round(chunk_samples * 1000 / SR),
            "feed_calls": calls,
            "updates": updates,
            "final_updates": len(finals),
            "first_text_wall_s": first_text_wall,
            "first_text_audio_s": first_text_audio,
            "final_wall_s": final_wall,
            "final_audio_s": final_audio,
            "text": text,
            "peak_working_set_bytes": peak_rss,
        })
        # Each run deliberately starts a fresh utterance, matching a new VAD segment.
    return {"loops": loops, "chunk_ms": round(chunk_samples * 1000 / SR),
            "realtime": realtime, "runs": runs}


def make_report(data: dict) -> str:
    lines = [
        "# Whisper streaming real-audio benchmark",
        "",
        f"- generated: {data['generated_at']}",
        f"- host: {data['environment'].get('platform', '')}",
        f"- model: `{data['model']['dir']}` ({data['model']['whisper_name']})",
        f"- device / compute: `{data['model']['device']}` / `{data['model']['compute_type']}`",
        f"- fixture: `{data['audio']['path']}` ({data['audio']['duration_s']:.3f}s, {data['audio']['language']})",
        f"- chunk / realtime: {data['stream']['chunk_ms']}ms / {data['stream']['realtime']}",
        "",
        "| path | wall s | decode RTF | first text (audio/wall) | final (audio/wall) | CER/WER | text |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    ref = data["audio"].get("reference", "")
    lang = data["audio"]["language"]
    for item in data["results"]:
        stream = item["stream"]["runs"][0]
        err = error_rate(ref, stream["text"], lang)
        lines.append(
            f"| {item['label']} | {stream['wall_s']:.3f} | {stream['decode_rtf']:.3f} "
            f"| {stream['first_text_audio_s'] or 0:.2f}s / {stream['first_text_wall_s'] or 0:.3f}s "
            f"| {stream['final_audio_s'] or 0:.2f}s / {stream['final_wall_s'] or 0:.3f}s "
            f"| {'n/a' if err is None else f'{err:.3f}'} | `{stream['text']}` |"
        )
    lines += [
        "",
        "## Authoritative offline decode",
        "",
    ]
    for item in data["results"]:
        off = item["offline"]
        err = error_rate(ref, off["text"], lang)
        lines.append(
            f"- {item['label']}: {off['wall_s']:.3f}s, "
            f"{'n/a' if err is None else f'{err:.3f}'} CER/WER, `{off['text']}`"
        )
    lines += [
        "",
        "## Text agreement with the authoritative decode",
        "",
    ]
    for item in data["results"]:
        stream = item["stream"]["runs"][0]
        err = error_rate(item["offline"]["text"], stream["text"], lang)
        lines.append(
            f"- {item['label']}: stream-vs-offline error "
            f"{'n/a' if err is None else f'{err:.3f}'}; "
            f"final updates={stream['final_updates']}"
        )
    lines += [
        "",
        "## Resources",
        "",
    ]
    for item in data["results"]:
        mem = item["memory"]
        lines.append(
            f"- {item['label']}: peak working set {mem['peak_working_set_bytes'] / (1024**2):.1f} MiB, "
            f"peak private {mem['peak_private_bytes'] / (1024**2):.1f} MiB, "
            f"own-process GPU {('n/a' if mem.get('gpu_own_mib') is None else str(mem['gpu_own_mib']) + ' MiB')}"
        )
    lines += [
        "",
        "RTF below 1.0 means stream decode work ran faster than audio time; it does not",
        "include a camera/model pre-roll. The first-text audio column is the earliest",
        "possible display boundary on the synthetic 300 ms feed, while wall time includes",
        "the actual decode call. The fixed transcript is published by sherpa-onnx for",
        "`en.wav` and `zh.wav`; no human re-labeling was performed here.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--whisper-name", default="small", choices=["small", "medium", "turbo", "large-v3"])
    ap.add_argument("--audio", required=True)
    ap.add_argument("--reference", default="",
        help="Fixed transcript; defaults to the published harness mapping for en.wav/zh.wav.")
    ap.add_argument("--language", default="en")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="int8_float16")
    ap.add_argument("--cpu-threads", type=int, default=6)
    ap.add_argument("--chunk-ms", type=int, default=300)
    ap.add_argument("--min-decode-ms", type=int, default=500)
    ap.add_argument("--min-step-ms", type=int, default=250,
        help="Minimum new audio before another growing-buffer decode; raise it for large models.")
    ap.add_argument("--holdback", type=int, default=2)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--json", dest="json_path", default="")
    ap.add_argument("--markdown", dest="markdown_path", default="")
    args = ap.parse_args(argv)

    if args.chunk_ms < 50:
        ap.error("--chunk-ms must be >= 50")
    if args.loops < 1:
        ap.error("--loops must be >= 1")
    if args.min_decode_ms < 1 or args.min_step_ms < 1:
        ap.error("--min-decode-ms and --min-step-ms must be >= 1")
    if args.holdback < 0:
        ap.error("--holdback must be >= 0")
    audio_path = Path(args.audio)
    audio = read_wav(audio_path)
    reference = args.reference or KNOWN_REFERENCES.get(audio_path.name, "")
    chunk_samples = round(args.chunk_ms * SR / 1000)

    mem_before = process_memory()
    gpu_before = gpu_memory_total()
    t_load = time.perf_counter()
    with ResourceSampler() as sampler:
        model = asr.load_whisper(
            args.model_dir,
            device=args.device,
            compute_type=args.compute_type,
            cpu_threads=args.cpu_threads,
        )
        load_s = time.perf_counter() - t_load
        mem_loaded = process_memory()
        offline_text, offline_s = transcribe_offline(model, audio, args.language)
        stream = run_stream(
            model, audio, args.language,
            chunk_samples=chunk_samples, realtime=args.realtime, loops=args.loops,
            min_decode_s=args.min_decode_ms / 1000,
            min_step_s=args.min_step_ms / 1000,
            holdback_tokens=args.holdback,
        )
        mem_after = process_memory()
        sampler_mem = {
            "peak_working_set_bytes": sampler.peak_working_set_bytes,
            "peak_private_bytes": sampler.peak_private_bytes,
            "gpu_own_mib": sampler.gpu_own_mib,
        }

    data = {
        "schema": "lanlisten-stream-bench-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "hostname_redacted": True,
            "gpu_total_before": gpu_before,
        },
        "model": {
            "whisper_name": args.whisper_name,
            "dir": str(Path(args.model_dir).resolve()),
            "device": args.device,
            "compute_type": args.compute_type,
            "load_s": load_s,
            "min_decode_ms": args.min_decode_ms,
            "min_step_ms": args.min_step_ms,
            "holdback_tokens": args.holdback,
        },
        "audio": {
            "path": str(audio_path.resolve()),
            "duration_s": round(len(audio) / SR, 3),
            "language": args.language,
            "reference": reference,
            "reference_source": "fixed published transcript" if reference else "none",
        },
        "memory": {
            "before": mem_before,
            "loaded": mem_loaded,
            "after": mem_after,
            **sampler_mem,
        },
        "results": [{
            "label": f"{args.device}/{args.compute_type}",
            "offline": {"text": offline_text, "wall_s": offline_s},
            "stream": stream,
            "memory": sampler_mem,
        }],
        "stream": stream,
    }
    report = make_report(data)
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if args.json_path:
        Path(args.json_path).write_text(text + "\n", encoding="utf-8")
    if args.markdown_path:
        Path(args.markdown_path).write_text(report, encoding="utf-8")
    if not args.json_path and not args.markdown_path:
        print(report)
        print(text)
    else:
        first = stream["runs"][0]
        print(
            f"[bench] {args.device}/{args.compute_type} {audio_path.name}: "
            f"stream {first['wall_s']:.2f}s RTF={first['decode_rtf']:.3f} "
            f"first={first['first_text_audio_s']}s final={first['final_audio_s']}s "
            f"text={first['text']!r}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
