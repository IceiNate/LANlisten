# Streaming real-audio benchmark evidence

These are reproducible, fixed-fixture measurements of
`WhisperLocalAgreement` through `scripts/bench_streaming.py`. They are not
synthetic timing estimates and they do not replace an end-to-end GUI capture +
VAD + translation test.

## Reference host

- Windows 11 10.0.22631, Python 3.12.13
- NVIDIA RTX 4090 Laptop GPU, 16 GB
- Intel Core i9-13900HK, 14 physical / 20 logical cores
- faster-whisper small, SysTran snapshot
  `536b0662742c02347bc0e980a01041f333bce120`
- faster-whisper large-v3, SysTran snapshot
  `edaa852ec7e145841d8ffdb056a99866b5f0a478` (the GPU-high default)
- model files verified against the pinned SHA256 table before measurement
- audio fed in synthetic 300 ms chunks, no real-time sleeping (`realtime=false`)

The first-text audio column is the earliest display boundary permitted by the
feed (0.6 s for English, 1.2 s for Chinese); its wall column includes the actual
decode. `RTF` is stream decode wall / audio duration. Values below 1.0 can keep
up with speech; values above 1.0 cannot.

## Results

| device/compute | fixture | stream wall | decode RTF | first text (audio/wall) | final (audio/wall) | stream CER/WER | peak working/private |
|---|---|---:|---:|---:|---:|---:|---:|
| CUDA int8_float16 | en.wav, 7.152 s | 2.214 s | 0.309 | 0.60 s / 0.052 s | 7.15 s / 2.214 s | 0.000 | 709.0 / 2300.6 MiB |
| CUDA int8_float16 | zh.wav, 5.592 s | 1.440 s | 0.257 | 0.60 s / 0.096 s | 5.59 s / 1.440 s | 0.000 | 708.5 / 2105.3 MiB |
| CPU int8, 6 threads | en.wav, 7.152 s | 30.893 s | 4.319 | 0.60 s / 1.193 s | 7.15 s / 30.893 s | 0.000 | 621.8 / 3147.6 MiB |
| CPU int8, 6 threads | zh.wav, 5.592 s | 22.840 s | 4.084 | 1.20 s / 3.651 s | 5.59 s / 22.840 s | 0.000 | 525.2 / 3146.7 MiB |
| CUDA float16, 750 ms step | large-v3 en.wav, 7.152 s | 2.862鈥?.540 s | 0.400鈥?.495 | 1.80 s / 0.38鈥?.46 s | 7.15 s / 2.86鈥?.54 s | 0.067* | 738.6 / 5980.1 MiB |

The fixed published transcripts are:

- English: `The tribal chieftain called for the boy and presented him with 50 pieces of gold.`
- Chinese: `寮€鏀炬椂闂存棭涓?鐐硅嚦涓嬪崍5鐐广€俙

Streaming reproduced both exactly (CER/WER 0). The separate whole-slice
beam-2 decode returned `chief then` / Chinese numerals (`涔濈偣`, `浜旂偣`), so its
comparison error is 0.125 / 0.154; that is an alternate wording, not the
reference used to score the streaming result.

\* large-v3 streamed `fifty pieces` while the fixed reference writes the numeral
`50`; semantically identical, but the strict token metric counts one substitution
(WER 0.067). Its authoritative whole-slice beam decode reproduced `50` exactly.

### large-v3 default cadence

The GPU-high default is large-v3. At the small model's 250 ms decode cadence,
the same 7.152 s English fixture took **9.47鈥?0.28 s** (RTF **1.32鈥?.44**) on
three fresh runs: growing-buffer decode falls behind speech. Raising
`streaming_step_ms` to 750 gives **2.86鈥?.54 s** (RTF **0.40鈥?.50**) and still
shows the first draft at 1.8 s audio. One second gives RTF 0.37鈥?.41 but delays
the first draft to 2.4 s. The runtime therefore selects 250 ms for small,
500 ms for medium/turbo, and 750 ms for large-v3 automatically; explicit
`streaming_step_ms` overrides it. This is decode cadence, not VAD latency: the
authoritative beam-2 whole-slice result remains the sentence final.

### Why CPU profiles do not attach live drafts

The CPU measurements above are from 6 CTranslate2 threads; the CPU route used
8 before this measurement. An isolated comparison on the same host measured
**RTF 5.016 (English) and 4.747 (Chinese) at 8 threads**, worse than 6 because
8 spills onto E-cores. The profile cap was changed to 6 accordingly.

Even at 6 threads, CPU streaming is 4-5x slower than real time. Every 300 ms
it would re-decode an ever-growing utterance, so the draft falls behind and the
authoritative final is delayed by far more than one whole-slice decode. The app
therefore keeps the existing low-latency sentence path when Whisper reports
`device="cpu"`; CUDA keeps true incremental drafts. This was verified by
`tests/test_upgrade_integration.py::test_live_stream_refuses_cpu_whisper_and_keeps_sentence_path`.

### Eight-loop CUDA soak

Eight repeats of the 7.152 s English fixture, same loaded model:

- all 8 finals were exactly the reference sentence; final updates 1 per loop
- per-loop decode RTF 0.301-0.373
- per-loop working set 743.08-743.55 MB, process peak 712.1 MiB working /
  2202.1 MiB private as reported by the generated Markdown
- no growth in repeated-run working set beyond the CUDA allocator's steady
  state (~0.47 MB across 8 runs)

The JSON reports per-process GPU memory as `null`: this Windows WDDM driver
returns `[N/A]` for `nvidia-smi --query-compute-apps=used_gpu_memory`, so no
per-process VRAM figure was fabricated.

### 100-loop large-v3 CUDA soak

One process, one loaded large-v3, 100 sequential repeats of the same 7.152 s
English fixture at the automatic 750 ms step (2026-12-16):

- **318.0 s total**; per-loop wall 2.735鈥?.916 s, average 3.180 s
- per-loop decode RTF 0.382鈥?.687, average 0.444 (one host-contention outlier;
  steady-state loops were ~0.42鈥?.52)
- **100/100 finals contained the exact reference sentence**, with exactly one
  final update per loop; stream text used `fifty` vs offline `50`, the same
  WER 0.067 documented above
- working set 709.55鈥?12.09 MiB; first-to-last growth **2.54 MB**, i.e. steady
  after warm-up. Process peak working set was 3073.4 MiB and peak private
  6022.6 MiB, both including model load; per-process GPU memory remains `null`
  for this WDDM driver

Raw outputs: [`soak-large-v3-100.json`](soak-large-v3-100.json) and
[`soak-large-v3-100.md`](soak-large-v3-100.md). The run used
`--loops 100 --min-step-ms 750`; it is a streaming-engine soak, not a 100-loop
GUI/capture soak.

## Reproduce

From the repository root with the project venv:

```powershell
$p = "models\models--Systran--faster-whisper-small\snapshots\536b0662742c02347bc0e980a01041f333bce120"
$a = "models-asr\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17\test_wavs\en.wav"
python scripts\bench_streaming.py --model-dir $p --whisper-name small `
  --audio $a --language en --device cuda --compute-type int8_float16 `
  --json docs\benchmarks\result.json --markdown docs\benchmarks\result.md
```

Use `--device cpu --compute-type int8 --cpu-threads 6` for the CPU route,
`--language zh` with `zh.wav` for Chinese, and `--loops 8` for the soak.
For the GPU-high default, pass the large-v3 snapshot with `--whisper-name
large-v3 --compute-type float16 --min-step-ms 750`; `--loops 100` reproduces
the 5.3-minute memory soak above.
Raw JSON/Markdown produced on 2026-12-16 sit beside this file.
