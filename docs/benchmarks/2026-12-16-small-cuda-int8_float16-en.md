# Whisper streaming real-audio benchmark

- generated: 2026-12-16T14:09:33.642843+00:00
- host: Windows-11-10.0.22631-SP0
- model: `models\models--Systran--faster-whisper-small\snapshots\536b0662742c02347bc0e980a01041f333bce120` (small)
- device / compute: `cuda` / `int8_float16`
- fixture: `models-asr\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17\test_wavs\en.wav` (7.152s, en)
- chunk / realtime: 300ms / False

| path | wall s | decode RTF | first text (audio/wall) | final (audio/wall) | CER/WER | text |
|---|---:|---:|---:|---:|---:|---|
| cuda/int8_float16 | 2.214 | 0.309 | 0.60s / 0.052s | 7.15s / 2.214s | 0.000 | `The tribal chieftain called for the boy and presented him with 50 pieces of gold.` |

## Authoritative offline decode

- cuda/int8_float16: 1.019s, 0.133 CER/WER, `The tribal chief then called for the boy and presented him with 50 pieces of gold.`

## Text agreement with the authoritative decode

- cuda/int8_float16: stream-vs-offline error 0.125; final updates=1

## Resources

- cuda/int8_float16: peak working set 709.0 MiB, peak private 2300.6 MiB, own-process GPU n/a

RTF below 1.0 means stream decode work ran faster than audio time; it does not
include a camera/model pre-roll. The first-text audio column is the earliest
possible display boundary on the synthetic 300 ms feed, while wall time includes
the actual decode call. The fixed transcript is published by sherpa-onnx for
`en.wav` and `zh.wav`; no human re-labeling was performed here.
