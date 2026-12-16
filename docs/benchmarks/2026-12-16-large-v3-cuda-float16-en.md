# Whisper streaming real-audio benchmark

- generated: 2026-12-16T14:33:32.314237+00:00
- host: Windows-11-10.0.22631-SP0
- model: `models\models--Systran--faster-whisper-large-v3\snapshots\edaa852ec7e145841d8ffdb056a99866b5f0a478` (large-v3)
- device / compute: `cuda` / `float16`
- fixture: `models-asr\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17\test_wavs\en.wav` (7.152s, en)
- chunk / realtime: 300ms / False

| path | wall s | decode RTF | first text (audio/wall) | final (audio/wall) | CER/WER | text |
|---|---:|---:|---:|---:|---:|---|
| cuda/float16 | 7.021 | 0.982 | 1.50s / 0.662s | 7.15s / 7.021s | 0.067 | `The tribal chieftain called for the boy and presented him with fifty pieces of gold.` |

## Authoritative offline decode

- cuda/float16: 1.347s, 0.000 CER/WER, `The tribal chieftain called for the boy and presented him with 50 pieces of gold.`

## Text agreement with the authoritative decode

- cuda/float16: stream-vs-offline error 0.067; final updates=1

## Resources

- cuda/float16: peak working set 2980.2 MiB, peak private 5989.2 MiB, own-process GPU n/a

RTF below 1.0 means stream decode work ran faster than audio time; it does not
include a camera/model pre-roll. The first-text audio column is the earliest
possible display boundary on the synthetic 300 ms feed, while wall time includes
the actual decode call. The fixed transcript is published by sherpa-onnx for
`en.wav` and `zh.wav`; no human re-labeling was performed here.
