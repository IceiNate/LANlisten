# Whisper streaming real-audio benchmark

- generated: 2026-12-16T14:16:38.862894+00:00
- host: Windows-11-10.0.22631-SP0
- model: `models\models--Systran--faster-whisper-small\snapshots\536b0662742c02347bc0e980a01041f333bce120` (small)
- device / compute: `cpu` / `int8`
- fixture: `models-asr\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17\test_wavs\en.wav` (7.152s, en)
- chunk / realtime: 300ms / False

| path | wall s | decode RTF | first text (audio/wall) | final (audio/wall) | CER/WER | text |
|---|---:|---:|---:|---:|---:|---|
| cpu/int8 | 35.873 | 5.016 | 0.60s / 1.150s | 7.15s / 35.873s | 0.000 | `The tribal chieftain called for the boy and presented him with 50 pieces of gold.` |

## Authoritative offline decode

- cpu/int8: 1.448s, 0.133 CER/WER, `The tribal chief then called for the boy and presented him with 50 pieces of gold.`

## Text agreement with the authoritative decode

- cpu/int8: stream-vs-offline error 0.125; final updates=1

## Resources

- cpu/int8: peak working set 592.7 MiB, peak private 3176.3 MiB, own-process GPU n/a

RTF below 1.0 means stream decode work ran faster than audio time; it does not
include a camera/model pre-roll. The first-text audio column is the earliest
possible display boundary on the synthetic 300 ms feed, while wall time includes
the actual decode call. The fixed transcript is published by sherpa-onnx for
`en.wav` and `zh.wav`; no human re-labeling was performed here.
