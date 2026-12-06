# Third-Party Notices

LANlisten itself is distributed under the MIT License (see [LICENSE](LICENSE)).
This file lists the third-party software and machine-learning model weights that
are redistributed with the Windows build (`dist\LANlisten\`, packaged by
`installer\LANlisten-Setup-*.exe`).

Last updated: 2026-12-06 · applies to LANlisten 1.0.0.

Versions in the first table are the ones pinned in `requirements.txt`. Transitive
versions were read from the build environment (CPython 3.12, Windows x64).
PyInstaller copies only the modules that are actually imported, so the
authoritative inventory is the built tree — see [Before release](#before-release).

## Software bundled with the application

### Direct dependencies

| Component | Version | License | Source |
|---|---|---|---|
| faster-whisper | 1.2.1 | MIT | https://github.com/SYSTRAN/faster-whisper |
| CTranslate2 | 4.9.2 | MIT | https://github.com/OpenNMT/CTranslate2 |
| sherpa-onnx (runtime) | 2.0.3 | Apache-2.0 | https://github.com/k2-fsa/sherpa-onnx |
| soundcard | 0.4.6 | BSD-3-Clause | https://github.com/bastibe/SoundCard |
| soundfile (PySoundFile) | 0.14.0 | BSD-3-Clause | https://github.com/bastibe/python-soundfile |
| pystray | 0.19.5 | **LGPL-3.0** | https://github.com/moses-palmer/pystray |
| Pillow | 13.0.0 | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| NumPy | 2.5.5 | BSD-3-Clause | https://github.com/numpy/numpy |
| onnxruntime | 1.32.0 | MIT | https://github.com/microsoft/onnxruntime |
| httpx | 0.29.0 | BSD-3-Clause | https://github.com/encode/httpx |

### Transitive dependencies

Pulled in by the packages above; the ones actually imported end up in the build.

| Component | Version | License | Source |
|---|---|---|---|
| httpcore | 1.0.9 | BSD-3-Clause | https://github.com/encode/httpcore |
| h11 | 0.16.0 | MIT | https://github.com/python-hyper/h11 |
| anyio | 4.16.0 | MIT | https://github.com/agronholm/anyio |
| certifi | 2026.11.20 | MPL-2.0 | https://github.com/certifi/python-certifi |
| idna | 3.21 | BSD-3-Clause | https://github.com/kjd/idna |
| tokenizers | 0.23.3 | Apache-2.0 | https://github.com/huggingface/tokenizers |
| huggingface-hub | 2.6.0 | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| hf-xet | 1.8.0 | Apache-2.0 | https://github.com/huggingface/xet |
| filelock | 4.3.3 | MIT | https://github.com/tox-dev/filelock |
| fsspec | 2026.9.0 | BSD-3-Clause | https://github.com/fsspec/filesystem_spec |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm |
| PyYAML | 6.0.4 | MIT | https://github.com/yaml/pyyaml |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| typing_extensions | 4.16.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| protobuf | 7.36.2 | BSD-3-Clause | https://github.com/protocolbuffers/protobuf |
| flatbuffers | 25.12.19 | Apache-2.0 | https://github.com/google/flatbuffers |
| cffi | 2.1.1 | MIT-0 | https://github.com/python-cffi/cffi |
| pycparser | 3.12 | BSD-3-Clause | https://github.com/eliben/pycparser |
| six | 1.17.0 | MIT | https://github.com/benjaminp/six |
| click | 8.5.1 | BSD-3-Clause | https://github.com/pallets/click |
| colorama | 0.4.6 | BSD-3-Clause | https://github.com/tartley/colorama |

> The build environment also contains `httpx2` / `httpcore2` 2.18.0 (the pydantic
> fork of httpx, BSD-3-Clause). If a release build collects those instead of
> `httpx` / `httpcore`, add them here before shipping.

### Native binaries and platform runtime

The one-dir build redistributes compiled binaries, not just Python code:

| Binary / runtime | Provided by | License | Notes |
|---|---|---|---|
| `libsndfile_x64.dll` | soundfile 0.14.0 wheel (`_soundfile_data\`) | **LGPL-2.1-or-later** | The wheel ships the LGPL text as `_soundfile_data\COPYING` (verified: GNU LGPL Version 2.1). |
| `ctranslate2.dll`, `_ext.cp312-win_amd64.pyd` | CTranslate2 4.9.2 | MIT | — |
| `libiomp5md.dll` | CTranslate2 4.9.2 wheel | Intel OpenMP runtime — **not** covered by CTranslate2's MIT license | Verify Intel's redistributable terms before release. |
| `cudnn64_9.dll` | CTranslate2 4.9.2 wheel | NVIDIA cuDNN component — **not** covered by CTranslate2's MIT license | Verify NVIDIA's redistributable terms before release. |
| `onnxruntime.dll`, `onnxruntime_providers_shared.dll` | onnxruntime 1.32.0 | MIT | — |
| sherpa-onnx native libraries | sherpa-onnx 2.0.3 | Apache-2.0 | — |
| CPython 3.12 runtime | PyInstaller build | PSF-2.0 | Includes zlib, libffi and (when `ssl` is imported) OpenSSL 3.x — Apache-2.0. |
| Tcl/Tk (`tcl86t.dll`, `tk86t.dll`, `tcl\`) | CPython / PyInstaller | Tcl/Tk license (BSD-style) | Only present because the GUI uses tkinter. |

## Bundled model weights

The spec ships only `*.int8.onnx` and `tokens.txt` from each model directory
(fp16/fp32 weights and bundled `test_wavs` are excluded at build time).

| Model directory | License | Obligations |
|---|---|---|
| `models-asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` | **FunASR Model Open Source License Agreement v1.1** — a custom license, *not* Apache-2.0 (Hugging Face metadata says `license: other`) | Attribute source and author, retain the model names, no denigration clause, license terminates on breach |
| `models-asr/sherpa-onnx-zipformer-ja-en-reazonspeech-2025-01-17` | **Unverified — no license file is shipped with the model** | Do not ship binaries containing this model until the upstream license is confirmed |

### SenseVoice (zh/en/ja/ko/yue)

- Upstream: converted by k2-fsa/sherpa-onnx from
  https://github.com/FunAudioLLM/SenseVoice (per the model's `README.md`).
- The `LICENSE` file in the model directory carries no terms at all; it is a
  single pointer line: `Ref to https://github.com/modelscope/FunASR?tab=readme-ov-file#license`.
- The referenced terms are the **FunASR Model Open Source License Agreement
  v1.1**, Copyright (C) [2023-2028] Alibaba Group. Key clauses:
  - §2.2 — "When using, copying, modifying, and sharing [FunASR Software], you
    must attribute the source and author information and retain relevant model
    names in [FunASR Software]."
  - §5 — "If you violate any terms of this agreement, your license will
    automatically terminate, and you must cease using, copying, modifying, and
    sharing [FunASR Software]."
  - §7 — governed by the laws of "[Country/Region]" (the placeholders were never
    filled in upstream).
  - §4.2 also revokes the license for public denigration of the model — an
    unusual behavioural clause worth noting for commercial distribution.
- Practical consequence: the application must display a visible credit such as
  "SenseVoice (FunAudioLLM, Alibaba Group)" and must keep the model name
  unchanged (do not rename the bundled directory or the files).

### Zipformer ja-en (ReazonSpeech)

Facts verified in this repository and online on 2026-12-06:

- The model directory contains **no** `LICENSE` / `COPYING` file. `README.md`
  only says: "Files in this repo are from
  https://huggingface.co/reazon-research/reazonspeech-k2-v2-ja-en/tree/main".
- That Hugging Face repository returns **404** (checked 2026-12-06); the
  original model card is no longer publicly reachable.
- The sherpa-onnx mirror `csukuangfj/reazonspeech-k2-v2-ja-en` has an empty model
  card ("empty or missing yaml metadata"), i.e. no declared license.
- Circumstantial evidence only: the sibling Japanese model
  `reazon-research/reazonspeech-k2-v2` declares `license: apache-2.0`, and
  Reazon states that its ASR models are published under Apache-2.0 while the
  ReazonSpeech corpus itself is CDLA-Sharing-1.0.

**Conclusion: the license of the ja-en variant cannot be established from what
this repository contains.** Until the upstream rights holder confirms it in
writing, treat these weights as non-redistributable and do not publish an
installer that ships them.

## LGPL components: pystray and libsndfile

Two bundled components are weak-copyleft: **pystray 0.19.5 (LGPL-3.0)** and
**libsndfile (LGPL-2.1-or-later, bundled in the soundfile wheel)**. Distributing
a binary that contains them requires:

1. shipping the full license texts (LGPL-3.0 for pystray, LGPL-2.1 for
   libsndfile — the latter is available verbatim as `_soundfile_data\COPYING` in
   the soundfile wheel);
2. stating that the libraries are used unmodified;
3. enabling the recipient to replace the library with a modified version;
4. providing the corresponding source code, or a written offer to do so.

How that maps onto this application:

- **libsndfile** is a standalone DLL loaded at runtime from `_soundfile_data\`.
  Replacing it with a compatible `libsndfile_x64.dll` is enough, so
  requirement 3 is satisfied by the file layout. Source: https://github.com/libsndfile/libsndfile.
- **pystray** is pure Python and ends up compiled inside the PyInstaller archive,
  so an end user cannot swap it in place. The defensible approach is to publish
  the exact pystray source, the build inputs (`requirements.txt`, `LANlisten.spec`,
  `install.iss`) and a written offer, so anyone can rebuild the application with
  a modified pystray.

## Before release

- [ ] Ship the LGPL texts in `licenses\` (`pystray` LGPL-3.0, `libsndfile`
      LGPL-2.1) — `install.iss` already has an optional `licenses\*` entry.
- [ ] Add the SenseVoice credit ("SenseVoice (FunAudioLLM, Alibaba Group)") to the
      About box / README, and keep the model directory name unchanged.
- [ ] Confirm the ja-en ReazonSpeech model license with the upstream rights
      holder in writing; until then do not distribute those weights.
- [ ] Confirm the redistribution terms for `libiomp5md.dll` (Intel OpenMP) and
      `cudnn64_9.dll` (NVIDIA cuDNN) that the CTranslate2 wheel bundles.
- [ ] Generate the authoritative component list from the actual build tree
      (e.g. `pip-licenses` over the build environment plus a listing of
      `dist\LANlisten\_internal`), and reconcile it with the tables above.
- [ ] Note: `av` (PyAV) was removed from `requirements.txt` and the spec on
      2026-12-06, so no PyAV or FFmpeg binaries are redistributed any more.

## Reporting

If you believe a component is missing from this file or is listed with the wrong
license, please open an issue in the LANlisten repository.
