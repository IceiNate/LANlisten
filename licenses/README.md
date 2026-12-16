# License texts shipped with LANlisten

LANlisten's own license is the repository-root `LICENSE` (MIT). The files in
this directory are third-party notices, copied verbatim from the distributions
installed for the Windows x64 / CPython 3.12 build on 2026-12-16.

| Directory / file | Component | Source in the build environment | SHA-256 |
|---|---|---|---|
| `pystray/COPYING` | GPL-3.0 text | `pystray-0.19.5.dist-info/COPYING` | `1e4d0c2eb111b851de12d7b2737195b950fae3620d2a23a474ce8d46e1d2e4b6` |
| `pystray/COPYING.LGPL` | LGPL-3.0 text | `pystray-0.19.5.dist-info/COPYING.LGPL` | `e583ee8a64cd2ae744422bf76a1295838acae3698347f3a2af07462ddfaf0d2d` |
| `libsndfile/COPYING` | LGPL-2.1 text | soundfile 0.14.0 `_soundfile_data/COPYING` | `ad01ea5cd2755f6048383c8d54c88459cd6fcb17757c5c8892f8c5ea060f6140` |
| `libsndfile/soundfile-LICENSE` | python-soundfile BSD-3-Clause | `soundfile-0.14.0.dist-info/LICENSE` | `0dd2e411fed553ba891845077e5a32c5b726d1bbc46ff31a2118ae1ccf816752` |
| `faster-whisper/LICENSE` | faster-whisper MIT | `faster_whisper-1.2.1.dist-info/LICENSE` | `af6798135e729f8aa6c853936d037dfdea449734d26b8ea6a89805fca758c0d5` |
| `silero-vad/LICENSE` | Silero VAD MIT | https://github.com/snakers4/silero-vad/blob/master/LICENSE, fetched 2026-12-16 | see `Get-FileHash` |
| `3dspeaker-campplus/LICENSE` | Apache-2.0 text (CAM++ speaker embedder) | https://www.apache.org/licenses/LICENSE-2.0.txt, fetched 2026-12-17 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |

The Silero VAD v6 ONNX asset is redistributed inside the unmodified
faster-whisper wheel. Its MIT notice names the Silero Team; the wrapper's MIT
notice is listed separately. `scripts/build_release.py` includes this directory
and its subdirectories in the portable archive, and `install.iss` installs it
when present. Keep this file and all referenced texts together when updating a
dependency; a version change may change the license or hash.

See the repository-root `THIRD_PARTY_NOTICES.md` for the full component inventory
and release checklist. Additional packages may carry their own licenses inside
the PyInstaller application directory; this directory supplies the full
weak-copyleft texts and notices called out by that checklist.
