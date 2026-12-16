# LANlisten

English | [简体中文](README.zh-CN.md)

Real-time subtitles for **anything that makes sound on your PC**.

LANlisten listens to what your machine is already playing — a browser tab, a video player,
a game, a local media file — transcribes the speech on the spot, translates it into Chinese,
and draws it in a floating subtitle bar that sits on top of whatever you are watching.

No player plugin. No hooking into the app. If it comes out of your speakers, it gets subtitles.

```
speaker output ──WASAPI loopback──> Silero VAD ──> per-language ASR (sherpa / whisper)
   or one process                                                      │
                                        original + translation on screen <── local Ollama
```

## What it does

- **Low latency** — the earlier silence-cut → whole-sentence ASR → whole-sentence translation route measured **0.44–0.65 s** on a 16 GB laptop GPU (VAD 0.2 s + ASR 0.03–0.3 s + translation 0.2–0.35 s). Streaming draft timing depends on language, model and hardware; those old numbers are not a blanket claim for the new paths.
- **Five languages** — Japanese, English, Korean, Chinese, Cantonese. Auto-detected, or lock one manually.
- **Per-language ASR routing** — Japanese goes to a sherpa-onnx zipformer trained on Japanese (RTF ≈ 0.015, an order of magnitude faster than Whisper), Chinese/Cantonese to SenseVoice (with punctuation and casing), English and Korean to Whisper large-v3. All local, no network.
- **Bilingual overlay** — original on one line, translation on the next; switch to original-only or translation-only from the tray or the settings panel.
- **Adjustable box** — rows (1–12), width (40–100% of the screen), max height (30–90%), font size, background and position are all configurable, and the whole box is kept on screen.
- **Click-through** — by default the subtitle bar ignores the mouse so you can still click the video underneath.
- **Whole sentences only** — partial hypotheses are displayed but never sent to the translator, so you spend far fewer tokens and the translation does not flicker every half second.
- **Two-tone prefix** — bright marks the confirmed part and grey the still-changing tail. Confirmed text is grow-only within the draft, but the whole draft can still be revised by a later hypothesis or by the authoritative sentence-end decode.
- **Streaming draft (Whisper route)** — when Whisper is resident, later audio is decoded incrementally from the loaded model and LocalAgreement separates a bright confirmed prefix from the dim provisional tail. Whisper holds back the last couple of word/character units until more audio agrees. The confirmed prefix grows, but the **whole draft may still shorten or change**; it is never authoritative. Other routes retain their existing cadence.
- **Authoritative whole-sentence finish** — at VAD sentence end, the complete slice is decoded again through the normal ASR route, then translated as a sentence by default. Draft guesses are shown only on the overlay and are not written to transcripts, exports or the subtitle library. The final decode may correct even bright draft text.
- **Subtitle library and editor** — an optional text-only, audio-free SQLite library stores the same finalized lines for search, editing, correction of translations, deletion and speaker renaming. Keep a backup before editing.
- **Optional speaker labels** — the package ships the CAM++ speaker embedder (`_internal\models-speaker`, Apache-2.0, about 27 MB); when it is missing, labels turn off and ASR/translation/subtitles keep working.
- **Single process capture** — optionally listen only to PotPlayer, a browser or a game, ignoring everything else (Windows 10 2004+).
- **Local translation** — defaults to Ollama with `qwen3.5:9b`: free, offline, ~0.2 s per sentence. Falls back to a cloud backend if you configure one.
- **Scrolling history** — the last few lines stay on screen, fading out like a danmaku track.
- **Long-sentence mode** — each line can wrap to 1–12 rows instead of being cut off.
- **Per-session transcript folder** — every run writes `transcript.txt`, `transcript.md`, `live.html`, `subtitle.srt` and `subtitle.vtt`, and asks whether to keep them when you quit. The log deliberately holds no subtitle text; [PRIVACY.md](PRIVACY.md) has the details.

## Requirements

- Windows 10 2004 or newer (process capture and WASAPI loopback need it)
- NVIDIA GPU with ~3 GB free VRAM for Whisper large-v3 (CPU works, much slower)
- [Ollama](https://ollama.com/) for local translation: `ollama pull qwen3.5:9b`
- Python 3.12

## Why this one

Most "real-time subtitle" projects are one of three things: a streaming ASR *server* you still have
to feed and render yourself, a plugin for one specific player, or a meeting assistant that records
your microphone. This one is a finished desktop overlay, and the numbers are measured rather than
claimed.

| | LANlisten | WhisperLiveKit | LiveCaptions-Translator | my-translator | AudioScript | hayamimi |
|---|---|---|---|---|---|---|
| Stars | — | 11.3k | 4.2k | 1.3k | 500 | 469 |
| Latency (end to end) | **0.44–0.65 s** (measured) | "ultra-low", no figure | Windows Live Captions latency | ~2 s cloud / ~10 s local (their README) | not stated | ~0.24 s avg, ~0.1 s for ja (their README) |
| Captures | system mix **or one process** | audio you send it | system (via Live Captions) | system | system / mic / app | mic / system |
| Subtitle overlay | yes, click-through, built in | no (server + web UI) | yes | yes | yes | terminal |
| Translates | yes, local LLM | optional | yes | yes | built-in en↔zh only | no |
| Fully offline | yes by default | depends on setup | needs cloud | local mode only | yes | yes |
| Cost | 0 | 0–API | API | API | 0 | 0 |

Concretely, where this one is ahead:

- **Latency that is actually measured.** 0.44–0.65 s end to end on a 16 GB laptop GPU: 0.2 s of VAD,
  30–300 ms of ASR, 150–350 ms of local translation. For reference, `my-translator` documents ~10 s
  for its local mode.
- **Per-language model routing, not one model for everything.** Japanese runs on a sherpa-onnx
  zipformer (RTF ≈ 0.015, ~14× faster than Whisper large-v3 on the same clips and much more accurate
  on Japanese: 3.8% CER vs 13.8% for `whisper-large-v3-turbo`), Chinese/Cantonese on SenseVoice
  (punctuation and casing included), English and Korean on Whisper large-v3. Nobody else routes.
- **Zero marginal cost.** Local ASR and a local 9B model mean a two-hour video costs nothing and
  never touches the network.
- **Per-process capture.** Listen to one app and ignore everything else — no virtual cable, no
  muting your other windows.
- **Built for reading, not for demos.** Stable prefix (confirmed text is never rewritten), whole
  sentence translation only, fading danmaku history, 1–12 row wrapping, and SRT/VTT/TXT/MD/live-HTML
  written per session.

Scope of streaming: default `streaming_asr: "whisper"` reuses a resident CUDA Whisper model for incremental
**source-text drafts**. Routes that use the offline SenseVoice/sherpa models (for example
`asr_engine: "auto"` with an explicit zh/yue/ja language) still emit whole-slice drafts on the existing
cadence. On CPU, measured Whisper RTF is 4.08-4.32 (four times slower than real time), so the runtime
deliberately keeps the sentence-end path instead of attaching lagging live drafts. Only the sentence-end
whole-slice decode is authoritative and persisted; a live draft marked final is still display-only.
Fixed English/Chinese latency, accuracy and memory measurements are in
[`docs/benchmarks/README.md`](docs/benchmarks/README.md); other devices and languages should rerun that
harness rather than inherit these numbers.
Original-text drafts arrive before whole-sentence translations; this is not word-aligned simultaneous
interpretation.

CUDA does not use one refresh cadence for every model: the draft step is automatic, `750 ms` for
large-v3, `500 ms` for medium/turbo and `250 ms` for small. On the reference machine large-v3 at
750 ms produced its first draft in ~1.8 s at RTF 0.40–0.50; at 250 ms RTF rose to 1.32–1.44 and kept
falling behind. `streaming_step_ms` can override it, but faster is not automatically better.

## Install

### Installer or portable ZIP

Two prebuilt routes, neither of which bundles ASR weights: whisper large-v3 alone is 2.9 GB, the
model licences are not uniform (see `THIRD_PARTY_NOTICES.md`), and shipping weights is not this
repository's job. Weights come from `download_models.py` or the in-app model wizard.

Download from <https://github.com/IceiNate/LANlisten/releases>:

- `LANlisten-Setup-1.0.0.exe` plus `LANlisten-Setup-1.0.0-1.bin` — both files must sit in the same
  folder because the installer spans its payload across them. Installs to
  `%LOCALAPPDATA%\Programs\LANlisten` by default.
- `LANlisten-1.0.0-windows-x64-portable.zip` — unpack and run, no registry writes.

Both carry the 17 CUDA 12 / cuDNN 9 runtime DLLs (~1.95 GB under `cuda\`), so no CUDA toolkit is
needed on the target machine; an NVIDIA driver still is. Machines without a usable GPU fall back to the
the CPU-only path (Whisper RTF 4.08-4.32, see [docs/benchmarks/README.md](docs/benchmarks/README.md)). The release also ships `SHA256SUMS.txt`:

```powershell
Get-FileHash .\LANlisten-Setup-1.0.0.exe -Algorithm SHA256
```

> Verified on 2026-12-17 on the reference machine: the installer completed in 98.9 s into an empty
> `%TEMP%` folder, landing 1179 files, and left nothing behind after uninstalling; the portable ZIP
> played 765 s of real English audio on a hidden desktop and produced 72 finalized lines with no
> crash. Note that **running the installer from this repository's own `release\` folder fails
> immediately**; copy both files to an empty local folder first.

### Source only

There are still no ASR weights in the repository — that part is deliberate. To run from source:

```powershell
git clone https://github.com/IceiNate/LANlisten.git
cd LANlisten
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
python download_models.py            # ~3.2 GB, one time, resumable
python LANlisten.py
```

`download_models.py` fetches what is missing (`--check` lists what you already have, `--whisper turbo`
picks the smaller Whisper). Nothing else needs manual setup.

To make a standalone `LANlisten.exe`, see [Building](#building): `python scripts\build_release.py` runs PyInstaller, stages the CUDA
DLLs into `dist\LANlisten\cuda\`, and writes the portable ZIP.

## Usage

```powershell
python LANlisten.py                 # listen to the whole system
python LANlisten.py --lang ja       # lock the source language
python LANlisten.py --no-orig       # translation only (subtitle_mode=trans)
python LANlisten.py --orig-only     # original text only (subtitle_mode=orig)
python LANlisten.py --max-lines 6   # up to 6 wrapped lines per block (1-12)
python LANlisten.py --export orig   # archive source text only (auto/both/orig/trans)
python LANlisten.py --process PotPlayerMini64.exe   # one app only
python LANlisten.py --mic mix                        # system audio + microphone together
python LANlisten.py --mic only --mic-device "Headset"  # microphone only
python LANlisten.py --target-langs ja                 # translate into Japanese
python LANlisten.py --target-langs zh,ja              # show two translations at once
python LANlisten.py --model my-cloud-model          # cloud translation model — not a local ASR model
python LANlisten.py --file sample.wav               # test with a file
python LANlisten.py --list          # list loopback devices
```

Drag the bar to move it, scroll on it to resize, right-click it to lock the position.
The tray icon has the rest: display mode (original + translation / original only / translation only), history
lines, the settings panel (display mode, export content, rows, width, max height), **Copy OBS source
URL** for streamers, and **清空日志** (Clear log) to empty `LANlisten.log`.

### Configuration

Settings live in `%APPDATA%\LANlisten\settings.json`. Everything is editable from the tray panel too.

Every control in the settings panel only writes to `settings.json` when you actually touch it. Refills the program triggers itself — switching the display mode from the tray, editing hotwords, changing the history line count, all of which redraw the panel's widgets — are no longer mistaken for your choice. Before, that step could quietly turn `both` into `orig`, and the subtitle bar then showed only the original text.

| Key | Default | Meaning |
|---|---|---|
| `lang` | `auto` | `auto`, `ja`, `en`, `ko`, `zh`, `yue` |
| `asr_engine` | `auto` | `auto`, `whisper`, `sherpa` |
| `mt_backend` | `local` | `local` (Ollama) or `cloud` |
| `ollama_model` | `qwen3.5:9b` | any model you have pulled |
| `ollama_num_ctx` | `2048` | must match the resident Ollama instance, or every request reloads the model (+5 s) |
| `unload_model_on_exit` | `true` | drop the model from VRAM on exit (the ollama service keeps running, so the next start is still fast) |
| `exit_drain_s` | `6.0` | wait this long for the last translations before quitting; anything left is written to the transcript without one |
| `cloud_base` | `""` | Anthropic-Messages-compatible endpoint URL |
| `cloud_models` | `[]` | model names, tried in order |
| `cloud_token_env` | `LANLISTEN_API_KEY` | env var holding the API key |
| `capture_mode` | `system` | `system` or `process` |
| `target_process` | `""` | exe name or PID when `capture_mode` is `process` |
| `silence_ms` | `200` | silence that ends a sentence |
| `subtitle_mode` | `both` | `both`, `orig` (original only), `trans` (translation only) |
| `export_mode` | `auto` | what gets written to txt/md/html/srt/vtt: `auto` follows `subtitle_mode`, or force `both` / `orig` / `trans`. Display is unaffected |
| `max_lines` | `2` | max wrapped lines per block, 1–12 |
| `max_height_ratio` | `0.72` | whole-box height cap as a fraction of screen height, 0.30–0.95 |
| `history_count` | `3` | fading history lines, 0 disables |
| `show_original` | `true` | legacy alias for `subtitle_mode`, kept in sync on save |
| `save_transcript` / `save_subtitle_file` | `true` | `save_transcript` governs all five session files (txt/md/html/srt/vtt) — `false` writes none of them; `save_subtitle_file` turns srt+vtt off on their own |
| `ask_keep_transcript` | `true` | ask on exit whether to keep this session's files |
| `tick_ms` | `100` | how often the VAD looks at its buffer; lower = faster drafts, more CPU |
| `partial_interval_s` | `0.30` | minimum gap between two drafts of the same sentence |
| `partial_min_growth_ms` | `150` | new speech required between drafts, so a pause never re-recognises the same audio |
| `min_partial_chars` | `4` | drafts shorter than this many characters stay off screen |
| `obs_source` | `true` | serve the local OBS subtitle page (`obs.py`); off = no port is bound |
| `obs_port` | `8765` | port for that page; if it is taken the server slides to the next free one |
| `mic_mode` | `off` | microphone: `off` system audio only / `mix` system audio + mic summed / `only` mic only |
| `mic_device` | `""` | name fragment or device id; empty = system default microphone |
| `mic_gain` | `1.0` | microphone gain applied before mixing; raise it if your voice sits too low |
| `target_langs` | `[]` | translation languages; empty = Simplified Chinese, one entry switches the target, two entries show **both at once** |
| `asr_max_engines` | `2` | max resident ASR engines (1–4); extra ones are evicted LRU, never the one mid-sentence |
| `streaming_asr` | `"whisper"` | incremental source drafts: `whisper` reuses only a resident CUDA Whisper model; `off` disables. SenseVoice/sherpa keep whole-slice cadence |
| `streaming_step_ms` | `0` | minimum decode step in ms. 0 = model-dependent (large-v3 750 / medium and turbo 500 / small 250); explicit values are clamped to 250–5000 |
| `normalize_numbers` | `true` | write numbers as digits in zh/ja: `三千五百` → `3500`, `百分之三十` → `30%` |
| `ja_punctuate` | `true` | add `、` and `。` to Japanese output that arrives without punctuation |
| `hotword_fuzzy` | `true` | repair near-miss readings of hotwords by similarity, keeping trailing particles |
| `hotword_fuzzy_sim` | `0.70` | similarity threshold for that repair; raise it if it starts eating real words |
| `hotkeys` | five defaults | global hotkeys, see below; `{}` turns them off |

Rules can also live in `%APPDATA%\LANlisten\settings.json` and are merged with the file: `hotwords` (list of strings, same as a bare word) and `replace_rules` (`{"wrong": "right"}` or `[["wrong", "right"]]`, same as `wrong=right`). The file is easier to maintain; the keys travel with your config.

### Hotword dictionary

Tray → **Edit hotwords**, or edit `%APPDATA%\LANlisten\hotwords.txt` directly. A change applies to the
**next** line of subtitle; text already on screen is left alone.

One rule per line, two shapes:

| Shape | Effect | Example |
|---|---|---|
| `wrong=right` | deterministic rewrite of the final text, starting at a word boundary | `兰里森=LANlisten` |
| a bare word | hotword: participates in **fuzzy repair** of kana near-misses | `ハイタイ`, `タイタニック` |

- Hotwords **do not change what the recogniser hears**; they repair the text afterwards. That is
  deliberate: without sampling Whisper is nearly deterministic, so a prompt can only *add* tokens —
  a hotword absent from the audio becomes a hallucination on every quiet passage.
- **Fuzzy repair** is narrow by design: kana runs only, at most two characters of difference, three
  characters minimum, and the run must start at a word boundary. A misheard tail is corrected while
  the trailing particle is kept (`どのタイタニクは` → `どのタイタニックは`, never a bare
  `どのタイタニック`).
- Chinese cannot be repaired this way — one hanzi is a whole syllable — so put Chinese mistakes in
  `错=对` instead.
- Rules may contain punctuation (`Wi-Fi`), and are not cut at a sentence boundary.
- Up to 500 rules; the rest is ignored.

### Numbers and punctuation

Both are on by default; edit `settings.json` and restart.

- Numbers become digits in Chinese and Japanese, but **idioms are left alone** (`一流` "first-rate",
  `万一` "just in case", `十分` "plenty") and a lone digit only converts when a counter follows it
  (`个月`, `円`, `人`), so `一般人` never turns into `1般人`. A duration such as `十分钟` does become
  `10分钟`.
- Japanese gets `、` after connectives and a closing `。` when the recogniser omits it.
- Neither touches English or Korean output, and neither touches the translation.

### Global hotkeys

They work while the subtitle box is unfocused. Five are bound by default:

| Combo | Action |
|---|---|
| `Ctrl+Alt+P` | pause / resume recognition and translation |
| `Ctrl+Alt+O` | cycle display mode: both → original only → translation only |
| `Ctrl+Alt+H` | show / hide history lines |
| `Ctrl+Alt+C` | clear the current line, keep history |
| `Ctrl+Alt+Q` | quit |

Change them through the `hotkeys` key, whose values are `pause` / `mode` / `hist` / `clear` / `quit`:

```json
"hotkeys": {"ctrl+shift+p": "pause", "ctrl+alt+m": "mode"}
```

- A combo **must include a modifier** (`ctrl` / `alt` / `shift` / `win`). A bare `f10` is refused so the
  hotkey cannot swallow ordinary typing.
- A combo already taken by another program, or a spec that does not parse, is skipped with one line in
  the log — it never crashes the app.
- `"hotkeys": {}` disables them entirely.

### OBS / streaming: a clean subtitle source

**Copy OBS source URL** in the tray puts a loopback address carrying the token on the
clipboard; paste it into an OBS **Browser** source to burn the subtitles into your stream:

```
http://127.0.0.1:8765/?token=YOUR_TOKEN&show=partial&lang=both
```

This is deliberately not `live.html`. That page is for a human reading along (dark theme,
timestamps, whole transcript); this one is for the camera: **transparent background, no controls,
only the current sentence**, large type with a text shadow so it stays readable over video.

| Param | Values | Meaning |
|---|---|---|
| `show` | `partial` (default) | the current sentence: the draft while speaking, the final once it lands |
| | `final` | finals only, drafts never appear |
| `lang` | `orig` | source line only |
| | `trans` | translation line only |
| | `both` (default) | source line plus translation line |
| `size` | 10–200 | source font size in px (default 34); the translation is 0.82× that |
| `bg` | any CSS colour | convenience for previewing in a browser — **do not pass it in OBS**, it kills the transparency |

- The address carries a **token** — generated on first run and kept in `settings.json` — and
  `/state` and `/events` return `403` without it. Paste the URL the tray gives you instead of typing one.
- Updates arrive over **SSE**, so the page changes the moment a subtitle does; an idle connection
  costs nothing, and the browser reconnects by itself after a drop.
- The server binds `127.0.0.1` only, so nothing on the LAN can reach it. `obs_port` picks the port
  (default 8765); when it is busy the server slides to the next free port and logs the real URL.
- Set `obs_source` to `false` to turn the server off entirely.
- In OBS: stretch the source to full screen, enable "Refresh browser when scene becomes active",
  and leave the custom CSS empty (transparent by default).

### Draft subtitles

While somebody is still talking the original line on screen is a **live draft**. Whisper decodes
only the newly arrived audio on a model-dependent step (250–750 ms); the offline routes keep their
older whole-slice cadence.

- **Confirmed text never goes backwards.** A draft is locked in by longest-common-prefix between
  consecutive hypotheses; the confirmed part is drawn bright and only grows, rewrites happen in
  the dim tail.
- **200 ms of silence finalises** the sentence (`silence_ms`); that is when it is translated and
  archived.
- **Stale drafts are dropped**: the ASR queue keeps only the newest draft plus finals, so captions
  never fall behind.
- Drafts never enter the history lines, `transcript.txt`, or `srt/vtt`; only finalised sentences do.
- Cost: small Whisper on GPU measured English RTF 0.309 and Chinese 0.257; large-v3 needs the
  automatic 750 ms step (RTF 0.40–0.50), otherwise decoding falls behind. Japanese/Chinese through
  CPU sherpa measured 30–120 ms per whole-slice draft. Drafts use `beam_size=1`; the final decode
  remains beam-search quality.
- Cheaper CPU: raise `partial_interval_s` to `0.6`. Steadier drafts: `0.5`–`0.9`.

> Whisper mode deliberately **does not** use the rolling "last few seconds only" window from
> `docs/streaming-eval.zh-CN.md` (L1 / LocalAgreement-2): on truncated audio Whisper hallucinates,
> and a hallucination that lands in the confirmed prefix can never be taken back — which breaks the
> guarantee above. The full-utterance re-decode is paid for by the newest-only queue.

### Source-only mode (no translation at all)

With **display mode = original only**, the app never calls the translator: no Ollama request, no
VRAM for the 9B model, no added latency — end to end is just `VAD + ASR`. Exported
`transcript.txt/.md/.html` and `subtitle.srt/.vtt` then contain the source text only, with no
blank lines or empty translation cues.

The same fallback covers a translator that is unavailable for other reasons — Ollama not running,
model not pulled, cloud key rejected. The recognised sentence is still shown on the subtitle bar,
still written to the transcript and the history, just without a translation, and a one-time error
state says why. Before, such a sentence was dropped entirely: the subtitle bar never appeared, so
it looked as if nothing had been recognised at all.

If instead you want *bilingual on screen but source-only on disk*, keep the display mode on
`both` and set **export content** to `orig`:

| Display | Export | Result |
|---|---|---|
| both | auto (default) | bilingual overlay, bilingual archive |
| orig | auto (default) | source-only overlay, source-only archive, **translator never runs** |
| both | orig | bilingual overlay, source-only archive |
| both | trans | bilingual overlay, translation-only archive |

### Engine pool and VRAM (LRU)

Keeping whisper large-v3, sherpa-ja and SenseVoice all resident burns a lot of VRAM. At most
`asr_max_engines` (default 2) are now kept in memory:

- switching back to a recently used language costs no load at all;
- a third engine evicts the least recently used one, logged as `[asr] 卸载引擎 ja（LRU，常驻 1/2）`;
- **an engine in the middle of a sentence is never unloaded**; when nothing can be freed the pool
  overflows temporarily (logged) instead of killing the running recognition;
- `asr_max_engines: 1` is the most frugal (the old one-at-a-time behaviour), `3`–`4` suits
  constant language switching.

### Two translations at once

Translations default to Simplified Chinese. Give `target_langs` two languages and both are
shown on screen:

```json
{ "target_langs": ["zh", "ja"] }
```

```bat
LANlisten.exe --target-langs zh,ja
```

- **One request, two languages.** The subtitle is not translated twice: the prompt asks for one
  `zh:` / `ja:` line each and the reply is split on those labels, so the cost is the extra few
  dozen tokens for the second line, not a second round trip.
- Each language keeps **its own line** in the overlay (`max_lines` is the combined budget). When
  text overflows the font shrinks first (28 → 20 px) and lines are only truncated at the smallest
  size, so Chinese can never push Japanese off the screen entirely.
- Parsing is **lenient**: an unlabelled two-line reply is read positionally, and a reply that
  contains only one language degrades to that one language instead of concatenating mismatched
  text.
- Archives, SRT/VTT, `live.html` and the OBS source all carry both lines.
- Two languages maximum; extra entries are logged and ignored.

### Microphone + system audio

`mic_mode` defaults to `off`, i.e. system audio only, exactly as before. To caption **your own
voice** too — co-op commentary, reading along with a video, a meeting where both sides matter:

| `mic_mode` | Captures | Good for |
|---|---|---|
| `off` | system audio only | watching streams, films (default) |
| `mix` | system audio + microphone, summed per frame | narrating over a video |
| `only` | microphone only | pure dictation / recording |

- The two sources are **summed frame by frame** after each is resampled to 16 kHz, so nothing is
  dropped the way a naive concatenation would.
- Summing can exceed 1.0 and clip (audible crackle, worse ASR), so the mix goes through a
  **soft limiter**: untouched below 0.55, smoothly compressed toward 0.98 above it.
- A slow or missing microphone **never stalls the captions**: system audio is the clock and the
  missing mic samples are zero padded; in `only` mode the microphone becomes the clock instead.
- `mic_device` takes a name fragment (`--list` now prints loopback devices *and* microphones);
  leave it empty for the system default.
- `mic_gain` scales the microphone only, never the system audio.
- Limitation: with `capture_mode: "process"` (single-app capture) the microphone cannot be mixed
  in; the setting is ignored and logged, because process capture uses a different API.

### Subtitle files

Every run creates its own folder under `%APPDATA%\LANlisten\transcripts\`, named after the
start time (`2026-12-06_143012`):

| File | Contents |
|---|---|
| `transcript.txt` | `[HH:MM:SS] (lang) original` followed by the indented translation |
| `transcript.md` | the same as Markdown, ready to paste into notes or feed to an LLM |
| `live.html` | auto-refreshing full-text page (every 2 s) — open it in a browser to read along live |
| `subtitle.srt` | standard SubRip, timed to the speech — playable in any player |
| `subtitle.vtt` | the same cues as WebVTT |

For the live view, use tray → **实时全文（Markdown）**: it opens `live.html`, which reloads
itself every two seconds so the text grows while you listen and scrolls to the newest line.
The HTML shell exists because a browser does not render raw `.md` — it would just show source.

On quit, if anything was written, a dialog asks whether to keep or delete that folder.
Set `ask_keep_transcript` to `false` to keep everything silently. `save_transcript` is the
master switch: `false` stops every file above being written, not just the text ones.
`save_subtitle_file` turns `subtitle.srt` and `subtitle.vtt` off on their own. Where the
log fits in — it holds no subtitle text, and it is cleared and rotated separately — is in
[PRIVACY.md](PRIVACY.md).

### Measuring it

The app prints a per-sentence breakdown to the log — timings and status only; the words
themselves are deliberately left out:

```
[rec] …                     ASR 31ms
[mt ] …                     190ms
[e2e] 0.47s
```

## Building

```powershell
python -m PyInstaller --noconfirm LANlisten.spec
```

For a release build use `python scripts\build_release.py`. After PyInstaller it stages the CUDA 12 / cuDNN 9 runtime DLLs (17 files, about 1.95 GB, sourced from the build interpreter's `nvidia-*` wheels) into `dist\LANlisten\cuda\`, and refuses to finish if any required DLL is missing. The NVIDIA license texts are copied from `licenses\nvidia-cuda\` and `licenses\nvidia-cudnn\`. This is runtime infrastructure only; the default archive still contains no ASR model weights.

For a smaller portable archive, opt in with `python scripts\build_release.py --variant slim`; it produces `release\LANlisten-<version>-windows-x64-slim.zip`. Its `cuda\` directory contains only `cublas64_12.dll` and `cublasLt64_12.dll`; cuDNN, CUDA Runtime and NVRTC are not collected there. CTranslate2's own small `cudnn64_9.dll` loader remains under `_internal\ctranslate2\`. This variant has been exercised with real faster-whisper large-v3 CUDA float16 decoding. Other ASR engines, devices, model formats and quantizations are not covered; use the default full variant in those environments. Slim is portable-only and rejects `--installer`.

The spec uses `SPECPATH`, so it builds from wherever you cloned it. When invoking raw PyInstaller instead of the release script, two things bite:

1. `--noconfirm` deletes `dist\LANlisten` wholesale — move `models\` and `cuda\` out first if you
   already have them there.
2. PyInstaller does not pick up the CUDA DLLs that `ctranslate2` needs from `site-packages\nvidia\`.
   Copy them into `dist\LANlisten\cuda\` or the app dies with
   `Library cublas64_12.dll is not found or cannot be loaded`:

```powershell
$sp  = python -c "import site; print(site.getsitepackages()[0])"
$dst = "dist\LANlisten\cuda"
New-Item -ItemType Directory $dst -Force
Copy-Item "$sp\nvidia\cublas\bin\*.dll" $dst
Copy-Item "$sp\nvidia\cudnn\bin\*.dll" $dst
Copy-Item "$sp\nvidia\cuda_runtime\bin\*.dll" $dst
Copy-Item "$sp\nvidia\cuda_nvrtc\bin\*.dll" $dst
```

`install.iss` is the Inno Setup script for an installer. Note that the payload exceeds Inno's 4.2 GB
single-file limit, so it emits `setup.exe` plus `.bin` slices which must ship together.

## How it works

| Module | Role |
|---|---|
| `capture.py` | WASAPI loopback capture of the default output device |
| `pcapture.py` | per-process loopback via `ActivateAudioInterfaceAsync` (ctypes, no pywin32) |
| `vadseg.py` | energy gate + Silero VAD, emits partial and final segments |
| `asr.py` | faster-whisper wrapper (CUDA) |
| `asr_sherpa.py` | sherpa-onnx wrapper for the Japanese zipformer and SenseVoice |
| `asr_router.py` | picks an engine per language and falls back to Whisper on failure |
| `mt.py` | local Ollama client, optional cloud client, sentence-level scheduler |
| `overlay.py` | layered Win32 window (click-through, drag, resize, danmaku history) |
| `tray.py`, `panel.py` | tray menu and settings window |
| `LANlisten.py` | pipeline wiring and CLI |

The subtitle window is a `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST` window updated with
`UpdateLayeredWindow`, which is why it composites over fullscreen video without flicker and still
lets clicks pass through.

## Known limitations

- **Not word-level streaming** — the translation still arrives with the finalised sentence, so the
  original text appears as a draft within ~0.3 s but the translation shows up after the pause. A
  word-level AlignAtt-style decoder and incremental translation are the remaining pieces.
- **Korean goes to Whisper** — SenseVoice inserts spurious spaces between Korean syllables on short VAD-cut segments, so the router falls back to Whisper for `ko`.
- **Big download** — Whisper large-v3 alone is 2.9 GB and is nearly incompressible.
- **Windows only** — WASAPI and the Win32 layered window are the whole design.
- **Not load-tested** — has run for hours, but there is no long-run soak test in CI.

## Legal / disclaimer

This is a subtitle and translation tool. It ships no content, no links, no scrapers, and no DRM circumvention.

- You are responsible for what you point it at. Recording or transcribing copyrighted material may be restricted where you live; subtitles generated from a stream are for your own private viewing.
- Speech recognition and machine translation are statistical. Output can be wrong, incomplete, or inappropriate. Never rely on it for safety-critical, medical, legal or financial information.
- The optional cloud backend sends recognized text — plus up to four previous sentences, which `mt_send_context: false` stops — to whichever endpoint *you* configure. The default local backend sends nothing anywhere.
- Nothing here is designed to defeat copy protection or redistribute copyrighted works.

`mic_mode` can record the microphone alongside system audio, which means it can
capture other participants in a call — and, with `mix` or `only`, everyone
physically in the room. Whether you may do that depends on your jurisdiction
and, separately, on the terms of whatever you are capturing.

[PRIVACY.md](PRIVACY.md) sets out exactly what is captured, what is written to
disk, and what can leave the machine; [PRIVACY.zh-CN.md](PRIVACY.zh-CN.md) is the
same document in Chinese. Neither the transcript files nor the log are encrypted,
and the log holds no subtitle text, though it can still name a device, a model or
a port. Security reports go through [SECURITY.md](SECURITY.md).

Provided under the MIT license, without warranty of any kind.

## License

MIT — see [LICENSE](LICENSE).
