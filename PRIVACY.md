# Privacy

This tool listens to audio and writes down what it hears, so it needs a plain
statement of what happens to that audio. This page describes what the code
actually does; where a claim could rot, it is tied to the settings key or the
place in the code that enforces it.

Chinese version: [PRIVACY.zh-CN.md](PRIVACY.zh-CN.md). Vulnerabilities:
[SECURITY.md](SECURITY.md).

## What it listens to

`mic_mode` decides, and it is your setting:

| Value | Captures |
|---|---|
| `off` | System audio only — WASAPI loopback, i.e. whatever the machine is playing |
| `mix` | System audio and the microphone, mixed |
| `only` | The microphone only |

> **`mix` and `only` record everyone in the room, not just you.** A microphone
> cannot tell your voice from the voices around it, so turning it on captures
> people who are physically present and may have no idea it is live. Making sure
> they have agreed is your job — see *Consent*.

System-audio capture means the tool records calls, meetings, streams and videos
playing on the machine. It captures them whether or not the other participants
know. That is a legal question for you, not a code question — see *Consent*
below.

## Where the audio goes

Audio is processed **on this machine** and is never uploaded. Recognition runs
through a local ONNX model (`asr.py`, `asr_sherpa.py`); the audio buffers are
consumed by the recogniser and never written to disk as a recording. What lands
on disk is text. One folder per run, named after the start time:

```
%APPDATA%\LANlisten\transcripts\<startup time>\
    transcript.txt     one entry per finalised sentence, appended as it lands
    transcript.md      the same text as Markdown
    live.html          auto-refreshing page, reloads every 2 s
    subtitle.srt       SubRip, timed to the speech
    subtitle.vtt       the same cues as WebVTT
```

`save_transcript` is the master switch: set it to `false` and **all five files
stop being written**. Older builds only stopped `transcript.txt` and
`transcript.md`, while `subtitle.srt` and `subtitle.vtt` answered to a second
switch — so "off" did not mean off, and this page promised otherwise. That is
fixed. `save_subtitle_file` still turns the two subtitle files off on their own;
you no longer need two switches to write nothing.

The local subtitle library (`subtitle_library`, default `true`) imports each
finalised sentence into `%APPDATA%\LANlisten\library.sqlite3` (or
`subtitle_library_path`). It is a **second copy**, with timestamps, edit history
and optional speaker labels, not a replacement for the transcript folder. It
stores no audio. It writes only while `save_transcript` is also true;
`save_transcript = false` stops both the five files above and new library rows.
Turning `subtitle_library` off stops new rows but leaves an existing library
readable and editable. Delete a session in the library window to remove it from
the database, or close the app and delete the database file to remove the whole
library. Clearing `transcripts\` does not clear this database.

`ask_keep_transcript` controls whether you are asked, on exit, to keep or delete
the folder for that run. These ordinary files and the subtitle library are in
your user profile — they are not encrypted, and anything that can read your
profile can read them.

## Logs

The packaged build has no console, so `stdout` and `stderr` are redirected to a
single file:

```
%APPDATA%\LANlisten\LANlisten.log
```

It is the first place to look when something goes wrong, which is exactly why it
matters what goes into it. (Run from source, the same lines go to the console
instead.)

**It no longer contains subtitle text.** Older builds wrote every recognised
sentence and its translation into the log, which quietly put the transcript back
on disk after you had turned the transcript files off. A log line now records
only that a sentence ended, how long each stage took, and the resulting status —
never the words. What the log *can* still contain: audio device names, model
names, port numbers, file paths and Python tracebacks.

**It does not grow without bound.** At startup, if the file is larger than 5 MB,
it is renamed to `LANlisten.log.1` — overwriting any previous `.1` — and a fresh
log is started. Two files, bounded, is the whole retention policy. The limit is a
fixed constant, not a setting you can raise.

**You can clear it.** Tray → **清空日志** (Clear log) empties the file while the
app runs; `clear_log_on_exit` (default `false`) empties it on exit instead.

The log is **separate from the subtitle files**. Deleting `transcripts\` does not
delete the log, and deleting the log does not touch `transcripts\`. If you are
cleaning up before handing the machine to someone else, do both.

## What can leave the machine

For recognised speech, exactly one thing can leave the machine, and only if you
turn it on: **text**, and only while the
cloud translation backend is active — `mt_backend` set to `"cloud"` *and*
credentials configured. The request body is built in `mt.py::_payload` and
contains:

- the sentence being translated,
- the source and target language codes,
- up to **four previous sentences**, each as its source text plus the
  translation that was shown for it,
- the model name and the system prompt.

No audio, no file paths, no hostname, no account identifiers beyond the API key
you configured.

That trailing context is what keeps a name, a term or a tone of voice consistent
from one line to the next — and it is also why an earlier sentence leaves the
machine again when a later one is translated. `mt_send_context` (default `true`)
governs it: set it to `false` and each request carries the current sentence only,
with no history attached. Four pairs is a fixed cap, not a window that grows with
the session; nothing older than those four sentences is ever sent.

Nothing leaves by default. `mt_backend` defaults to `"local"`, which talks to
`ollama_base` — `http://127.0.0.1:11434`, loopback. To send text anywhere you
have to do two things yourself: set `cloud_base` to a URL, and put an API key in
the environment variable named by `cloud_token_env` (default
`LANLISTEN_API_KEY`).

`cloud_base` ships **empty**. The Anthropic and OpenRouter URLs you may have
seen are commented examples in `config.py`, not defaults — nothing is contacted
until you fill the field in. `mt_fallback_cloud` is enabled by default, but the
fallback is skipped automatically when no credentials are present, so an
unconfigured install stays local.

The key is read by `mt.py::load_token`, which checks the environment variable
first and then `~/.lanlisten/credentials` for a `token: ...` line. Both are your
own files and neither is created by this project — if you write that file,
remember it holds a live credential.

Model setup is the other outbound path, and it is manual too:

- `download_models.py` fetches model files from `huggingface.co` and
  `github.com/k2-fsa/sherpa-onnx/releases`. It runs only when you run it.
- The tray/panel **硬件与模型…** wizard scans the hardware and local files
  without downloading. Clicking **补齐缺失模型并应用** sends the selected
  Ollama tag to your loopback Ollama service for a pull (Ollama fetches the
  weights), and fetches missing ASR files from Hugging Face or GitHub releases.
  It sends model identifiers, not audio or subtitles, and never starts or stops
  Ollama. Speaker-label models are not downloaded or bundled by this wizard.
- Nothing else. There is no telemetry, no analytics SDK, no crash reporter, and
  no update check — `grep` for a metrics endpoint and you will not find one.

## The subtitle page

`obs.py` serves the overlay at `http://127.0.0.1:8765/` and binds to
`127.0.0.1` (`ObsServer.__init__`, `host: str = "127.0.0.1"`), so it is
reachable from this machine only and not from your network. Three other things
keep it from being a hole in the machine it runs on:

- **A token on every read.** A token is generated on first run and kept in
  `settings.json`; later starts reuse it, so the address you pasted into OBS
  keeps working after a restart. The full address —
  `http://127.0.0.1:8765/?token=…&show=partial&lang=both` — comes from the tray
  (**Copy OBS source URL**). The startup log only shows it with the token masked as
  `token=***`; if both clipboard paths fail, the address is shown in a dialog
  instead of being written to the log. A request
  to `/state` or `/events` with no token, or the wrong one, gets `403`.
- **No wildcard CORS.** `Access-Control-Allow-Origin: *` is gone, so a page open
  in your browser cannot read the live subtitles cross-origin.
- **A Host header check.** Only `127.0.0.1`, `localhost` and `[::1]` are
  accepted, which blocks DNS rebinding — a hostile domain cannot resolve itself
  to loopback and read the subtitles through your browser.

The token travels in the URL and sits in `settings.json`, so the address is
about as sensitive as the subtitles themselves: anything that can read your
profile, or your OBS scene collection, can watch them while the app runs. It
keeps other local programs and stray web pages out; it is not encryption.

The server refuses any request whose `Host` header is not a loopback name, so there
is no supported way to put this page on another device: the overlay is meant to
stay on the machine that runs it.

## Consent

Recording other people's speech is regulated in many jurisdictions, and the
rules differ: some require all-party consent, some only one party's, some exempt
personal use, and platform terms (meetings, calls, streams) are a separate layer
on top. Because system-audio capture (`off` and `mix`) picks up other
participants on the call, and because `mix` and `only` additionally record
whoever is physically in the room, the responsibility to obtain whatever consent
applies lands on whoever runs the tool.

If you are recording a class, a meeting or a call, tell the people in it. In
many places a spoken announcement at the start is enough; in some it is not
enough on its own. This project takes no position beyond that — it cannot know
your jurisdiction or your situation.

## Data this repository does not contain

No recordings, no transcripts, no speaker names, and no evaluation samples from
real sessions are committed here. The streaming evaluation document
(`docs/streaming-eval.zh-CN.md`) is an architecture and latency analysis; it
quotes no stream content.
