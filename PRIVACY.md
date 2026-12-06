# Privacy

This tool listens to audio and writes down what it hears, so it needs a plain
statement of what happens to that audio. This page describes what the code
actually does; where a claim could rot, it is tied to the place in the code that
enforces it.

## What it listens to

`mic_mode` decides, and it is your setting:

| Value | Captures |
|---|---|
| `off` | System audio only — WASAPI loopback, i.e. whatever the machine is playing |
| `mix` | System audio and the microphone, mixed |
| `only` | The microphone only |

System-audio capture means the tool records calls, meetings, streams and videos
playing on the machine. It captures them whether or not the other participants
know. That is a legal question for you, not a code question — see *Consent*
below.

## Where the audio goes

Audio is processed **on this machine** and is never uploaded. Recognition runs
through a local ONNX model (`asr.py`, `asr_sherpa.py`); the audio buffers are
consumed by the recogniser and never written to disk as a recording. What lands
on disk is text:

```
%APPDATA%\LANlisten\transcripts\<date>_<time>\transcript.txt
%APPDATA%\LANlisten\transcripts\<date>_<time>\subtitle.srt
%APPDATA%\LANlisten\transcripts\<date>_<time>\subtitle.vtt
```

`ask_keep_transcript` controls whether you are asked before those files are kept
on exit. Setting `save_transcript` to `false` stops them being written at all.
They are ordinary files in your user profile — they are not encrypted, and
anything that can read your profile can read them.

## What can leave the machine

Exactly one thing, and only if you turn it on: **recognised text**, when the
cloud translation backend is active. The request body is built in
`mt.py::_payload` and contains the model name, the system prompt, and the text
to translate — no audio, no file paths, no hostname, no account identifiers
beyond the API key you configured.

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

Two other outbound calls exist and both are manual:

- `download_models.py` fetches model files from `huggingface.co` and
  `github.com/k2-fsa/sherpa-onnx/releases`. It runs only when you run it.
- Nothing else. There is no telemetry, no analytics SDK, no crash reporter, and
  no update check — `grep` for a metrics endpoint and you will not find one.

## The subtitle page

`obs.py` serves the overlay at `http://127.0.0.1:8765/` and binds to
`127.0.0.1` by default (`ObsServer.__init__`, `host: str = "127.0.0.1"`), so it
is reachable from this machine only and not from your network. If you override
that host to put the overlay on another device, you are publishing your live
transcript to the LAN — treat that as a deliberate decision.

## Consent

Recording other people's speech is regulated in many jurisdictions, and the
rules differ: some require all-party consent, some only one party's, some exempt
personal use, and platform terms (meetings, calls, streams) are a separate layer
on top. Because `mic_mode = mix` or `off` captures audio from other
participants, the responsibility to obtain whatever consent applies lands on
whoever runs the tool.

If you are recording a class, a meeting or a call, tell the people in it. In
many places a spoken announcement at the start is enough; in some it is not
enough on its own. This project takes no position beyond that — it cannot know
your jurisdiction or your situation.

## Data this repository does not contain

No recordings, no transcripts, no speaker names, and no evaluation samples from
real sessions are committed here. The streaming evaluation document
(`docs/streaming-eval.zh-CN.md`) is an architecture and latency analysis; it
quotes no stream content.
