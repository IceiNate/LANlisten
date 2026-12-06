# Security

LANlisten runs on your own machine and has no interest in your data. Audio is
captured locally, recognised by local models, and translated by a local Ollama
instance; the app creates no account, collects no telemetry, and performs no
update check. The only traffic it can produce is a cloud translation endpoint you
configure yourself, plus the model downloads you run by hand. What is captured,
what is written to disk and what can leave the machine is set out in
[PRIVACY.md](PRIVACY.md) (Chinese: [PRIVACY.zh-CN.md](PRIVACY.zh-CN.md)).

The attack surface is therefore local: a loopback HTTP server, the files written
into your profile, and the optional microphone.

## Reporting a vulnerability

Please report privately. Do not open a public issue for a security problem.

- **Preferred:** the **Security** tab of this repository → **Report a
  vulnerability** (GitHub private vulnerability reporting). The report stays
  between you and the maintainer.
- **If that is unavailable:** reach the repository owner through the private
  contact details on their GitHub profile.

There is no dedicated security email address, and none is published here. Do not
send a report to an address you found elsewhere claiming to belong to this
project.

A useful report includes:

- the LANlisten version or commit, and your Windows build;
- what you did, step by step;
- what happened, and what an attacker gains from it;
- a minimal reproduction — synthetic audio or text is enough.

Please do not attach real transcripts, recordings, or anything containing other
people's speech. This is a spare-time project: there is no bug bounty and no
formal response time, but reports are read and answered when there is something
to say.

## In scope

- **The OBS subtitle server** (`obs.py`) — port binding, the token check,
  the Host header allow-list, parameter and path handling.
- **Logs and subtitle files** — anything that lets another local user or process
  read them, or that writes transcript text somewhere you did not ask for.
- **Microphone capture** — any path where audio is captured while `mic_mode` is
  `off`, where the device used differs from the configured one, or where the
  setting is silently ignored.
- **Cloud translation** — data sent beyond the documented payload (the current
  sentence, language codes, up to four previous sentence pairs), or anything sent
  while `mt_backend` is `local`.
- **Credentials** — how the cloud API key is read, and whether it can end up in a
  log line, a transcript, or an error message.
- **The packaged build** — a `LANlisten.exe` that behaves differently from the
  source tree.

## Known boundaries

These are deliberate design choices, not vulnerabilities:

- **Local Ollama has no authentication.** `ollama_base` is `127.0.0.1:11434`, and
  anything that can reach loopback can use the model — that is Ollama's design.
  Keep it on loopback; do not expose it to the network.
- **The OBS token does not rotate by itself.** It is generated on first run and
  kept in `settings.json`, so an address already pasted into OBS keeps working
  across restarts. Treat it as a bearer credential: it travels in a URL over plain
  HTTP, it keeps other local programs and stray web pages out, and it is not
  encryption.
- **Logs contain no subtitle text but still contain context.** Sentence content
  is no longer written, but device names, model names, ports, file paths and
  tracebacks can identify your machine or hint at what you were doing. Read a log
  before pasting it into an issue.
- **Subtitle files are plain text.** `transcript.*`, `subtitle.*` and `live.html`
  are not encrypted; any process or account that can read your profile can read
  them.
- **Overriding the OBS host publishes the transcript.** Any host other than
  `127.0.0.1` puts the live subtitles on the network, over unencrypted HTTP.
- **The app is not a sandbox.** It runs with your user rights. Code already
  running as you can read its files, its memory and its traffic; the token and
  the loopback binding are not meant to stop that.

## Supported versions

Only the current code in this repository is supported. There are no signed
release binaries — a build you made yourself from source is what this page
describes.
