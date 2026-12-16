"""Paths and configuration for LANlisten.

All user data lives in %APPDATA%\\LANlisten; only the exe and models sit next to the executable.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

APP_NAME = "LANlisten"
MUTEX_NAME = "Local\\LANlisten_singleton_v1"

WHISPER_SNAP = "models--Systran--faster-whisper-large-v3"

DEFAULTS = {
    # Subtitle box position: fraction of the selected display's width/height; monitor -1 = primary
    "monitor": -1,
    "anchor_x": 0.5,
    "anchor_y": 0.915,
    "font_scale": 1.0,
    "bg_opacity": 0.58,
    "width_ratio": 0.80,
    # Height ceiling of the subtitle box as a fraction of the screen height (0.30~0.95)
    "max_height_ratio": 0.72,
    # What the overlay draws: "both" = source + translation, "orig" = source only,
    # "trans" = translation only. `show_original` mirrors it for older builds.
    "subtitle_mode": "both",
    # Legacy boolean; derived from subtitle_mode when loading and saving
    "show_original": True,
    # Recognition
    "lang": "auto",
    "device": None,
    "models": [],
    "model_dir": "",
    "idle_clear_s": 7.0,
    # Translate whole sentences only: partials show the source text, saving tokens and keeping translations stable
    "translate_partial": False,
    # Each run writes %APPDATA%\LANlisten\transcripts\<date>_<time>\ (see _session_dir)
    # 总开关：false 时 transcript.txt / .srt / .vtt / live.html 全部停止（见 PRIVACY.md）
    "save_transcript": True,
    # 单独关掉 srt/vtt；save_transcript 为 false 时它们本来也不写
    "save_subtitle_file": True,
    # 字幕目录保留天数：0 = 永久保留；大于 0 则启动时删掉更早的会话目录
    "transcript_keep_days": 0,
    # What goes into transcript.txt / subtitle.srt / live.html:
    # "auto" follows subtitle_mode (pick 仅原文 and the files hold only the source),
    # or force "both" / "orig" / "trans".
    "export_mode": "auto",
    # End-of-speech silence threshold: lower = subtitles appear sooner, but sentences split more easily
    "silence_ms": 200,
    # --- draft (partial) subtitle cadence -----------------------------------
    # How often the VAD looks at the buffer; 100 ms keeps the first draft snappy
    # without making the VAD itself the bottleneck (20 ms frames -> 5 frames/tick).
    "tick_ms": 100,
    # Minimum gap between two draft updates of the same sentence (seconds).
    # 0.30 s matches WhisperLiveKit / LiveCaptions defaults; raising it lowers ASR load.
    "partial_interval_s": 0.30,
    # A draft must contain at least this much *new* audio on top of `partial_interval_s`;
    # otherwise a pause would keep re-sending the same text (150 ms ≈ one mora of speech).
    "partial_min_growth_ms": 150,
    # --- hotword dictionary + post-ASR replacement ---------------------------
    # Extra rules live in %APPDATA%\LANlisten\hotwords.txt ("wrong=right" per line).
    "hotwords": [],
    "replace_rules": {},
    # Repair a misheard hotword (one or two characters) back to its canonical spelling.
    # >= this similarity; 0.72 keeps ordinary words untouched.
    "hotword_fuzzy": True,
    "hotword_fuzzy_sim": 0.70,
    # Drafts shorter than this many characters are dropped (counted after cleaning).
    # Keeps 1~2 character noise from flashing on screen; 4 works for ja/zh/ko.
    "min_partial_chars": 4,
    # --- text tidying (see norm.py) -------------------------------------------
    # Rewrite 三百二十五 / 三点五 / 百分之三十 as 325 / 3.5 / 30%. Conservative:
    # idioms (一流, 万一, 十分) and non-quantities are never touched.
    "normalize_numbers": True,
    # Japanese has no spaces and the local models return almost no punctuation:
    # add a trailing 。 and a comma after a leading conjunction (しかし、…).
    "ja_punctuate": True,
    # --- OBS clean subtitle source (see obs.py) ------------------------------
    # Serve a transparent, control-free page on the loopback interface so OBS can
    # use it as a browser source: http://127.0.0.1:8765/?show=partial&lang=both
    "obs_source": True,
    "obs_port": 8765,
    # OBS 浏览器的访问令牌：首次启动生成并写回，之后每次沿用；留空即重新生成
    "obs_token": "",
    # --- global hotkeys (see hotkey.py) --------------------------------------
    # spec -> action; actions: pause / mode / hist / clear / quit.
    # Empty = no hotkeys. A combo needs at least one of ctrl/alt/shift/win.
    "hotkeys": {
        "ctrl+alt+p": "pause",     # 暂停 / 继续监听
        "ctrl+alt+o": "mode",      # 原文+译文 → 仅原文 → 仅译文
        "ctrl+alt+h": "hist",      # 历史字幕开 / 关
        "ctrl+alt+c": "clear",     # 清掉当前字幕
        "ctrl+alt+q": "quit",      # 退出
    },
    "capture_mode": "system",
    "target_process": "",
    "target_tree": True,
    # --- microphone ---------------------------------------------------------
    # "off" = system sound only, "mix" = system sound + mic summed, "only" = mic only.
    # Mixing is soft-limited in capture._MixBus so a loud stream cannot clip your voice out.
    "target_langs": [],        # [] = 简体中文；["zh","ja"] = 同时显示两种译文
    "mic_mode": "off",
    # Name fragment or device id of the microphone; empty = system default
    "mic_device": "",
    # Microphone gain before mixing (1.0 = unity); raise it if your voice sits too low
    "mic_gain": 1.0,
    "asr_engine": "auto",
    "asr_max_engines": 2,      # 常驻 ASR 引擎上限，超出按 LRU 卸载（1~4）
    # Persisted by the hardware/model setup wizard.  Empty/0 values mean
    # "keep the built-in route" so existing installations keep their behaviour.
    "hardware_profile": "",
    "asr_strategy": "",
    "asr_model": "large-v3",
    "asr_model_dir": "",
    "asr_compute_type": "",
    "asr_cpu_threads": 0,
    # Streaming draft preview: "off" keeps whole-slice ASR; "whisper" reuses the
    # resident Whisper weights via LocalAgreement; "sherpa" uses a separate
    # sherpa-onnx streaming model directory configured below.
    "streaming_asr": "whisper",
    # 0 = automatic: 250 ms for small, 500 ms for medium/turbo, 750 ms for
    # large-v3.  Growing-buffer decodes every 250 ms cannot keep up with
    # large-v3 on the reference laptop GPU (measured RTF 1.32-1.44).
    "streaming_step_ms": 0,
    "sherpa_stream_model_dir": "",
    # Optional, best-effort speaker labels. Model files are never bundled here.
    "speaker_labels": True,
    "speaker_model_path": "",
    "speaker_models_dir": "",
    # Additional local searchable transcript copy. It writes only when both
    # this and save_transcript are true; the latter is the master switch.
    # Path blank = %APPDATA%\LANlisten\library.sqlite3; no audio is stored.
    "subtitle_library": True,
    "subtitle_library_path": "",
    # Translation backend: "local" = Ollama on this machine (fast, offline),
    # "cloud" = any Anthropic-Messages-compatible endpoint you configure below.
    "mt_backend": "local",
    "ollama_base": "http://127.0.0.1:11434",
    "ollama_model": "qwen3.5:9b",
    # How long the model stays resident in VRAM; "24h" means never unload
    "ollama_keep_alive": "24h",
    # ollama 上下文长度：0 = 不发送 num_ctx，沿用 Ollama 常驻实例的默认值（不触发重载）；
    # 填具体数字则强制该长度，与常驻实例不一致会让 Ollama 卸载并重载模型（实测 37~85 秒）
    "ollama_num_ctx": 0,
    # 是否把前面几句的原文+译文作为参考一起发给翻译模型：关闭后 prompt 更短，术语一致性略降
    "mt_send_context": True,
    # 用户术语表的路径；留空使用 %APPDATA%\LANlisten\terms.txt（设置面板可编辑）
    "glossary_file": "",
    # Max lines each for source/translation (1~12). Larger = long-text mode, smaller = single-line compact
    "max_lines": 2,
    # How many history subtitle lines to keep (0 = off). 1~8, older lines fade more
    "history_count": 3,
    # Ask "keep this transcript?" on exit
    "ask_keep_transcript": True,
    # 退出时清空 %APPDATA%\LANlisten\LANlisten.log（日志只有耗时统计，不含字幕正文）
    "clear_log_on_exit": False,
    # Auto-start the ollama service when it isn't running
    "ollama_autostart": True,
    # On exit, ask Ollama to drop the model from VRAM. The ollama service itself keeps
    # running, so the next launch only pays the model load, not the service start-up.
    "unload_model_on_exit": True,
    # On exit, wait this many seconds for the last sentences still being translated.
    # Whatever is left after that is written to the transcript without a translation.
    "exit_drain_s": 6.0,
    # Whether to fall back to cloud when local fails (skipped automatically without cloud credentials)
    "mt_fallback_cloud": True,
    # --- cloud backend (only used when mt_backend == "cloud") ---------------
    # Anthropic Messages API compatible URL, e.g.
    #   "https://api.anthropic.com/v1/messages"
    #   "https://openrouter.ai/api/v1/messages"
    "cloud_base": "",
    # Model names tried in order; first one wins when it answers.
    "cloud_models": [],
    # Environment variable holding the API key.
    "cloud_token_env": "LANLISTEN_API_KEY",
}

MODES = ("both", "orig", "trans")
EXPORT_MODES = ("auto", "both", "orig", "trans")


def app_dir() -> Path:
    """Directory containing the exe (or the source files)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def data_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    p = Path(base) / APP_NAME
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        return app_dir()
    return p


def config_path() -> Path:
    return data_dir() / "settings.json"


def log_path() -> Path:
    return data_dir() / "LANlisten.log"


def normalize_mode(mode, show_original=True) -> str:
    """Validate subtitle_mode, migrating the old `show_original` boolean when absent."""
    m = str(mode or "").strip().lower()
    if m in MODES:
        return m
    return "both" if show_original else "trans"


def normalize_export(mode) -> str:
    """Validate export_mode ("auto" = follow the display mode)."""
    m = str(mode or "").strip().lower()
    return m if m in EXPORT_MODES else "auto"


def resolve_export(cfg: dict) -> str:
    """Which parts of a sentence reach transcript.txt / subtitle.srt / live.html."""
    m = normalize_export(cfg.get("export_mode"))
    if m != "auto":
        return m
    sm = str(cfg.get("subtitle_mode") or "").strip().lower()
    if sm in MODES:
        return sm
    return "both" if cfg.get("show_original", True) else "trans"


def _backup_bad_config(exc: Exception) -> None:
    """复制一份解析失败的 settings.json，并在 stdout 说明原因。

    以前这里直接 ``return dict(DEFAULTS)``：用户手工改坏一个逗号，全部设置静默丢失，
    磁盘上也没有任何线索。备份放在同目录，用户能照着改回去。
    备份本身失败也不能影响启动，所以整段都吞异常。
    """
    note = ""
    try:
        p = config_path()
        if p.exists():
            base = f"{p.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}"
            dst = p.with_name(base)
            i = 1
            while dst.exists():  # 同一秒内连续失败两次：不要覆盖上一份备份
                dst = p.with_name(f"{base}-{i}")
                i += 1
            try:
                shutil.copy2(p, dst)
            except Exception:  # noqa: BLE001
                dst.write_bytes(p.read_bytes())
            note = f"，原文件已备份为 {dst}"
    except Exception:  # noqa: BLE001
        note = "，备份也失败了（请手工检查该文件）"
    try:
        print(f"[config] 设置文件无法解析（{type(exc).__name__}: {exc}），"
              f"本次改用默认设置{note}", flush=True)
    except Exception:  # noqa: BLE001
        pass


def load() -> dict:
    cfg = dict(DEFAULTS)
    raw: dict = {}
    try:
        with open(config_path(), encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"顶层不是 JSON 对象，而是 {type(data).__name__}")
        raw = data
        for k in DEFAULTS:
            if k in raw:
                cfg[k] = raw[k]
    except FileNotFoundError:
        pass  # 首次运行没有设置文件，属于正常情况
    except Exception as e:  # noqa: BLE001
        # 坏文件留证据，用户不至于以为自己没保存过
        _backup_bad_config(e)
    # Older settings only knew show_original: false meant "translation only".
    cfg["subtitle_mode"] = normalize_mode(raw.get("subtitle_mode"),
                                          raw.get("show_original", True))
    cfg["show_original"] = cfg["subtitle_mode"] in ("both", "orig")
    cfg["export_mode"] = normalize_export(raw.get("export_mode"))
    return cfg


def save(cfg: dict) -> None:
    try:
        data = dict(cfg)
        # Keep the legacy key in sync so an older exe and the JSON stay consistent
        data["show_original"] = data.get("subtitle_mode", "both") in ("both", "orig")
        data["export_mode"] = normalize_export(data.get("export_mode"))
        p = config_path()
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, p)
    except Exception:  # noqa: BLE001
        pass


def find_model_dir(cfg: dict | None = None) -> str | None:
    """Find the whisper model directory in priority order; returns the level containing model.bin."""
    cfg = cfg or {}
    cands: list[Path] = []
    if cfg.get("model_dir"):
        cands.append(Path(cfg["model_dir"]))
    cands += [
        data_dir() / "models" / WHISPER_SNAP,
        app_dir() / "models" / WHISPER_SNAP,
        app_dir() / "dist" / "LANlisten" / "models" / WHISPER_SNAP,
        app_dir() / WHISPER_SNAP,
    ]
    for c in cands:
        try:
            if (c / "model.bin").exists():
                return str(c)
            snap = c / "snapshots"
            if snap.is_dir():
                for s in sorted(p for p in snap.iterdir() if p.is_dir()):
                    if (s / "model.bin").exists():
                        return str(s)
        except Exception:  # noqa: BLE001
            continue
    return None


def model_search_dirs() -> list[Path]:
    """Directories searched for extra (sherpa) models."""
    dirs: list[Path] = [app_dir(), app_dir() / "models-asr", data_dir() / "models-asr"]
    # PyInstaller one-dir puts bundled datas under _internal\ (sys._MEIPASS points there);
    # without these the packaged exe never found the models shipped in _internal\models-asr.
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.insert(0, Path(meipass))
        dirs.insert(0, Path(meipass) / "models-asr")
    dirs.append(app_dir() / "_internal" / "models-asr")
    dirs.append(app_dir() / "dist" / "LANlisten" / "models-asr")
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out
