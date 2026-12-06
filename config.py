"""Paths and configuration for LANlisten.

All user data lives in %APPDATA%\\LANlisten; only the exe and models sit next to the executable.
"""
from __future__ import annotations

import json
import os
import sys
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
    "show_original": True,
    # Recognition
    "lang": "auto",
    "device": None,
    "models": [],
    "model_dir": "",
    "idle_clear_s": 7.0,
    # Translate whole sentences only: partials show the source text, saving tokens and keeping translations stable
    "translate_partial": False,
    # Write each sentence to %APPDATA%\LANlisten\transcripts\YYYY-MM-DD.txt
    "save_transcript": True,
    "save_subtitle_file": True,
    # Also write a .srt file (loadable in players)
    "save_srt": True,
    # End-of-speech silence threshold: lower = subtitles appear sooner, but sentences split more easily
    "silence_ms": 200,
    "capture_mode": "system",
    "target_process": "",
    "target_tree": True,
    "asr_engine": "auto",
    # Translation backend: "local" = Ollama on this machine (fast, offline),
    # "cloud" = any Anthropic-Messages-compatible endpoint you configure below.
    "mt_backend": "local",
    "ollama_base": "http://127.0.0.1:11434",
    "ollama_model": "qwen3.5:9b",
    # How long the model stays resident in VRAM; "24h" means never unload
    "ollama_keep_alive": "24h",
    # Must match the context length of the loaded Ollama instance, otherwise every sentence reloads the model (+5s)
    "ollama_num_ctx": 2048,
    # Max lines each for source/translation (1~12). Larger = long-text mode, smaller = single-line compact
    "max_lines": 2,
    # How many history subtitle lines to keep (0 = off). 1~8, older lines fade more
    "history_count": 3,
    # Ask "keep this transcript?" on exit
    "ask_keep_transcript": True,
    # Auto-start the ollama service when it isn't running
    "ollama_autostart": True,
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


def load() -> dict:
    cfg = dict(DEFAULTS)
    try:
        with open(config_path(), encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            for k in DEFAULTS:
                if k in raw:
                    cfg[k] = raw[k]
    except Exception:  # noqa: BLE001
        pass
    return cfg


def save(cfg: dict) -> None:
    try:
        p = config_path()
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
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
    return [
        app_dir(),
        app_dir() / "models-asr",
        data_dir() / "models-asr",
        app_dir() / "dist" / "LANlisten" / "models-asr",
    ]
