# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: one-dir build, no console window, ASR weights excluded by default.

Set LANLISTEN_BUNDLE_MODELS=1 only when intentionally building a variant with
the approved SenseVoice files from models-asr. Other local weights (including
the ja-en model with unconfirmed redistribution terms, and Whisper) are never
collected. scripts/build_release.py sets this variable explicitly.
"""
import os
import sys

from PyInstaller.utils.hooks import (collect_data_files,
                                     collect_dynamic_libs,
                                     collect_submodules)

APP_DIR = os.path.abspath(SPECPATH)

datas = []
binaries = []
hiddenimports = [
    "soundcard",
    "pystray._win32",
    "_cffi_backend",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "sherpa_onnx",
    "httpx",
    "httpcore",
    "anyio",
    "h11",
    "numpy",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
    "tkinter",
    "tkinter.ttk",
    "tkinter.font",
    "tkinter.colorchooser",
]

datas += collect_data_files("faster_whisper")
datas += collect_data_files("ctranslate2")
# onnxruntime's datasets directory contains tiny example graphs for its tests,
# not inference models. Do not ship that package sample data in the app.
for _src, _dest in collect_data_files("onnxruntime"):
    _dest_parts = _dest.replace("\\", "/").lower().split("/")
    if "datasets" not in _dest_parts:
        datas.append((_src, _dest))
datas += collect_data_files("sherpa_onnx")

# ASR weights are opt-in and never downloaded by this build. The default
# portable app contains no models-asr payload, even on a checkout with local
# weights. An explicit opt-in is deliberately narrower than "bundle any
# weights": only SenseVoice's int8 graph and vocabulary are approved here.
# ja-en/ReazonSpeech is excluded (no confirmed redistribution licence), and
# Whisper weights are never read from models/. The lightweight Silero VAD
# runtime asset inside faster_whisper is a required dependency, not an ASR
# weight; it is collected above regardless of this switch.
_bundle_setting = os.environ.get("LANLISTEN_BUNDLE_MODELS", "0").strip().lower()
if _bundle_setting not in {"0", "1"}:
    raise SystemExit("LANLISTEN_BUNDLE_MODELS must be unset, '0' (default), or explicit opt-in '1'.")
if _bundle_setting == "1":
    _approved = {
        "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17": ("model.int8.onnx", "tokens.txt"),
    }
    for _model, _files in _approved.items():
        for _filename in _files:
            _src = os.path.join(APP_DIR, "models-asr", _model, _filename)
            if not os.path.isfile(_src):
                raise SystemExit(
                    "LANLISTEN_BUNDLE_MODELS=1 requires the approved SenseVoice files: "
                    + _src
                )
            # One-dir datas live in _internal/models-asr/<model>/; config.py
            # searches this location through sys._MEIPASS/app_dir.
            datas.append((_src, os.path.join("models-asr", _model)))
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("onnxruntime")
binaries += collect_dynamic_libs("sherpa_onnx")
hiddenimports += collect_submodules("soundcard")
hiddenimports += collect_submodules("sherpa_onnx")
binaries += collect_dynamic_libs("sherpa_onnx.lib")

a = Analysis(
    [os.path.join(APP_DIR, "LANlisten.py")],
    pathex=[APP_DIR],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "torch", "tensorflow", "matplotlib", "scipy", "pandas",
        "IPython", "jupyter", "pytest", "setuptools._distutils.tests",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LANlisten",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(APP_DIR, "assets", "LANlisten.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="LANlisten",
)
