# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: one-dir build, no console window, models kept outside the exe."""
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
    "av",
    "httpx",
    "httpcore",
    "anyio",
    "h11",
    "numpy",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFont",
    "PIL.ImageGrab",
    "tkinter",
    "tkinter.ttk",
    "tkinter.font",
    "tkinter.colorchooser",
]

datas += collect_data_files("faster_whisper")
datas += collect_data_files("ctranslate2")
datas += collect_data_files("onnxruntime")
datas += collect_data_files("sherpa_onnx")

# sherpa multilingual models (~300 MB): ship onnx + tokens.txt only, skip bundled
# test_wavs and the redundant fp16/fp32 weights
_ASR = os.path.join(APP_DIR, "models-asr")
_keep = (".int8.onnx", "tokens.txt", "model.onnx")
for _root, _dirs, _files in os.walk(_ASR):
    for _f in _files:
        if not _f.endswith(_keep):
            continue
        if ".fp16." in _f or ".fp32." in _f:
            continue  # int8 only
        if _f == "model.onnx":
            continue  # sense-voice fp32 weights (894 MB) are unused; model.int8.onnx is enough
        _src = os.path.join(_root, _f)
        _rel = os.path.relpath(_root, APP_DIR)          # models-asr/<model dir>
        datas.append((_src, _rel))                       # destination is a directory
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
