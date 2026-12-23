# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(r"e:\Antigravity\Jarwis\tts_studio")

datas = []
datas += collect_data_files("pymorphy3_dicts_ru")
datas += collect_data_files("piper")
datas += collect_data_files("omegaconf")

hiddenimports = [
    "pymorphy3",
    "pymorphy3.analyzer",
    "pymorphy3_dicts_ru",
    "piper",
    "piper.voice",
    "sounddevice",
    "soundfile",
    "scipy",
    "omegaconf",
    "yaml",
    "docx",
    "pypdf",
    "striprtf",
    "vosk",
    "speech_recognition",
]
hiddenimports += collect_submodules("engines")
hiddenimports += collect_submodules("gui")

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "notebook",
        "pytest",
        "IPython",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TTS_Studio",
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
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="TTS_Studio",
)
