"""Конфигурация и постоянные настройки Local TTS Studio (Piper + Silero CPU)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

APP_NAME = "TTS Studio — Piper & Silero (CPU)"
APP_VERSION = "1.0.0"

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PIPER_MODELS_DIR = MODELS_DIR / "piper"
SILERO_MODELS_DIR = MODELS_DIR / "silero"
VOSK_MODELS_DIR = MODELS_DIR / "vosk"
OUTPUT_DIR = BASE_DIR / "output"
RECORDINGS_DIR = BASE_DIR / "recordings"
SETTINGS_PATH = BASE_DIR / "settings.json"

for _d in (PIPER_MODELS_DIR, SILERO_MODELS_DIR, VOSK_MODELS_DIR, OUTPUT_DIR, RECORDINGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_SETTINGS: dict[str, Any] = {
    "engine": "piper",  # "piper" | "silero"
    "output_dir": str(OUTPUT_DIR),
    "output_format": "wav",
    "bitrate": "192k",
    "wav_subtype": "PCM_16",
    "export_sample_rate": 0,  # 0 = keep model native SR
    "export_channels": 1,  # 1 = mono, 2 = stereo
    "normalize_output": False,
    "post_speed": 1.0,  # FFmpeg atempo (0.5 - 2.0)
    "post_pitch_semitones": 0.0,  # (-12 .. +12)
    "filename_prefix": "tts_output",
    "auto_open_folder": False,
    "input_device": None,  # device index or None (default)
    "output_device": None,  # device index or None (default)
    "stt_backend": "vosk",  # "vosk" | "google"
    "stt_language": "ru-RU",
    "mic_sample_rate": 16000,
    "mic_format": "wav",
    "piper": {
        "model_key": "ru_RU-irina-medium",
        "language": "ru_RU",
        "speaker_id": None,
        "length_scale": 1.0,
        "noise_scale": 0.667,
        "noise_w_scale": 0.8,
        "sentence_silence": 0.2,
        "volume": 1.0,
        "normalize_audio": True,
    },
    "silero": {
        "language": "ru",
        "model_name": "v5_6_ru",
        "speaker": "xenia",
        "sample_rate": 48000,
        "put_accent": True,
        "put_yo": True,
        "put_stress_homo": True,
        "put_yo_homo": True,
        "stress_single_vowel": True,
        "intensity": 3,
        "ssml_mode": False,
        "ssml_wrap_auto": False,
        "ssml_rate": "medium",  # x-slow, slow, medium, fast, x-fast or 50%..200%
        "ssml_pitch": "medium",  # x-low, low, medium, high, x-high
        "chunk_silence": 0.15,
        "cpu_threads": max(1, min(4, os.cpu_count() or 2)),
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_settings() -> dict[str, Any]:
    if SETTINGS_PATH.exists():
        try:
            with SETTINGS_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return _deep_merge(DEFAULT_SETTINGS, data)
        except Exception:
            pass
    return _deep_merge(DEFAULT_SETTINGS, {})


def save_settings(settings: dict[str, Any]) -> None:
    try:
        with SETTINGS_PATH.open("w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
