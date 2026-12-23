"""Движок синтеза речи Piper TTS (строго CPU, ONNX)."""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from piper_tts import PiperVoice, SynthesisConfig

from config import PIPER_MODELS_DIR
from pronunciation import apply_pronunciation

PIPER_VOICES_JSON_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json"
PIPER_HF_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"


@dataclass
class PiperVoiceEntry:
    key: str
    name: str
    language_code: str
    language_name: str
    quality: str
    num_speakers: int
    sample_rate: int | None
    files: dict[str, Any]
    local_onnx: Path | None = None
    local_json: Path | None = None
    size_mb: float = 0.0

    @property
    def is_local(self) -> bool:
        return bool(self.local_onnx and self.local_onnx.exists())


def _split_text_chunks(text: str, max_chars: int = 1200) -> list[str]:
    """Разбивает длинный текст на абзацы/предложения для прогресс-бара и отмены."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
            continue
        sentences = re.split(r"(?<=[.!?…])\s+", para)
        cur = ""
        for s in sentences:
            if not s:
                continue
            if len(cur) + len(s) + 1 <= max_chars:
                cur = f"{cur} {s}".strip()
            else:
                if cur:
                    chunks.append(cur)
                cur = s
        if cur:
            chunks.append(cur)
    return chunks if chunks else [text.strip()]


class PiperEngine:
    def __init__(self) -> None:
        self.catalog_path = PIPER_MODELS_DIR / "voices.json"
        self.entries: dict[str, PiperVoiceEntry] = {}
        self.loaded_key: str | None = None
        self.loaded_path: Path | None = None
        self.voice: PiperVoice | None = None
        self.reload_catalog()

    def refresh_catalog_online(self) -> None:
        urllib.request.urlretrieve(PIPER_VOICES_JSON_URL, str(self.catalog_path))
        self.reload_catalog()

    def reload_catalog(self) -> None:
        self.entries = {}
        raw_catalog: dict[str, Any] = {}
        if self.catalog_path.exists():
            try:
                raw_catalog = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            except Exception:
                raw_catalog = {}

        local_onnx_files = {p.stem: p for p in PIPER_MODELS_DIR.glob("*.onnx")}

        for key, info in raw_catalog.items():
            lang = info.get("language", {}) or {}
            lang_code = lang.get("code") or key.split("-")[0]
            lang_name = lang.get("name_native") or lang.get("name_english") or lang_code
            files = info.get("files", {}) or {}
            total_bytes = 0
            for fpath, meta in files.items():
                if fpath.endswith(".onnx") or fpath.endswith(".onnx.json"):
                    total_bytes += int(meta.get("size_bytes", 0))
            local_onnx = local_onnx_files.pop(key, None)
            local_json = None
            if local_onnx:
                cand = Path(str(local_onnx) + ".json")
                if cand.exists():
                    local_json = cand
            self.entries[key] = PiperVoiceEntry(
                key=key,
                name=info.get("name") or key,
                language_code=lang_code,
                language_name=f"{lang_name} ({lang_code})",
                quality=info.get("quality") or "medium",
                num_speakers=int(info.get("num_speakers", 1)),
                sample_rate=None,
                files=files,
                local_onnx=local_onnx,
                local_json=local_json,
                size_mb=round(total_bytes / (1024 * 1024), 1),
            )

        # Add any custom local .onnx files not in voices.json
        for stem, onnx_path in local_onnx_files.items():
            cfg_path = Path(str(onnx_path) + ".json")
            lang_code = "custom"
            num_speakers = 1
            sr = None
            if cfg_path.exists():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    lang_code = (cfg.get("language", {}) or {}).get("code") or cfg.get(
                        "espeak", {}
                    ).get("voice", "custom")
                    num_speakers = int(cfg.get("num_speakers", 1))
                    sr = (cfg.get("audio", {}) or {}).get("sample_rate")
                except Exception:
                    pass
            self.entries[stem] = PiperVoiceEntry(
                key=stem,
                name=stem,
                language_code=str(lang_code),
                language_name=f"Локальная ({lang_code})",
                quality="local",
                num_speakers=num_speakers,
                sample_rate=sr,
                files={},
                local_onnx=onnx_path,
                local_json=cfg_path if cfg_path.exists() else None,
                size_mb=round(onnx_path.stat().st_size / (1024 * 1024), 1),
            )

    def get_languages(self) -> list[tuple[str, str]]:
        langs: dict[str, str] = {}
        for entry in self.entries.values():
            langs[entry.language_code] = entry.language_name
        # Put ru_RU and en_US first
        items = sorted(langs.items(), key=lambda x: (0 if x[0] == "ru_RU" else 1 if x[0].startswith("en_") else 2, x[1]))
        return items

    def get_voices_for_language(self, language_code: str | None = None, local_only: bool = False) -> list[PiperVoiceEntry]:
        out = []
        for entry in self.entries.values():
            if language_code and language_code != "__ALL__" and entry.language_code != language_code:
                continue
            if local_only and not entry.is_local:
                continue
            out.append(entry)
        out.sort(key=lambda e: (0 if e.is_local else 1, e.language_code, e.name, e.quality))
        return out

    def download_voice(
        self,
        key: str,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> PiperVoiceEntry:
        entry = self.entries.get(key)
        if not entry:
            raise KeyError(f"Модель Piper не найдена в каталоге: {key}")
        if not entry.files:
            raise ValueError(f"Для модели {key} нет URL для скачивания.")

        targets = [
            rel for rel in entry.files.keys() if rel.endswith(".onnx") or rel.endswith(".onnx.json")
        ]
        if not targets:
            raise ValueError(f"В каталоге нет файлов .onnx/.onnx.json для {key}.")

        total_size = sum(int(entry.files[r].get("size_bytes", 0)) for r in targets) or 1
        downloaded_total = 0

        for rel in targets:
            fname = os.path.basename(rel)
            dst = PIPER_MODELS_DIR / fname
            tmp = PIPER_MODELS_DIR / (fname + ".part")
            url = PIPER_HF_BASE_URL + urllib.parse.quote(rel, safe="/")
            if progress_cb:
                progress_cb(int(downloaded_total * 100 / total_size), f"Скачивание {fname}...")

            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded_total += len(chunk)
                    if progress_cb:
                        pct = min(99, int(downloaded_total * 100 / total_size))
                        progress_cb(pct, f"Скачивание {fname} ({downloaded_total / 1048576:.1f} МБ)...")
            tmp.replace(dst)

        if progress_cb:
            progress_cb(100, "Готово")
        self.reload_catalog()
        return self.entries[key]

    def import_local_onnx(self, onnx_path: str | Path) -> str:
        """Копирует внешний .onnx (и соседний .onnx.json) в models/piper/."""
        import shutil

        src = Path(onnx_path)
        if not src.exists():
            raise FileNotFoundError(str(src))
        dst = PIPER_MODELS_DIR / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        cfg_src = Path(str(src) + ".json")
        if cfg_src.exists():
            cfg_dst = Path(str(dst) + ".json")
            if cfg_src.resolve() != cfg_dst.resolve():
                shutil.copy2(cfg_src, cfg_dst)
        self.reload_catalog()
        return dst.stem

    def load(self, key: str) -> dict[str, Any]:
        entry = self.entries.get(key)
        if not entry or not entry.local_onnx or not entry.local_onnx.exists():
            raise FileNotFoundError(f"Модель Piper '{key}' не скачана. Сначала скачайте её.")
        if self.loaded_key == key and self.voice is not None:
            return self.get_model_info()

        cfg_path = entry.local_json if entry.local_json and entry.local_json.exists() else None
        self.voice = PiperVoice.load(
            model_path=str(entry.local_onnx),
            config_path=str(cfg_path) if cfg_path else None,
            use_cuda=False,
        )
        self.loaded_key = key
        self.loaded_path = entry.local_onnx
        return self.get_model_info()

    def get_model_info(self) -> dict[str, Any]:
        if self.voice is None:
            return {}
        cfg = self.voice.config
        speaker_map = dict(cfg.speaker_id_map or {})
        if not speaker_map and cfg.num_speakers > 1:
            speaker_map = {f"Спикер {i}": i for i in range(cfg.num_speakers)}
        elif not speaker_map:
            speaker_map = {"По умолчанию (0)": 0}
        return {
            "key": self.loaded_key,
            "sample_rate": int(cfg.sample_rate),
            "num_speakers": int(cfg.num_speakers),
            "speaker_id_map": speaker_map,
            "default_speaker_id": getattr(cfg, "default_speaker_id", None),
            "espeak_voice": getattr(cfg, "espeak_voice", ""),
            "piper_version": getattr(cfg, "piper_version", ""),
            "length_scale": float(getattr(cfg, "length_scale", 1.0) or 1.0),
            "noise_scale": float(getattr(cfg, "noise_scale", 0.667) or 0.667),
            "noise_w_scale": float(getattr(cfg, "noise_w_scale", 0.8) or 0.8),
        }

    def synthesize(
        self,
        text: str,
        model_key: str,
        speaker_id: int | None = None,
        length_scale: float = 1.0,
        noise_scale: float = 0.667,
        noise_w_scale: float = 0.8,
        sentence_silence: float = 0.2,
        volume: float = 1.0,
        normalize_audio: bool = True,
        use_dictionary: bool = True,
        progress_cb: Callable[[int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[np.ndarray, int]:
        if not text.strip():
            raise ValueError("Введите текст для озвучки.")
        if use_dictionary:
            text = apply_pronunciation(text, engine="piper", ssml_mode=False)
        self.load(model_key)
        assert self.voice is not None

        chunks = _split_text_chunks(text)
        sr = int(self.voice.config.sample_rate)

        # Pass speaker_id only when multi-speaker model
        eff_speaker = speaker_id if self.voice.config.num_speakers > 1 else None
        syn_cfg = SynthesisConfig(
            speaker_id=eff_speaker,
            length_scale=float(length_scale),
            noise_scale=float(noise_scale),
            noise_w_scale=float(noise_w_scale),
            normalize_audio=bool(normalize_audio),
            volume=float(volume),
            sentence_silence=float(sentence_silence),
        )

        audio_parts: list[np.ndarray] = []
        gap = (
            np.zeros(int(sr * max(0.0, sentence_silence)), dtype=np.float32)
            if sentence_silence > 0
            else None
        )

        for idx, chunk in enumerate(chunks):
            if cancel_check and cancel_check():
                raise RuntimeError("Синтез отменён пользователем.")
            if progress_cb:
                pct = int(idx * 100 / max(1, len(chunks)))
                progress_cb(pct, f"Piper: синтез части {idx + 1}/{len(chunks)}...")

            for audio_chunk in self.voice.synthesize(chunk, syn_config=syn_cfg):
                if cancel_check and cancel_check():
                    raise RuntimeError("Синтез отменён пользователем.")
                arr = np.asarray(audio_chunk.audio_float_array, dtype=np.float32)
                if arr.size > 0:
                    audio_parts.append(arr)
            if gap is not None and idx < len(chunks) - 1:
                audio_parts.append(gap)

        if not audio_parts:
            raise RuntimeError("Piper не вернул аудио-данные.")

        if progress_cb:
            progress_cb(100, "Piper: синтез завершён")
        return np.concatenate(audio_parts, axis=0), sr
