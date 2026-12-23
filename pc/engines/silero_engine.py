"""Движок синтеза речи Silero TTS (строго CPU, PyTorch Package)."""

from __future__ import annotations

import inspect
import os
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from config import SILERO_MODELS_DIR
from pronunciation import apply_pronunciation, expand_numbers_ru

SILERO_MODELS_YML_URL = "https://raw.githubusercontent.com/snakers4/silero-models/master/models.yml"

LANG_LABELS = {
    "ru": "Русский (ru)",
    "en": "Английский (en)",
    "de": "Немецкий (de)",
    "es": "Испанский (es)",
    "fr": "Французский (fr)",
    "ua": "Украинский (ua)",
    "cyrillic": "Кириллица (мульти)",
    "multi": "Мультиязычный (multi)",
    "uz": "Узбекский (uz)",
    "ba": "Башкирский (ba)",
    "tt": "Татарский (tt)",
    "xal": "Калмыцкий (xal)",
    "indic": "Индийские (indic)",
}


@dataclass
class SileroModelEntry:
    language: str
    model_name: str
    url: str
    sample_rates: list[int] = field(default_factory=lambda: [48000])
    example_text: str = ""
    local_path: Path | None = None
    size_mb: float = 0.0

    @property
    def is_local(self) -> bool:
        return bool(self.local_path and self.local_path.exists())

    @property
    def filename(self) -> str:
        return os.path.basename(self.url) if self.url else f"{self.model_name}.pt"


def _split_silero_chunks(text: str, max_chars: int = 750) -> list[str]:
    """Silero стабильно синтезирует блоки до ~800 символов без обрезания."""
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
            if len(s) > max_chars:
                if cur:
                    chunks.append(cur)
                    cur = ""
                # Split overly long sentence by commas / spaces
                parts = re.split(r"(?<=[,;:])\s+", s)
                sub = ""
                for p in parts:
                    if len(sub) + len(p) + 1 <= max_chars:
                        sub = f"{sub} {p}".strip()
                    else:
                        if sub:
                            chunks.append(sub)
                        if len(p) > max_chars:
                            for i in range(0, len(p), max_chars):
                                chunks.append(p[i : i + max_chars])
                            sub = ""
                        else:
                            sub = p
                if sub:
                    cur = sub
            elif len(cur) + len(s) + 1 <= max_chars:
                cur = f"{cur} {s}".strip()
            else:
                if cur:
                    chunks.append(cur)
                cur = s
        if cur:
            chunks.append(cur)
    return chunks if chunks else [text.strip()]


class SileroEngine:
    def __init__(self) -> None:
        self.catalog_path = SILERO_MODELS_DIR / "models.yml"
        self.entries: dict[tuple[str, str], SileroModelEntry] = {}
        self.loaded_key: tuple[str, str] | None = None
        self.model: Any = None
        self.apply_params: set[str] = set()
        self.reload_catalog()

    def refresh_catalog_online(self) -> None:
        urllib.request.urlretrieve(SILERO_MODELS_YML_URL, str(self.catalog_path))
        self.reload_catalog()

    def reload_catalog(self) -> None:
        self.entries = {}
        raw: dict[str, Any] = {}
        if self.catalog_path.exists():
            try:
                raw = yaml.safe_load(self.catalog_path.read_text(encoding="utf-8")) or {}
            except Exception:
                raw = {}

        local_files = {
            p.name: p
            for p in list(SILERO_MODELS_DIR.glob("*.pt")) + list(SILERO_MODELS_DIR.glob("*.jit"))
        }

        tts_models = raw.get("tts_models", {}) or {}
        for lang, models_dict in tts_models.items():
            if not isinstance(models_dict, dict):
                continue
            for mname, minfo in models_dict.items():
                if not isinstance(minfo, dict):
                    continue
                latest = minfo.get("latest", {}) or {}
                pkg = latest.get("package")
                if not pkg:
                    # Legacy jit-only entries without package url
                    continue
                sr = latest.get("sample_rate", [48000])
                if isinstance(sr, int):
                    sr_list = [sr]
                else:
                    sr_list = [int(x) for x in sr]
                fname = os.path.basename(pkg)
                local_path = local_files.pop(fname, None)
                size_mb = round(local_path.stat().st_size / 1048576, 1) if local_path else 0.0
                self.entries[(lang, mname)] = SileroModelEntry(
                    language=lang,
                    model_name=mname,
                    url=str(pkg),
                    sample_rates=sr_list,
                    example_text=str(latest.get("example", "") or ""),
                    local_path=local_path,
                    size_mb=size_mb,
                )

        # Register any custom local .pt/.jit files
        for fname, path in local_files.items():
            stem = path.stem
            self.entries[("custom", stem)] = SileroModelEntry(
                language="custom",
                model_name=stem,
                url="",
                sample_rates=[8000, 24000, 48000],
                example_text="",
                local_path=path,
                size_mb=round(path.stat().st_size / 1048576, 1),
            )

    def get_languages(self) -> list[tuple[str, str]]:
        langs = {lang for lang, _ in self.entries.keys()}
        order = ["ru", "en", "de", "es", "fr", "ua", "cyrillic", "multi", "custom"]

        def key_fn(l: str) -> tuple[int, str]:
            return (order.index(l) if l in order else 99, LANG_LABELS.get(l, l))

        return [(l, LANG_LABELS.get(l, l)) for l in sorted(langs, key=key_fn)]

    def get_models_for_language(self, language: str) -> list[SileroModelEntry]:
        items = [e for (l, _), e in self.entries.items() if l == language]
        # Prefer local first, then v5 newest, then v4, v3
        def sort_key(e: SileroModelEntry) -> tuple[int, int, str]:
            name = e.model_name
            gen = 0
            if name.startswith("v5"):
                gen = 0
            elif name.startswith("v4"):
                gen = 1
            elif name.startswith("v3") or "v3" in name:
                gen = 2
            else:
                gen = 3
            # Reverse lexicographical inside v5 so v5_6_ru beats v5_5_ru
            return (0 if e.is_local else 1, gen, name)

        items.sort(key=sort_key)
        return items

    def download_model(
        self,
        language: str,
        model_name: str,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> SileroModelEntry:
        entry = self.entries.get((language, model_name))
        if not entry:
            raise KeyError(f"Модель Silero не найдена: {language}/{model_name}")
        if not entry.url:
            raise ValueError(f"Для модели {model_name} нет URL для скачивания.")

        dst = SILERO_MODELS_DIR / entry.filename
        tmp = SILERO_MODELS_DIR / (entry.filename + ".part")
        if progress_cb:
            progress_cb(0, f"Скачивание {entry.filename}...")

        with urllib.request.urlopen(entry.url, timeout=90) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if progress_cb:
                    pct = min(99, int(done * 100 / total)) if total > 0 else 50
                    progress_cb(pct, f"Скачивание {entry.filename} ({done / 1048576:.1f} МБ)...")

        tmp.replace(dst)
        if progress_cb:
            progress_cb(100, "Готово")
        self.reload_catalog()
        return self.entries[(language, model_name)]

    def import_local_model(self, model_path: str | Path) -> tuple[str, str]:
        import shutil

        src = Path(model_path)
        if not src.exists():
            raise FileNotFoundError(str(src))
        dst = SILERO_MODELS_DIR / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        self.reload_catalog()
        for k, e in self.entries.items():
            if e.local_path and e.local_path.resolve() == dst.resolve():
                return k
        return ("custom", dst.stem)

    def load(self, language: str, model_name: str, cpu_threads: int = 4) -> dict[str, Any]:
        import torch

        torch.set_num_threads(max(1, int(cpu_threads)))
        entry = self.entries.get((language, model_name))
        if not entry or not entry.local_path or not entry.local_path.exists():
            raise FileNotFoundError(
                f"Модель Silero '{language}/{model_name}' не скачана. Сначала скачайте её."
            )

        if self.loaded_key == (language, model_name) and self.model is not None:
            return self.get_model_info()

        path = entry.local_path
        if path.suffix.lower() == ".jit":
            model = torch.jit.load(str(path), map_location="cpu")
        else:
            importer = torch.package.PackageImporter(str(path))
            model = importer.load_pickle("tts_models", "model")
            if hasattr(model, "to"):
                model.to(torch.device("cpu"))

        self.model = model
        self.loaded_key = (language, model_name)
        try:
            sig = inspect.signature(model.apply_tts)
            self.apply_params = set(sig.parameters.keys())
        except Exception:
            self.apply_params = {"text", "speaker", "sample_rate"}
        return self.get_model_info()

    def get_model_info(self) -> dict[str, Any]:
        if self.model is None or self.loaded_key is None:
            return {}
        entry = self.entries.get(self.loaded_key)
        speakers = list(getattr(self.model, "speakers", []) or [])
        # Filter out 'random' placeholder to the end if present
        if "random" in speakers:
            speakers = [s for s in speakers if s != "random"] + ["random"]
        return {
            "language": self.loaded_key[0],
            "model_name": self.loaded_key[1],
            "speakers": speakers,
            "sample_rates": entry.sample_rates if entry else [8000, 24000, 48000],
            "apply_params": sorted(self.apply_params),
            "supports_put_accent": "put_accent" in self.apply_params,
            "supports_put_yo": "put_yo" in self.apply_params,
            "supports_put_stress_homo": "put_stress_homo" in self.apply_params,
            "supports_put_yo_homo": "put_yo_homo" in self.apply_params,
            "supports_stress_single_vowel": "stress_single_vowel" in self.apply_params,
            "supports_intensity": "intensity" in self.apply_params,
            "supports_lang": "lang" in self.apply_params,
            "supports_ssml": "ssml_text" in self.apply_params,
            "example_text": entry.example_text if entry else "",
        }

    def synthesize(
        self,
        text: str,
        language: str,
        model_name: str,
        speaker: str | None = None,
        sample_rate: int = 48000,
        put_accent: bool = True,
        put_yo: bool = True,
        put_stress_homo: bool = True,
        put_yo_homo: bool = True,
        stress_single_vowel: bool = True,
        intensity: int = 3,
        ssml_mode: bool = False,
        ssml_wrap_auto: bool = False,
        ssml_rate: str = "medium",
        ssml_pitch: str = "medium",
        chunk_silence: float = 0.15,
        cpu_threads: int = 4,
        use_dictionary: bool = True,
        progress_cb: Callable[[int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[np.ndarray, int]:
        import torch

        if not text.strip():
            raise ValueError("Введите текст для озвучки.")

        if use_dictionary:
            text = apply_pronunciation(text, engine="silero", ssml_mode=ssml_mode)
        if language in ("ru", "cyrillic", "multi"):
            text = expand_numbers_ru(text, ssml_mode=ssml_mode)

        self.load(language, model_name, cpu_threads=cpu_threads)
        assert self.model is not None
        torch.set_num_threads(max(1, int(cpu_threads)))

        speakers = list(getattr(self.model, "speakers", []) or [])
        eff_speaker = speaker if (speaker and (not speakers or speaker in speakers)) else (speakers[0] if speakers else None)
        entry = self.entries.get((language, model_name))
        allowed_sr = entry.sample_rates if entry else [8000, 24000, 48000]
        eff_sr = int(sample_rate) if int(sample_rate) in allowed_sr else allowed_sr[-1]

        def build_kwargs(chunk_text: str, is_ssml: bool) -> dict[str, Any]:
            kw: dict[str, Any] = {}
            if is_ssml and "ssml_text" in self.apply_params:
                kw["ssml_text"] = chunk_text
            else:
                kw["text"] = chunk_text
            if eff_speaker and "speaker" in self.apply_params:
                kw["speaker"] = eff_speaker
            if "sample_rate" in self.apply_params:
                kw["sample_rate"] = eff_sr
            if not is_ssml:
                if "put_accent" in self.apply_params:
                    kw["put_accent"] = bool(put_accent)
                if "put_yo" in self.apply_params:
                    kw["put_yo"] = bool(put_yo)
                if "put_stress_homo" in self.apply_params:
                    kw["put_stress_homo"] = bool(put_stress_homo)
                if "put_yo_homo" in self.apply_params:
                    kw["put_yo_homo"] = bool(put_yo_homo)
                if "stress_single_vowel" in self.apply_params:
                    kw["stress_single_vowel"] = bool(stress_single_vowel)
                if "intensity" in self.apply_params:
                    kw["intensity"] = int(intensity)
            return kw

        stripped = text.strip()
        is_raw_ssml = ssml_mode and stripped.startswith("<speak")
        chunks = [stripped] if is_raw_ssml else _split_silero_chunks(stripped, max_chars=750)

        gap = (
            np.zeros(int(eff_sr * max(0.0, chunk_silence)), dtype=np.float32)
            if chunk_silence > 0
            else None
        )

        audio_parts: list[np.ndarray] = []
        with torch.inference_mode():
            for idx, chunk in enumerate(chunks):
                if cancel_check and cancel_check():
                    raise RuntimeError("Синтез отменён пользователем.")
                if progress_cb:
                    pct = int(idx * 100 / max(1, len(chunks)))
                    progress_cb(pct, f"Silero: синтез части {idx + 1}/{len(chunks)}...")

                use_ssml = False
                payload = chunk
                if is_raw_ssml:
                    use_ssml = True
                elif ssml_mode and ssml_wrap_auto and "ssml_text" in self.apply_params:
                    safe = (
                        chunk.replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;")
                    )
                    payload = (
                        f'<speak><prosody rate="{ssml_rate}" pitch="{ssml_pitch}">'
                        f"{safe}</prosody></speak>"
                    )
                    use_ssml = True
                elif ssml_mode and "<" in chunk and ">" in chunk and "ssml_text" in self.apply_params:
                    payload = chunk if chunk.lstrip().startswith("<speak") else f"<speak>{chunk}</speak>"
                    use_ssml = True

                if not is_raw_ssml and not re.search(r"[А-Яа-яЁёA-Za-z0-9]", payload):
                    continue

                try:
                    wav = self.model.apply_tts(**build_kwargs(payload, use_ssml))
                except ValueError:
                    # Skip untranscribable symbol/punctuation-only fragments gracefully
                    continue
                arr = wav.detach().cpu().numpy().astype(np.float32) if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
                if arr.size > 0:
                    audio_parts.append(arr)
                if gap is not None and idx < len(chunks) - 1:
                    audio_parts.append(gap)

        if not audio_parts:
            return np.zeros(int(eff_sr * 0.05), dtype=np.float32), eff_sr
        if progress_cb:
            progress_cb(100, "Silero: синтез завершён")
        return np.concatenate(audio_parts, axis=0), eff_sr
