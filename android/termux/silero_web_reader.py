#!/usr/bin/env python3
"""
Автономная живая веб-читалка Silero v5_6_ru (Termux Android CPU / PC).
Синтезирует предложения прямо в ОЗУ (0 МБ аудиофайлов на диске) с караоке-подсветкой слов.
"""

from __future__ import annotations

import gc
import http.server
import html as html_mod
import io
import json
import os
import re
import socketserver
import sys
import threading
import wave
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "v5_6_ru.pt",
    BASE_DIR / "models" / "silero" / "v5_6_ru.pt",
    Path(r"e:\Antigravity\Jarwis\tts_studio\models\silero\v5_6_ru.pt"),
]
DICT_PATH = BASE_DIR / "dictionary.json"
STATE_PATH = BASE_DIR / "state.json"
LAST_BOOK_TXT = BASE_DIR / "last_book.txt"
HOST = os.environ.get("SILERO_HOST", "0.0.0.0")
PORT = int(os.environ.get("SILERO_PORT", "8080"))
DEFAULT_THREADS = 2 if Path("/data/data/com.termux").exists() or Path("/root/silero_venv").exists() else max(1, min(4, (os.cpu_count() or 2)))

_model_lock = threading.Lock()
_state_lock = threading.Lock()
_dl_lock = threading.Lock()
_model: Any = None
_model_path: Path | None = None
_current_lang: str = "ru"
_speakers: list[str] = ["xenia", "baya", "kseniya", "aidar", "eugene"]
_dl_state: dict[str, Any] = {"lang": "", "status": "idle", "progress": 0, "error": ""}
_morph: Any = None
_morph_checked = False
_RU_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")

LANG_MODELS: dict[str, dict[str, str]] = {
    "ru": {"label": "Русский", "file": "v5_6_ru.pt", "url": "https://models.silero.ai/models/tts/ru/v5_6_ru.pt"},
    "en": {"label": "Английский", "file": "v3_en.pt", "url": "https://models.silero.ai/models/tts/en/v3_en.pt"},
    "de": {"label": "Немецкий", "file": "v3_de.pt", "url": "https://models.silero.ai/models/tts/de/v3_de.pt"},
    "es": {"label": "Испанский", "file": "v3_es.pt", "url": "https://models.silero.ai/models/tts/es/v3_es.pt"},
    "fr": {"label": "Французский", "file": "v3_fr.pt", "url": "https://models.silero.ai/models/tts/fr/v3_fr.pt"},
    "ua": {"label": "Украинский", "file": "v4_ua.pt", "url": "https://models.silero.ai/models/tts/ua/v4_ua.pt"},
    "uz": {"label": "Узбекский", "file": "v4_uz.pt", "url": "https://models.silero.ai/models/tts/uz/v4_uz.pt"},
    "tt": {"label": "Татарский", "file": "v3_tt.pt", "url": "https://models.silero.ai/models/tts/tt/v3_tt.pt"},
    "xal": {"label": "Калмыцкий", "file": "v3_xal.pt", "url": "https://models.silero.ai/models/tts/xal/v3_xal.pt"},
}


def load_state() -> dict[str, Any]:
    with _state_lock:
        if not STATE_PATH.exists():
            return {"last_book": None, "bookmarks": {}, "settings": {}}
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("last_book", None)
                data.setdefault("bookmarks", {})
                data.setdefault("settings", {})
                return data
        except Exception:
            pass
        return {"last_book": None, "bookmarks": {}, "settings": {}}


def save_state(state: dict[str, Any]) -> None:
    with _state_lock:
        tmp = STATE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(STATE_PATH)


def record_last_book(book_type: str, name: str, path: str = "", cached_text: str | None = None) -> None:
    if cached_text is not None and len(cached_text.encode("utf-8", errors="ignore")) <= 10 * 1024 * 1024:
        try:
            tmp = LAST_BOOK_TXT.with_suffix(".tmp")
            tmp.write_text(cached_text, encoding="utf-8")
            tmp.replace(LAST_BOOK_TXT)
        except Exception:
            pass
    st = load_state()
    st["last_book"] = {"type": book_type, "name": name, "path": path}
    save_state(st)


def record_bookmark(key: str, pos: int) -> None:
    if not key or key == "welcome":
        return
    st = load_state()
    bms = st.get("bookmarks")
    if not isinstance(bms, dict):
        bms = {}
        st["bookmarks"] = bms
    bms[key] = max(0, int(pos))
    save_state(st)


def record_settings(updates: dict[str, Any]) -> None:
    allowed_keys = ("speaker", "sample_rate", "intensity", "pitch", "speed", "roleMode", "lang")
    st = load_state()
    cfg = st.get("settings")
    if not isinstance(cfg, dict):
        cfg = {}
        st["settings"] = cfg
    changed = False
    for k in allowed_keys:
        if k in updates and updates[k] is not None:
            cfg[k] = updates[k]
            changed = True
    if changed:
        save_state(st)

HOMOGRAPHS_LITE: dict[str, tuple[str, list[str]]] = {
    "замок": ("крепость / дверной", ["з+амок", "зам+ок"]),
    "замки": ("крепости / дверные", ["з+амки", "замк+и"]),
    "мука": ("страдание / пшеничная", ["м+ука", "мук+а"]),
    "стоит": ("цена / находиться", ["ст+оит", "сто+ит"]),
    "пропасть": ("обрыв / исчезнуть", ["пр+опасть", "проп+асть"]),
    "уже": ("узкий / наречие", ["+уже", "уж+е"]),
    "большой": ("великий / бОльший", ["больш+ой", "б+ольшой"]),
    "большая": ("великая / бОльшая", ["больш+ая", "б+ольшая"]),
    "глаза": ("мн.ч. глаз+а / ед.ч. гл+аза", ["глаз+а", "гл+аза"]),
    "руки": ("мн.ч. р+уки / ед.ч. рук+и", ["р+уки", "рук+и"]),
    "ноги": ("мн.ч. н+оги / ед.ч. ног+и", ["н+оги", "ног+и"]),
    "дома": ("мн.ч. дом+а / д+ома", ["дом+а", "д+ома"]),
    "воды": ("мн.ч. в+оды / ед.ч. вод+ы", ["в+оды", "вод+ы"]),
    "земли": ("мн.ч. з+емли / ед.ч. земл+и", ["з+емли", "земл+и"]),
    "стены": ("мн.ч. ст+ены / ед.ч. стен+ы", ["ст+ены", "стен+ы"]),
    "окна": ("мн.ч. +окна / ед.ч. окн+а", ["+окна", "окн+а"]),
    "лица": ("мн.ч. л+ица / ед.ч. лиц+а", ["л+ица", "лиц+а"]),
    "слова": ("мн.ч. слов+а / ед.ч. сл+ова", ["слов+а", "сл+ова"]),
    "дела": ("мн.ч. дел+а / ед.ч. д+ела", ["дел+а", "д+ела"]),
    "места": ("мн.ч. мест+а / ед.ч. м+еста", ["мест+а", "м+еста"]),
    "сердца": ("мн.ч. сердц+а / ед.ч. с+ердца", ["сердц+а", "с+ердца"]),
    "голоса": ("мн.ч. голос+а / ед.ч. г+олоса", ["голос+а", "г+олоса"]),
    "города": ("мн.ч. город+а / ед.ч. г+орода", ["город+а", "г+орода"]),
    "берега": ("мн.ч. берег+а / ед.ч. б+ерега", ["берег+а", "б+ерега"]),
    "стороны": ("мн.ч. ст+ороны / ед.ч. сторон+ы", ["ст+ороны", "сторон+ы"]),
    "тела": ("мн.ч. тел+а / ед.ч. т+ела", ["тел+а", "т+ела"]),
    "моря": ("мн.ч. мор+я / ед.ч. м+оря", ["мор+я", "м+оря"]),
    "поля": ("мн.ч. пол+я / ед.ч. п+оля", ["пол+я", "п+оля"]),
    "леса": ("мн.ч. лес+а / ед.ч. л+еса", ["лес+а", "л+еса"]),
    "вечера": ("мн.ч. вечер+а / ед.ч. в+ечера", ["вечер+а", "в+ечера"]),
    "небо": ("н+ебо / нёбо", ["н+ебо", "нёбо"]),
    "ведро": ("ведр+о / вёдро", ["ведр+о", "вёдро"]),
    "звонит": ("норма: звон+ит", ["звон+ит"]),
    "договор": ("норма: догов+ор", ["догов+ор"]),
    "торты": ("норма: т+орты", ["т+орты"]),
}

MISSING_YO_LITE: dict[str, str] = {
    "еще": "ещё", "пришел": "пришёл", "ушел": "ушёл", "нашел": "нашёл",
    "пошел": "пошёл", "шел": "шёл", "прошел": "прошёл", "подошел": "подошёл",
    "перешел": "перешёл", "пойдем": "пойдём", "идем": "идём", "ждем": "ждём",
    "живет": "живёт", "зовет": "зовёт", "берет": "берёт", "дает": "даёт",
    "слезы": "слёзы", "слез": "слёз", "звезды": "звёзды", "звезд": "звёзд",
    "черный": "чёрный", "черная": "чёрная", "черное": "чёрное", "черные": "чёрные",
    "темный": "тёмный", "темная": "тёмная", "темное": "тёмное", "темные": "тёмные",
    "теплый": "тёплый", "теплая": "тёплая", "желтый": "жёлтый", "зеленый": "зелёный",
    "мертвый": "мёртвый", "легкий": "лёгкий", "тяжелый": "тяжёлый", "веселый": "весёлый",
    "далекий": "далёкий", "вперед": "вперёд", "черт": "чёрт", "перечел": "перечёл",
    "прочел": "прочёл", "расчет": "расчёт", "прием": "приём", "подъем": "подъём",
    "объем": "объём", "веревка": "верёвка", "тепел": "тёпел",
}


def get_morph() -> Any:
    global _morph, _morph_checked
    if _morph_checked:
        return _morph
    _morph_checked = True
    try:
        import pymorphy3
        _morph = pymorphy3.MorphAnalyzer()
    except Exception:
        _morph = None
    return _morph


def _transfer_stress(stressed: str, target_form: str) -> str | None:
    if "+" not in stressed:
        return target_form
    idx = stressed.find("+")
    clean = stressed.replace("+", "")
    if idx >= len(clean):
        return None
    v = clean[idx].lower()
    if v not in _RU_VOWELS:
        return None
    if idx < len(target_form) and target_form[idx].lower() == v:
        return target_form[:idx] + "+" + target_form[idx:]
    if idx > 0 and target_form[:idx].lower() == clean[:idx].lower():
        for i in range(idx, len(target_form)):
            if target_form[i].lower() in _RU_VOWELS:
                return target_form[:i] + "+" + target_form[i:]
    return None


def generate_inflections_lite(src: str, dst: str) -> dict[str, str]:
    src, dst = src.strip(), dst.strip()
    out: dict[str, str] = {src: dst}
    if not re.match(r"^[А-Яа-яЁё\-]+$", src) or dst.replace("+", "").lower() != src.lower() or dst.count("+") != 1:
        return out
    morph = get_morph()
    if morph is None:
        return out
    parses = morph.parse(src)
    if not parses:
        return out
    low = src.lower()
    want_g = "femn" if low.endswith(("а", "я")) and low not in ("илья", "никита", "дядя", "папа", "мужчина") else ("masc" if not low.endswith(("а", "я", "о", "е", "и", "у", "ю", "ы", "э", "ь")) else None)
    best = max(parses, key=lambda p: (1 if p.tag.POS == "NOUN" else 0, 1 if (want_g is None or want_g in p.tag) else 0, float(p.score)))
    seen = {low}
    for item in best.lexeme:
        if len(out) >= 20:
            break
        w = item.word
        if not w or w.lower() in seen or (best.tag.POS and item.tag.POS != best.tag.POS):
            continue
        cased = w.upper() if src.isupper() else (w[0].upper() + w[1:] if src[0].isupper() else w.lower())
        sf = _transfer_stress(dst, cased)
        if sf:
            seen.add(w.lower())
            out[cased] = sf
    return out


def audit_page_text(text: str) -> list[dict[str, Any]]:
    known = {k.lower() for k in load_dict().keys()}
    morph = get_morph()
    found: dict[str, dict[str, Any]] = {}
    for m in re.finditer(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\-']*[A-Za-zА-Яа-яЁё]|[A-Za-zА-Яа-яЁё]{2,}", text):
        raw = m.group(0)
        low = raw.lower()
        if len(raw) < 2 or low in known:
            continue
        if "+" in text[max(0, m.start() - 1) : m.end()]:
            continue
        if low in found:
            found[low]["count"] += 1
            continue
        if low in MISSING_YO_LITE:
            rep = MISSING_YO_LITE[low]
            if raw[0].isupper():
                rep = rep[0].upper() + rep[1:]
            found[low] = {"word": raw, "kind": "ё", "suggestion": rep, "candidates": [rep], "count": 1, "note": "Пропущена «ё»"}
        elif low in HOMOGRAPHS_LITE:
            note, cands = HOMOGRAPHS_LITE[low]
            found[low] = {"word": raw, "kind": "омограф", "suggestion": cands[0], "candidates": cands, "count": 1, "note": note}
        elif re.match(r"^[A-Za-z][A-Za-z0-9\-']*$", raw):
            found[low] = {"word": raw, "kind": "латиница", "suggestion": raw, "candidates": [raw], "count": 1, "note": "Нужна транскрипция"}
        elif morph is not None and re.match(r"^[А-Яа-яЁё\-]+$", raw) and sum(1 for c in raw if c in _RU_VOWELS) >= 2:
            ps = morph.parse(raw)
            if ps and not ps[0].is_known:
                found[low] = {"word": raw, "kind": "редкое", "suggestion": raw, "candidates": [raw], "count": 1, "note": "Поставьте + перед ударной гласной"}
    return sorted(found.values(), key=lambda x: (-x["count"], x["kind"], x["word"].lower()))[:80]


def get_lang_model_path(lang: str) -> Path:
    info = LANG_MODELS.get(lang) or LANG_MODELS["ru"]
    fname = info["file"]
    if lang == "ru":
        env_p = os.environ.get("SILERO_MODEL")
        if env_p and Path(env_p).exists():
            return Path(env_p)
        for p in MODEL_CANDIDATES:
            if p.exists():
                return p
    local = BASE_DIR / fname
    if local.exists():
        return local
    pc_alt = BASE_DIR / "models" / "silero" / fname
    if pc_alt.exists():
        return pc_alt
    return local


def is_lang_installed(lang: str) -> bool:
    p = get_lang_model_path(lang)
    return p.is_file() and p.stat().st_size > 1_000_000


def detect_language(text: str) -> str:
    sample = (text or "")[:6000].lower()
    if not sample.strip():
        return "ru"
    cyr = len(re.findall(r"[а-яёіїєґәөүҗңһ]", sample))
    lat = len(re.findall(r"[a-zäöüßñ¿¡áéíóúçœàèùâîôû]", sample))
    if cyr == 0 and lat == 0:
        return "ru"
    if cyr >= lat:
        ua_hits = len(re.findall(r"[іїєґ]", sample))
        tt_hits = len(re.findall(r"[әөүҗңһ]", sample))
        if ua_hits >= 3 and ua_hits >= tt_hits:
            return "ua"
        if tt_hits >= 3:
            return "tt"
        return "ru"
    # Latin language detection via diacritics + high-frequency stopwords
    words = re.findall(r"[a-zäöüßñáéíóúçœàèùâîôû']+", sample)
    wset_en = {"the", "and", "of", "to", "in", "is", "was", "that", "for", "with", "it", "he", "she", "you", "not"}
    wset_de = {"der", "die", "das", "und", "ist", "nicht", "ich", "ein", "eine", "zu", "mit", "von", "auf", "für", "sie"}
    wset_es = {"el", "la", "de", "que", "y", "en", "los", "las", "un", "una", "por", "para", "con", "no", "es", "su"}
    wset_fr = {"le", "la", "les", "de", "des", "et", "est", "un", "une", "pour", "pas", "dans", "que", "qui", "sur"}
    scores = {
        "en": sum(1 for w in words if w in wset_en) * 2,
        "de": sum(1 for w in words if w in wset_de) * 2 + len(re.findall(r"[äöüß]", sample)) * 3,
        "es": sum(1 for w in words if w in wset_es) * 2 + len(re.findall(r"[ñ¿¡]", sample)) * 4,
        "fr": sum(1 for w in words if w in wset_fr) * 2 + len(re.findall(r"[çœêàèùâîôû]", sample)) * 3,
    }
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] >= 4 else "en"


def get_langs_info() -> dict[str, Any]:
    items = []
    for code, meta in LANG_MODELS.items():
        items.append({
            "code": code,
            "label": meta["label"],
            "file": meta["file"],
            "url": meta["url"],
            "installed": is_lang_installed(code),
            "active": code == _current_lang,
        })
    with _dl_lock:
        dl = dict(_dl_state)
    return {"current": _current_lang, "langs": items, "download": dl}


def start_lang_download(lang: str) -> tuple[bool, str]:
    if lang not in LANG_MODELS:
        return False, f"Неизвестный язык: {lang}"
    if is_lang_installed(lang):
        return True, "Уже скачан"
    with _dl_lock:
        if _dl_state.get("status") == "downloading":
            return False, f"Уже скачивается {_dl_state.get('lang')}"
        _dl_state.update({"lang": lang, "status": "downloading", "progress": 0, "error": ""})

    def _worker() -> None:
        import urllib.request
        meta = LANG_MODELS[lang]
        dst = BASE_DIR / meta["file"]
        tmp = BASE_DIR / (meta["file"] + ".part")
        try:
            req = urllib.request.Request(meta["url"], headers={"User-Agent": "SileroReader/2.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                total = int(resp.headers.get("Content-Length") or "0")
                got = 0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        if total > 0:
                            pct = min(99, int(got * 100 / total))
                            with _dl_lock:
                                _dl_state["progress"] = pct
            tmp.replace(dst)
            with _dl_lock:
                _dl_state.update({"lang": lang, "status": "done", "progress": 100, "error": ""})
        except Exception as exc:
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            with _dl_lock:
                _dl_state.update({"lang": lang, "status": "error", "progress": 0, "error": str(exc)})

    threading.Thread(target=_worker, daemon=True).start()
    return True, "Скачивание запущено"


def find_model_path(lang: str | None = None) -> Path:
    use_lang = lang or _current_lang or "ru"
    p = get_lang_model_path(use_lang)
    if p.exists():
        return p
    if use_lang == "ru":
        raise FileNotFoundError(
            "Файл v5_6_ru.pt не найден. Положите его рядом со скриптом "
            f"({BASE_DIR / 'v5_6_ru.pt'}) или задайте SILERO_MODEL."
        )
    raise FileNotFoundError(f"Модель для языка '{use_lang}' ({p.name}) не установлена.")


def get_model(cpu_threads: int = DEFAULT_THREADS, lang: str | None = None) -> Any:
    global _model, _model_path, _speakers, _current_lang
    target_lang = lang if (lang and lang in LANG_MODELS) else _current_lang
    if _model is not None and target_lang == _current_lang:
        return _model
    with _model_lock:
        if _model is not None and target_lang == _current_lang:
            return _model
        # Unload previous model to free RAM on mobile devices
        if _model is not None and target_lang != _current_lang:
            _model = None
            gc.collect()
        torch.set_num_threads(max(1, int(cpu_threads)))
        path = find_model_path(target_lang)
        print(f"Загрузка Silero CPU [{target_lang}]: {path} (потоков: {cpu_threads})...", flush=True)
        imp = torch.package.PackageImporter(str(path))
        m = imp.load_pickle("tts_models", "model")
        if hasattr(m, "to"):
            m.to(torch.device("cpu"))
        _model = m
        _model_path = path
        _current_lang = target_lang
        _speakers = list(getattr(m, "speakers", []) or _speakers)
        print(f"Silero готов [{target_lang}]! Голоса: {_speakers}", flush=True)
        return _model


def load_dict() -> dict[str, str]:
    if not DICT_PATH.exists():
        starter = {"Силеро": "Сил+еро", "Аэлита": "Аэл+ита", "Twenty three": "Твенти три"}
        save_dict(starter)
        return starter
    try:
        d = json.loads(DICT_PATH.read_text(encoding="utf-8"))
        return {str(k).strip(): str(v).strip() for k, v in d.items() if str(k).strip()} if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_dict(d: dict[str, str]) -> None:
    ordered = dict(sorted(((k.strip(), v.strip()) for k, v in d.items() if k.strip() and v.strip()), key=lambda x: x[0].lower()))
    DICT_PATH.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_dict(text: str) -> str:
    d = load_dict()
    if not d:
        return text
    out = text
    for src, dst in sorted(d.items(), key=lambda kv: len(kv[0]), reverse=True):
        pat = re.compile(rf"(?<![А-Яа-яЁёA-Za-z0-9_]){re.escape(src)}(?![А-Яа-яЁёA-Za-z0-9_])", re.IGNORECASE)
        out = pat.sub(lambda _m, r=dst: r, out)
    return out


_RU_ONES_M = ["", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_RU_ONES_F = ["", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_RU_TEENS = ["десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать"]
_RU_TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
_RU_HUNDREDS = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]


def _plural_ru(n: int, forms: tuple[str, str, str]) -> str:
    n_abs = abs(n) % 100
    n1 = n_abs % 10
    if 11 <= n_abs <= 19:
        return forms[2]
    if 2 <= n1 <= 4:
        return forms[1]
    if n1 == 1:
        return forms[0]
    return forms[2]


def _triad_to_words(n: int, female: bool = False) -> list[str]:
    parts: list[str] = []
    h, rem = divmod(n, 100)
    if h:
        parts.append(_RU_HUNDREDS[h])
    if 10 <= rem <= 19:
        parts.append(_RU_TEENS[rem - 10])
    else:
        t, o = divmod(rem, 10)
        if t:
            parts.append(_RU_TENS[t])
        if o:
            parts.append((_RU_ONES_F if female else _RU_ONES_M)[o])
    return parts


def int_to_ru_words(n: int) -> str:
    if n == 0:
        return "ноль"
    words: list[str] = []
    if n < 0:
        words.append("минус")
        n = -n
    if n >= 1_000_000_000_000:
        return " ".join(_RU_ONES_M[int(ch)] if ch != "0" else "ноль" for ch in str(n))
    scales = [
        (1_000_000_000, False, ("миллиард", "миллиарда", "миллиардов")),
        (1_000_000, False, ("миллион", "миллиона", "миллионов")),
        (1_000, True, ("тысяча", "тысячи", "тысяч")),
        (1, False, None),
    ]
    for divisor, fem, forms in scales:
        val, n = divmod(n, divisor)
        if val:
            words.extend(_triad_to_words(val, female=fem))
            if forms:
                words.append(_plural_ru(val, forms))
    return " ".join(words)


def expand_numbers_ru(text: str) -> str:
    """Переводит арабские цифры, десятичные дроби, проценты и № в русские слова для Silero."""
    if not any(ch.isdigit() for ch in text):
        return text
    out = re.sub(r"№\s*", "номер ", text)
    # 50% -> пятьдесят процентов
    def _pct(m: re.Match[str]) -> str:
        num = int(m.group(1))
        return f"{int_to_ru_words(num)} {_plural_ru(num, ('процент', 'процента', 'процентов'))}"
    out = re.sub(r"(\d+)\s*%", _pct, out)
    # Decimal numbers: 3.5 or 3,5 -> три целых пять десятых
    def _dec(m: re.Match[str]) -> str:
        ip = int(m.group(1))
        fp_str = m.group(2)
        fp = int(fp_str)
        if len(fp_str) == 1:
            frac_unit = _plural_ru(fp, ("десятая", "десятых", "десятых"))
        elif len(fp_str) == 2:
            frac_unit = _plural_ru(fp, ("сотая", "сотых", "сотых"))
        else:
            frac_unit = ""
        int_word = _triad_to_words(ip % 1000, female=True)
        w_int = int_to_ru_words(ip)
        if ip % 10 == 1 and ip % 100 != 11:
            w_int = re.sub(r"\bодин$", "одна", w_int)
        elif ip % 10 == 2 and ip % 100 != 12:
            w_int = re.sub(r"\bдва$", "две", w_int)
        whole_unit = _plural_ru(ip, ("целая", "целых", "целых"))
        w_fp = int_to_ru_words(fp)
        if fp % 10 == 1 and fp % 100 != 11:
            w_fp = re.sub(r"\bодин$", "одна", w_fp)
        elif fp % 10 == 2 and fp % 100 != 12:
            w_fp = re.sub(r"\bдва$", "две", w_fp)
        return f"{w_int} {whole_unit} {w_fp} {frac_unit}".strip()
    out = re.sub(r"(\d+)[.,](\d+)", _dec, out)
    # Plain integers (including space-separated thousands like "10 000")
    out = re.sub(r"\b(\d{1,3}(?:[ \u00a0]\d{3})+)\b", lambda m: int_to_ru_words(int(re.sub(r"\D", "", m.group(1)))), out)
    out = re.sub(r"\d+", lambda m: int_to_ru_words(int(m.group(0))), out)
    return out


def synthesize_wav_bytes(
    text: str,
    speaker: str = "xenia",
    sample_rate: int = 24000,
    intensity: int = 3,
    pitch: str = "medium",
    put_accent: bool = True,
    put_yo: bool = True,
    put_stress_homo: bool = True,
    put_yo_homo: bool = True,
    stress_single_vowel: bool = True,
    cpu_threads: int = DEFAULT_THREADS,
) -> bytes:
    if _current_lang == "ru":
        cleaned = expand_numbers_ru(apply_dict(text.strip()))[:500]
    else:
        cleaned = text.strip()[:500]
    if not cleaned or not re.search(r"[А-Яа-яЁёІіЇїЄєҐґӘәӨөҮүҖҗҢңҺһA-Za-zÀ-ÖØ-öø-ÿ0-9]", cleaned):
        return b""

    model = get_model(cpu_threads)
    if speaker not in _speakers:
        speaker = _speakers[0]
    sr = int(sample_rate) if int(sample_rate) in (8000, 24000, 48000) else 24000
    use_ssml = pitch in ("x-low", "low", "high", "x-high")

    def _synth_one(chunk: str) -> bytes:
        chunk = chunk.strip()
        if not chunk or not re.search(r"[А-Яа-яЁёІіЇїЄєҐґӘәӨөҮүҖҗҢңҺһA-Za-zÀ-ÖØ-öø-ÿ0-9]", chunk):
            return b""
        too_long = False
        with _model_lock, torch.inference_mode():
            torch.set_num_threads(max(1, int(cpu_threads)))
            try:
                if use_ssml:
                    safe = chunk.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                    ssml = f'<speak><prosody pitch="{pitch}">{safe}</prosody></speak>'
                    wav = model.apply_tts(ssml_text=ssml, speaker=speaker, sample_rate=sr)
                elif _current_lang == "ru":
                    wav = model.apply_tts(
                        text=chunk,
                        speaker=speaker,
                        sample_rate=sr,
                        put_accent=bool(put_accent),
                        put_yo=bool(put_yo),
                        put_stress_homo=bool(put_stress_homo),
                        put_yo_homo=bool(put_yo_homo),
                        stress_single_vowel=bool(stress_single_vowel),
                        intensity=int(intensity),
                    )
                else:
                    try:
                        wav = model.apply_tts(
                            text=chunk,
                            speaker=speaker,
                            sample_rate=sr,
                            put_accent=bool(put_accent),
                            put_yo=bool(put_yo),
                        )
                    except TypeError:
                        wav = model.apply_tts(text=chunk, speaker=speaker, sample_rate=sr)
            except ValueError:
                return b""
            except Exception as exc:
                if "too long" in str(exc).lower() and len(chunk) > 25:
                    too_long = True
                else:
                    raise
        if too_long:
            mid = len(chunk) // 2
            split_at = max(chunk.rfind(" ", 0, mid), chunk.rfind(",", 0, mid))
            if split_at <= 0:
                split_at = chunk.find(" ", mid)
            if split_at > 0:
                return _synth_one(chunk[:split_at]) + _synth_one(chunk[split_at + 1 :])
            return b""
        arr = wav.detach().cpu().numpy().astype(np.float32) if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
        del wav
        pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        del arr
        return pcm16.tobytes()

    pcm_bytes = _synth_one(cleaned)
    if not pcm_bytes:
        return b""

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    result = buf.getvalue()
    if len(cleaned) > 120:
        gc.collect()
    return result


def _decode_smart(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1251", "windows-1251", "koi8-r", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _strip_html_stdlib(raw_html: str) -> str:
    s = re.sub(r"(?is)<(script|style|nav|footer|noscript)[^>]*>.*?</\1>", " ", raw_html)
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h[1-6]>|</li>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html_mod.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _parse_fb2_bytes(raw: bytes) -> str:
    root = ET.fromstring(raw)
    ns = lambda tag: tag.split("}", 1)[-1] if "}" in tag else tag
    paras: list[str] = []
    for body in root.iter():
        if ns(body.tag) == "body" and body.attrib.get("name", "") != "notes":
            for el in body.iter():
                if ns(el.tag) in ("p", "v", "subtitle", "text-author"):
                    t = "".join(el.itertext()).strip()
                    if t:
                        paras.append(t)
    return "\n\n".join(paras)


def _parse_epub_bytes(raw: bytes) -> str:
    chapters: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        names = zf.namelist()
        ordered: list[str] = []
        opf_files = [n for n in names if n.lower().endswith(".opf")]
        if opf_files:
            opf = opf_files[0]
            opf_dir = os.path.dirname(opf).replace("\\", "/")
            try:
                root = ET.fromstring(zf.read(opf))
                ns = lambda tag: tag.split("}", 1)[-1] if "}" in tag else tag
                manifest: dict[str, str] = {}
                spine: list[str] = []
                for el in root.iter():
                    t = ns(el.tag)
                    if t == "item":
                        iid, href = el.attrib.get("id"), el.attrib.get("href")
                        if iid and href:
                            full = f"{opf_dir}/{href}".lstrip("/") if opf_dir else href
                            manifest[iid] = full
                    elif t == "itemref":
                        ref = el.attrib.get("idref")
                        if ref:
                            spine.append(ref)
                ordered = [manifest[r] for r in spine if r in manifest and manifest[r] in names]
            except Exception:
                ordered = []
        if not ordered:
            ordered = sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
        for fn in ordered:
            if fn.lower().endswith((".xhtml", ".html", ".htm")):
                txt = _strip_html_stdlib(_decode_smart(zf.read(fn)))
                if txt:
                    chapters.append(txt)
    return "\n\n".join(chapters)


def _parse_docx_bytes(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        xml = zf.read("word/document.xml")
    root = ET.fromstring(xml)
    ns = lambda tag: tag.split("}", 1)[-1] if "}" in tag else tag
    paras: list[str] = []
    for el in root.iter():
        if ns(el.tag) == "p":
            txt = "".join(el.itertext()).strip()
            if txt:
                paras.append(txt)
    return "\n\n".join(paras)


def parse_uploaded_book(filename: str, raw: bytes) -> str:
    low = filename.lower()
    if low.endswith(".epub"):
        return _parse_epub_bytes(raw)
    if low.endswith(".docx"):
        return _parse_docx_bytes(raw)
    if low.endswith(".fb2"):
        return _parse_fb2_bytes(raw)
    if low.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            for ext in (".fb2", ".epub", ".docx", ".txt", ".md", ".html", ".htm", ".srt"):
                matches = [n for n in names if n.lower().endswith(ext)]
                if matches:
                    return parse_uploaded_book(matches[0], zf.read(matches[0]))
        raise ValueError("В архиве ZIP не найдено поддерживаемых книг (fb2/epub/docx/txt/html/srt).")
    if low.endswith((".html", ".htm")):
        return _strip_html_stdlib(_decode_smart(raw))
    if low.endswith(".srt"):
        lines = _decode_smart(raw).splitlines()
        out = [
            re.sub(r"<[^>]+>", "", ln).strip()
            for ln in lines
            if ln.strip() and not ln.strip().isdigit() and "-->" not in ln
        ]
        return "\n".join(x for x in out if x)
    return _decode_smart(raw)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<meta name="theme-color" content="#181e29">
<meta name="mobile-web-app-capable" content="yes">
<link rel="manifest" href="/manifest.json">
<link rel="icon" type="image/svg+xml" href="/icon.svg">
<title>Silero Live Reader</title>
<style>
:root{--bg:#0f131a;--card:#181e29;--border:#273246;--text:#e6ebf5;--muted:#8b99b0;--blue:#2563eb;--blueSoft:#1b3152;--green:#16a34a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,Segoe UI,sans-serif;display:flex;flex-direction:column;height:100dvh;overflow:hidden}
header{background:var(--card);border-bottom:1px solid var(--border);padding:8px 10px;flex-shrink:0}
.hrow{display:flex;align-items:center;gap:6px;overflow-x:auto;padding-bottom:2px}
.title{font-weight:700;font-size:15px;margin-right:auto;white-space:nowrap}
.badge{background:#132c22;color:#4ade80;border-radius:8px;padding:2px 8px;font-size:11px;font-weight:600;white-space:nowrap}
button,select,input[type=file]{background:#232c3b;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:13px;cursor:pointer;white-space:nowrap}
button.primary{background:var(--blue);border-color:#3b82f6;color:#fff;font-weight:600}
button.play{background:var(--green);border-color:#22c55e;color:#fff;font-weight:700;flex:1;padding:10px}
main{flex:1;overflow-y:auto;padding:14px 16px 40px;font-family:Georgia,serif;line-height:1.55;font-size:18px}
.sent{padding:3px 6px;border-radius:6px;cursor:pointer;display:inline;transition:background .15s}
.sent.active{background:var(--blueSoft);color:#fff}
.pbreak{display:block;height:12px}
.word.active{background:var(--blue);color:#fff;border-radius:4px;padding:0 2px;font-weight:700}
footer{background:var(--card);border-top:1px solid var(--border);padding:8px 10px;flex-shrink:0;display:flex;flex-direction:column;gap:6px}
.row{display:flex;align-items:center;gap:6px;flex-wrap:nowrap}
.muted{color:var(--muted);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
input[type=range]{flex:1;min-width:60px}
dialog{background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:12px;width:min(94vw,480px);padding:14px}
dialog::backdrop{background:rgba(0,0,0,.65)}
textarea,input[type=text]{width:100%;background:#0f131a;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:8px;font-size:14px}
.dlist{max-height:220px;overflow-y:auto;margin:8px 0;font-size:13px}
.ditem{display:flex;justify-content:space-between;align-items:center;padding:4px 0;border-bottom:1px solid #222b3a}
</style>
</head>
<body>
<header>
  <div class="hrow" style="margin-bottom:6px">
    <div class="title">Silero v5.6 Live Reader</div>
    <span class="badge" id="ramBadge">ОЗУ: 0 • 0 МБ</span>
    <button onclick="shutdownServer()" title="Остановить сервер Termux" style="padding:3px 8px;font-size:12px">⏻</button>
  </div>
  <div class="hrow">
    <button class="primary" onclick="openPhoneBooks()">Книги (Download)</button>
    <button onclick="document.getElementById('fileInput').click()">Файл...</button>
    <input id="fileInput" type="file" hidden onchange="handleFilePick(this)">
    <button onclick="openPaste()">Вставить</button>
    <button onclick="openAudit()">Ударения</button>
    <button onclick="openRoles()">Роли</button>
    <button onclick="openDict()">Словарь</button>
    <button id="btnLang" onclick="openLangDlg()">Язык: RU</button>
    <button onclick="changeFont(-2)">A−</button>
    <button onclick="changeFont(2)">A+</button>
    <select id="speakerSel" title="Голос" onchange="onVoiceSettingChanged('speaker')"></select>
    <select id="srSel" title="Частота дискретизации" onchange="onVoiceSettingChanged('sample_rate')">
      <option value="24000" selected>24 кГц (быстро)</option>
      <option value="48000">48 кГц (HD)</option>
      <option value="8000">8 кГц (эконом)</option>
    </select>
    <select id="intSel" title="Интенсивность" onchange="onVoiceSettingChanged('intensity')">
      <option value="1">Сила 1</option><option value="2">Сила 2</option>
      <option value="3" selected>Сила 3</option><option value="4">Сила 4</option><option value="5">Сила 5</option>
    </select>
    <select id="pitchSel" title="Тембр / высота тона (Silero SSML)" onchange="onVoiceTuningChanged()">
      <option value="x-low">Тон: оч. низкий</option>
      <option value="low">Тон: низкий</option>
      <option value="medium" selected>Тон: обычный</option>
      <option value="high">Тон: высокий</option>
      <option value="x-high">Тон: оч. высокий</option>
    </select>
    <select id="speedSel" title="Скорость чтения" onchange="onSpeedChanged()">
      <option value="0.7">0.7×</option>
      <option value="0.8">0.8×</option>
      <option value="0.9">0.9×</option>
      <option value="1.0" selected>1.0×</option>
      <option value="1.15">1.15×</option>
      <option value="1.3">1.3×</option>
      <option value="1.5">1.5×</option>
      <option value="1.75">1.75×</option>
      <option value="2.0">2.0×</option>
    </select>
  </div>
</header>

<main id="reader"></main>

<div class="hrow" style="background:var(--card);border-top:1px solid var(--border);padding:5px 10px;justify-content:center;flex-shrink:0">
  <button onclick="goPage(curPage-1)">◀ Стр.</button>
  <span id="pageLabel" class="muted" style="min-width:96px;text-align:center">Стр. 1 / 1</span>
  <button onclick="goPage(curPage+1)">Стр. ▶</button>
</div>

<footer>
  <div class="row">
    <input id="posRange" type="range" min="0" max="0" value="0" oninput="onRangePreview(this.value)" onchange="seekTo(+this.value)">
    <span id="posLabel" class="muted" style="min-width:60px;text-align:right">0 / 0</span>
  </div>
  <div class="row">
    <button onclick="prevSent()">⏮</button>
    <button class="play" id="btnPlay" onclick="togglePlay()">▶ Читать</button>
    <button onclick="openAssignRole()" title="Сменить роль текущего предложения">Роль</button>
    <button onclick="nextSent()">⏭</button>
    <button onclick="stopAll()">■</button>
  </div>
  <div class="row muted" id="status">Загрузка...</div>
</footer>

<dialog id="pasteDlg">
  <h3 style="margin:0 0 8px">Вставить текст</h3>
  <textarea id="pasteArea" rows="7" placeholder="Вставьте любой текст..."></textarea>
  <div class="row" style="margin-top:8px;justify-content:flex-end">
    <button onclick="document.getElementById('pasteDlg').close()">Отмена</button>
    <button class="primary" onclick="applyPaste()">Загрузить</button>
  </div>
</dialog>

<dialog id="booksDlg">
  <h3 style="margin:0 0 8px">Книги в папке Download</h3>
  <div class="dlist" id="bList" style="max-height:55vh"></div>
  <div class="row" style="justify-content:space-between;margin-top:8px">
    <button onclick="openPhoneBooks()">Обновить</button>
    <button onclick="document.getElementById('booksDlg').close()">Закрыть</button>
  </div>
</dialog>

<dialog id="auditDlg">
  <h3 style="margin:0 0 6px">Проверка ударений (текущая страница)</h3>
  <div class="muted" style="white-space:normal;margin-bottom:6px">Правь вариант (+ перед ударной гласной или ё) и нажми «Сохранить». Действует мгновенно!</div>
  <div class="dlist" id="aList" style="max-height:52vh"></div>
  <div class="row" style="justify-content:space-between;margin-top:8px">
    <label style="font-size:12px"><input id="aInflect" type="checkbox" checked> Авто-склонения</label>
    <div class="row">
      <button onclick="document.getElementById('auditDlg').close()">Закрыть</button>
      <button class="primary" onclick="saveAuditFixes()">Сохранить в словарь</button>
    </div>
  </div>
</dialog>

<dialog id="rolesDlg">
  <h3 style="margin:0 0 6px">Голоса по ролям (в реальном времени)</h3>
  <div class="row" style="margin-bottom:8px">
    <select id="roleMode" onchange="onRoleModeChanged()">
      <option value="off">Выкл (1 голос)</option>
      <option value="two">Автор + Диалог (2 голоса)</option>
      <option value="auto">По персонажам (авто)</option>
    </select>
    <button onclick="redetectRoles()">Переразбор</button>
  </div>
  <div class="row" style="margin-bottom:6px">
    <input id="newRoleName" type="text" placeholder="Новый персонаж (напр. Мара)">
    <button class="primary" onclick="addManualRole()">+ Добавить</button>
  </div>
  <div class="dlist" id="rList" style="max-height:44vh"></div>
  <div class="row" style="justify-content:flex-end;margin-top:8px">
    <button class="primary" onclick="document.getElementById('rolesDlg').close()">Готово</button>
  </div>
</dialog>

<dialog id="assignRoleDlg">
  <h3 style="margin:0 0 6px">Роль для текущего предложения</h3>
  <div id="assignPreview" class="muted" style="white-space:normal;margin-bottom:8px"></div>
  <div class="dlist" id="assignList" style="max-height:44vh"></div>
  <div class="row" style="justify-content:flex-end;margin-top:8px">
    <button onclick="document.getElementById('assignRoleDlg').close()">Отмена</button>
  </div>
</dialog>

<dialog id="langDlg">
  <h3 style="margin:0 0 6px">Языковые пакеты Silero</h3>
  <div id="langPrompt" class="muted" style="white-space:normal;margin-bottom:8px;color:#fbbf24"></div>
  <div id="langDlWrap" style="display:none;margin-bottom:8px">
    <div id="langDlLabel" style="font-size:12px;margin-bottom:4px">Скачивание...</div>
    <progress id="langDlBar" max="100" value="0" style="width:100%"></progress>
  </div>
  <div class="dlist" id="langList" style="max-height:46vh"></div>
  <div class="row" style="justify-content:flex-end;margin-top:8px">
    <button onclick="document.getElementById('langDlg').close()">Закрыть</button>
  </div>
</dialog>

<dialog id="dictDlg">
  <h3 style="margin:0 0 8px">Словарь ударений (+)</h3>
  <div class="row" style="margin-bottom:6px">
    <input id="dSrc" type="text" placeholder="Слово (напр. Аэлита)">
    <input id="dDst" type="text" placeholder="С + (напр. Аэл+ита)">
    <button class="primary" onclick="addDictRule()">+</button>
  </div>
  <label style="font-size:12px;display:block;margin-bottom:6px"><input id="dInflect" type="checkbox" checked> Авто-склонения (pymorphy3 если установлен)</label>
  <div class="dlist" id="dList"></div>
  <div class="row" style="justify-content:flex-end">
    <button onclick="document.getElementById('dictDlg').close()">Закрыть</button>
  </div>
</dialog>

<script>
const VOWELS = new Set('аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouyAEIOUY'.split(''));
const PAGE_SIZE = 60;
let sentences = [];
let bookKey = 'welcome';
let curIdx = 0;
let curPage = 0;
let playing = false;
let runGen = 0;
let audioEl = new Audio();
let cache = new Map(); // sentIdx -> Promise<{url, words}>
let fontSize = 18;
let wordTimer = null;
let roleMode = localStorage.getItem('roleMode') || 'off'; // off | two | auto
let roleCast = {}; // charName -> {speaker, intensity}
let roleOverrides = {}; // sentIdx -> manual charName
let availableSpeakers = ['xenia', 'baya', 'kseniya', 'aidar', 'eugene'];
let roleNamesFound = ['Автор'];
const SPEECH_VERBS_RE = /^(?:он[ао]?\s+|она\s+|и\s+)?(?:сказал[аи]?|ответил[аи]?|спросил[аи]?|произнес(?:ла|ли)?|произнёс|крикнул[аи]?|прошептал[аи]?|воскликнул[аи]?|добавил[аи]?|пробормотал[аи]?|усмехнул(?:ся|ась)|улыбнул(?:ся|ась)|пояснил[аи]?|заявил[аи]?|проговорил[аи]?|вздохнул[аи]?|буркнул[аи]?|попросил[аи]?|кивнул[аи]?|заметил[аи]?|отозвал(?:ся|ась))\s+([А-ЯЁ][а-яё\-]{1,20})/;
const STOP_ROLE = new Set(['Он','Она','Они','Оно','Мы','Вы','Я','Ты','Но','Да','Нет','Тихо','Громко','Вдруг','Снова','Тогда','Потом','И','А','В','На']);

function setStatus(s){ document.getElementById('status').textContent = s; }
function updateRam(){ document.getElementById('ramBadge').textContent = `ОЗУ: ${cache.size} • 0 МБ`; }
function changeFont(d){ fontSize = Math.max(13, Math.min(30, fontSize + d)); document.getElementById('reader').style.fontSize = fontSize + 'px'; }

function splitText(raw){
  const cleaned = raw.replace(/\r\n?/g,'\n').trim();
  if(!cleaned) return [];
  const paras = cleaned.split(/\n+/).map(p=>p.trim()).filter(Boolean);
  const out = [];
  const MAX_LEN = 170;

  function pushLong(text, pbreak, roleHint){
    const t = text.trim();
    if(!t || !/[А-Яа-яЁёA-Za-z0-9]/.test(t)) return;
    if(t.length <= MAX_LEN){
      out.push({text:t, pbreak:pbreak, roleHint:roleHint});
      return;
    }
    let cur = '';
    let first = pbreak;
    for(const piece of t.split(/(?<=[,;:])\s+/)){
      if(cur.length + piece.length + 1 <= MAX_LEN) cur = cur ? cur+' '+piece : piece;
      else {
        if(cur) out.push({text:cur, pbreak:first, roleHint:roleHint});
        if(piece.length > MAX_LEN){
          for(let i=0;i<piece.length;i+=MAX_LEN) out.push({text:piece.slice(i,i+MAX_LEN), pbreak:false, roleHint:roleHint});
          cur = '';
        } else cur = piece;
        first = false;
      }
    }
    if(cur) out.push({text:cur, pbreak:first, roleHint:roleHint});
  }

  paras.forEach((p, pi)=>{
    let first = (pi > 0);
    // Russian dialogue paragraph: split ONLY at real attribution dashes (", — сказал..." / "! — ответила...")
    if(/^[—–\-]\s+/.test(p)){
      const body = p.replace(/^[—–\-]\s+/, '').trim();
      const dashParts = body.split(/([,!?…]\s*[—–]\s+)(?=[а-яё])/);
      if(dashParts.length >= 3){
        // Reconstruct alternating speech / author parts
        let isSpeech = true;
        let curParaGroup = out.length;
        for(let d = 0; d < dashParts.length; d += 2){
          const segText = (dashParts[d] || '').replace(/^[,\s]+|[,\s]+$/g, '').trim();
          if(!segText) { isSpeech = !isSpeech; continue; }
          const subParts = segText.split(/(?<=[.!?…])\s+(?=[«"—–A-ZА-ЯЁ0-9])/);
          subParts.forEach(sp=>{
            pushLong(sp, first, isSpeech ? 'speech' : 'author');
            if(out.length > 0) out[out.length - 1].pg = curParaGroup;
            first = false;
          });
          isSpeech = !isSpeech;
        }
        return;
      }
      // Single dialogue line without author tail
      const subParts = body.split(/(?<=[.!?…])\s+(?=[«"—–A-ZА-ЯЁ0-9])/);
      const curParaGroup = out.length;
      subParts.forEach(sp=>{
        pushLong(sp, first, 'speech');
        if(out.length > 0) out[out.length - 1].pg = curParaGroup;
        first = false;
      });
      return;
    }
    const parts = p.split(/(?<=[.!?…])\s+(?=[«"—–A-ZА-ЯЁ0-9])/);
    for(const part of parts){
      pushLong(part, first, null);
      first = false;
    }
  });
  return out;
}

function totalPages(){ return Math.max(1, Math.ceil(sentences.length / PAGE_SIZE)); }

function renderPage(pageNum){
  curPage = Math.max(0, Math.min(totalPages() - 1, pageNum));
  const start = curPage * PAGE_SIZE;
  const end = Math.min(sentences.length, start + PAGE_SIZE);
  const r = document.getElementById('reader');
  r.innerHTML = '';
  const frag = document.createDocumentFragment();
  for(let i = start; i < end; i++){
    const s = sentences[i];
    if(s.pbreak && i > start){ const br = document.createElement('span'); br.className='pbreak'; frag.appendChild(br); }
    const sp = document.createElement('span');
    sp.className = 'sent';
    sp.id = 's_' + i;
    const roleTag = (roleMode !== 'off' && s.role && s.role !== 'Автор') ? `[${s.role}] ` : '';
    sp.textContent = roleTag + s.text + ' ';
    sp.onclick = ()=> seekTo(i, true);
    frag.appendChild(sp);
  }
  r.appendChild(frag);
  document.getElementById('pageLabel').textContent = `Стр. ${curPage+1} / ${totalPages()}`;
  r.scrollTop = 0;
}

function goPage(p){
  const target = Math.max(0, Math.min(totalPages() - 1, p));
  if(target === curPage) return;
  renderPage(target);
  const firstIdx = target * PAGE_SIZE;
  if(firstIdx < sentences.length) highlightSentence(firstIdx, false);
}

function assignRolesToSentences(){
  const found = new Set(['Автор', ...Object.keys(roleCast)]);
  let lastSpeaker = 'Диалог';
  sentences.forEach((s, i)=>{
    if(roleOverrides[i]){
      s.role = roleOverrides[i];
      found.add(s.role);
      return;
    }
    const t = s.text.trim();
    if(roleMode === 'off'){ s.role = 'Автор'; return; }

    // Explicit author attribution split from dialogue dash
    if(s.roleHint === 'author'){
      const mA = t.match(SPEECH_VERBS_RE);
      if(mA && !STOP_ROLE.has(mA[1])){
        lastSpeaker = mA[1];
        found.add(lastSpeaker);
        // Retroactively tag ALL preceding speech segments in the SAME paragraph!
        if(roleMode === 'auto' && s.pg !== undefined){
          for(let j = i - 1; j >= 0 && sentences[j].pg === s.pg; j--){
            if(sentences[j].roleHint === 'speech' && !roleOverrides[j]){
              sentences[j].role = lastSpeaker;
            }
          }
        }
      }
      s.role = 'Автор';
      found.add('Автор');
      return;
    }

    const isDash = (s.roleHint === 'speech') || /^[—–\-]\s+/.test(t);
    const hasQuote = /^«/.test(t) || t.includes('«');
    if(roleMode === 'two'){
      s.role = (isDash || (hasQuote && /[!?]/.test(t))) ? 'Диалог' : 'Автор';
      found.add(s.role);
      return;
    }
    // auto mode: detect attribution name
    const m = t.match(SPEECH_VERBS_RE);
    if(m && !STOP_ROLE.has(m[1])){
      lastSpeaker = m[1];
      found.add(lastSpeaker);
    }
    if(isDash){
      s.role = lastSpeaker;
      found.add(s.role);
    } else if(hasQuote && /[!?]/.test(t)){
      s.role = lastSpeaker;
      found.add(s.role);
    } else {
      s.role = 'Автор';
    }
  });
  roleNamesFound = Array.from(found);
  const fList = ['kseniya','baya','xenia'].filter(x=>availableSpeakers.includes(x));
  const mList = ['aidar','eugene'].filter(x=>availableSpeakers.includes(x));
  let fi = 0, mi = 0;
  roleNamesFound.forEach(name=>{
    if(roleCast[name]) return;
    if(name === 'Автор'){
      roleCast[name] = {speaker: availableSpeakers.includes('xenia') ? 'xenia' : availableSpeakers[0], intensity: 3};
    } else if(name === 'Диалог'){
      roleCast[name] = {speaker: mList[0] || availableSpeakers[0], intensity: 4};
    } else {
      const low = name.toLowerCase();
      const isF = /[ая]$/.test(low) && !['илья','никита','дядя','папа'].includes(low);
      const pool = isF ? (fList.length ? fList : availableSpeakers) : (mList.length ? mList : availableSpeakers);
      const sp = pool[(isF ? fi++ : mi++) % pool.length];
      roleCast[name] = {speaker: sp, intensity: 3};
    }
  });
}

function saveRoleCast(){
  try {
    localStorage.setItem('roleMode', roleMode);
    localStorage.setItem('roleCast_' + bookKey, JSON.stringify(roleCast));
    localStorage.setItem('roleOv_' + bookKey, JSON.stringify(roleOverrides));
  } catch(e){}
}

function loadRoleCast(){
  try {
    const raw = localStorage.getItem('roleCast_' + bookKey);
    roleCast = raw ? JSON.parse(raw) : {};
    const ov = localStorage.getItem('roleOv_' + bookKey);
    roleOverrides = ov ? JSON.parse(ov) : {};
  } catch(e){ roleCast = {}; roleOverrides = {}; }
}

function addManualRole(){
  const inp = document.getElementById('newRoleName');
  const name = inp.value.trim();
  if(!name) return;
  if(roleMode === 'off'){
    roleMode = 'auto';
    document.getElementById('roleMode').value = roleMode;
  }
  if(!roleCast[name]){
    roleCast[name] = {speaker: availableSpeakers[0] || 'xenia', intensity: 3};
  }
  if(!roleNamesFound.includes(name)) roleNamesFound.push(name);
  inp.value = '';
  saveRoleCast();
  renderRolesUI();
  setStatus(`Добавлен персонаж: ${name}`);
}

function openAssignRole(){
  if(!sentences.length) return;
  const s = sentences[curIdx];
  document.getElementById('assignPreview').textContent = `#${curIdx+1}: ${s.text.slice(0, 120)}`;
  const box = document.getElementById('assignList');
  box.innerHTML = '';
  const allRoles = Array.from(new Set(['Автор', 'Диалог', ...roleNamesFound, ...Object.keys(roleCast)]));
  allRoles.forEach(name=>{
    const row = document.createElement('div');
    row.className = 'ditem';
    const btn = document.createElement('button');
    const cv = roleCast[name];
    btn.style.cssText = 'width:100%;text-align:left';
    btn.textContent = `${name===s.role?'✓ ':''}${name}${cv ? ' ('+cv.speaker+')' : ''}`;
    btn.onclick = ()=>{
      if(roleMode === 'off') roleMode = 'auto';
      if(!roleCast[name]) roleCast[name] = {speaker: availableSpeakers[0] || 'xenia', intensity: 3};
      if(!roleNamesFound.includes(name)) roleNamesFound.push(name);
      roleOverrides[curIdx] = name;
      s.role = name;
      saveRoleCast();
      clearCache();
      renderPage(curPage);
      highlightSentence(curIdx, false);
      document.getElementById('assignRoleDlg').close();
      setStatus(`Назначена роль «${name}» для #${curIdx+1}`);
    };
    row.appendChild(btn);
    box.appendChild(row);
  });
  document.getElementById('assignRoleDlg').showModal();
}

function openRoles(){
  document.getElementById('roleMode').value = roleMode;
  renderRolesUI();
  document.getElementById('rolesDlg').showModal();
}

function onRoleModeChanged(){
  roleMode = document.getElementById('roleMode').value;
  assignRolesToSentences();
  saveRoleCast();
  saveVoiceSettings();
  clearCache();
  renderPage(curPage);
  highlightSentence(curIdx, false);
  renderRolesUI();
  setStatus(`Режим ролей: ${roleMode} (${roleNamesFound.length} ролей).`);
}

function redetectRoles(){
  roleCast = {};
  assignRolesToSentences();
  saveRoleCast();
  clearCache();
  renderPage(curPage);
  renderRolesUI();
}

function renderRolesUI(){
  const box = document.getElementById('rList');
  box.innerHTML = '';
  if(roleMode === 'off'){
    box.innerHTML = '<div class="muted">Включите «Автор + Диалог» или «По персонажам (авто)».</div>';
    return;
  }
  roleNamesFound.slice(0, 40).forEach(name=>{
    const cv = roleCast[name] || {speaker: availableSpeakers[0], intensity: 3};
    const row = document.createElement('div');
    row.className = 'ditem';
    row.style.gap = '6px';
    const lbl = document.createElement('b');
    lbl.textContent = name;
    lbl.style.cssText = 'flex:1;overflow:hidden;text-overflow:ellipsis';
    const selSp = document.createElement('select');
    selSp.innerHTML = availableSpeakers.map(s=>`<option value="${s}" ${s===cv.speaker?'selected':''}>${s}</option>`).join('');
    selSp.onchange = ()=>{ roleCast[name] = {...cv, speaker: selSp.value}; saveRoleCast(); clearCache(); };
    const selIn = document.createElement('select');
    selIn.innerHTML = [1,2,3,4,5].map(v=>`<option value="${v}" ${v===cv.intensity?'selected':''}>${v}</option>`).join('');
    selIn.onchange = ()=>{ roleCast[name] = {...roleCast[name], intensity: +selIn.value}; saveRoleCast(); clearCache(); };
    row.appendChild(lbl); row.appendChild(selSp); row.appendChild(selIn);
    box.appendChild(row);
  });
}

let bmSyncTimer = null;
function saveBookmark(key, idx){
  if(!key || key === 'welcome') return;
  try { localStorage.setItem('bm_' + key, String(idx)); } catch(e){}
  clearTimeout(bmSyncTimer);
  bmSyncTimer = setTimeout(()=>{
    fetch('/api/state', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ key, pos: idx }),
    }).catch(()=>{});
  }, 400);
}

function renderSentences(list, key, preferredPos=null){
  stopAll();
  sentences = list;
  bookKey = key;
  loadRoleCast();
  assignRolesToSentences();
  const range = document.getElementById('posRange');
  range.max = Math.max(0, sentences.length - 1);
  const localBm = parseInt(localStorage.getItem('bm_' + key) || '0', 10) || 0;
  const bm = (preferredPos !== null && !isNaN(preferredPos)) ? Math.max(localBm, preferredPos) : localBm;
  curIdx = (bm > 0 && bm < sentences.length) ? bm : 0;
  renderPage(Math.floor(curIdx / PAGE_SIZE));
  range.value = curIdx;
  document.getElementById('posLabel').textContent = `${sentences.length?curIdx+1:0} / ${sentences.length}`;
  highlightSentence(curIdx, true);
  setStatus(`Загружено: ${sentences.length} предл. (${totalPages()} стр., закладка: ${curIdx+1})`);
  if(key && key !== 'welcome'){
    checkTextLanguage(sentences.slice(0, 60).map(x=>x.text).join(' '));
  }
}

let currentLang = 'ru';
let langDlTimer = null;

function updateLangButton(code){
  currentLang = code || 'ru';
  const b = document.getElementById('btnLang');
  if(b) b.textContent = `Язык: ${currentLang.toUpperCase()}`;
}

async function checkTextLanguage(sampleText){
  if(!sampleText || sampleText.trim().length < 15) return;
  try {
    const res = await fetch('/api/detect_lang', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text: sampleText.slice(0, 5000) }),
    });
    if(!res.ok) return;
    const d = await res.json();
    if(!d.lang || d.lang === currentLang) return;
    if(d.installed){
      await switchLanguage(d.lang, true);
    } else {
      openLangDlg(`Обнаружен язык текста: ${d.label} (${d.file}). Пакет голосов не скачан — скачать сейчас?`, d.lang);
    }
  } catch(e){}
}

async function switchLanguage(code, isAuto=false){
  setStatus(`Переключаю язык на ${code.toUpperCase()}...`);
  try {
    const res = await fetch('/api/switch_lang', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ lang: code }),
    });
    const d = await res.json();
    if(!res.ok) throw new Error(d.error || 'Ошибка переключения');
    availableSpeakers = d.speakers || availableSpeakers;
    updateLangButton(d.lang);
    const sel = document.getElementById('speakerSel');
    sel.innerHTML = availableSpeakers.map((s,i)=>`<option value="${s}" ${i===0?'selected':''}>${s}</option>`).join('');
    clearCache();
    saveVoiceSettings();
    setStatus(`${isAuto ? 'Авто-язык' : 'Язык'}: ${d.label} (${availableSpeakers.join(', ')})`);
    const dlg = document.getElementById('langDlg');
    if(dlg && dlg.open) openLangDlg();
  } catch(e){
    setStatus('Ошибка смены языка: ' + e.message);
  }
}

async function openLangDlg(promptMsg='', highlightLang=''){
  const dlg = document.getElementById('langDlg');
  const pr = document.getElementById('langPrompt');
  const list = document.getElementById('langList');
  pr.textContent = promptMsg || 'Автоопределение языка включается автоматически при открытии книги.';
  list.innerHTML = '<div class="muted">Загрузка списка...</div>';
  if(!dlg.open) dlg.showModal();
  try {
    const res = await fetch('/api/langs');
    const data = await res.json();
    updateLangButton(data.current);
    list.innerHTML = '';
    (data.langs || []).forEach(l => {
      const row = document.createElement('div');
      row.className = 'ditem';
      row.style.cssText = 'display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 4px;';
      if(highlightLang && l.code === highlightLang) row.style.background = 'rgba(37,99,235,0.22)';
      const title = document.createElement('div');
      title.innerHTML = `<b>${escHtml(l.label)}</b> <span class="muted">(${escHtml(l.file)})</span>`;
      const btn = document.createElement('button');
      if(l.active){
        btn.textContent = 'Активен';
        btn.disabled = true;
      } else if(l.installed){
        btn.textContent = 'Выбрать';
        btn.className = 'primary';
        btn.onclick = () => switchLanguage(l.code, false);
      } else {
        btn.textContent = 'Скачать';
        btn.onclick = () => startLangDownload(l.code, l.label);
      }
      row.appendChild(title);
      row.appendChild(btn);
      list.appendChild(row);
    });
    if(data.download && data.download.status === 'downloading'){
      pollLangDownload(data.download.lang);
    }
  } catch(e){
    list.innerHTML = `<div class="muted">Ошибка: ${escHtml(e.message)}</div>`;
  }
}

async function startLangDownload(code, label){
  try {
    const res = await fetch('/api/download_lang', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ lang: code }),
    });
    const d = await res.json();
    if(!res.ok) throw new Error(d.error || 'Не удалось начать загрузку');
    pollLangDownload(code, label);
  } catch(e){
    setStatus('Ошибка загрузки: ' + e.message);
  }
}

function pollLangDownload(code, label=''){
  const wrap = document.getElementById('langDlWrap');
  const lbl = document.getElementById('langDlLabel');
  const bar = document.getElementById('langDlBar');
  wrap.style.display = 'block';
  clearInterval(langDlTimer);
  langDlTimer = setInterval(async () => {
    try {
      const r = await fetch('/api/download_status');
      const d = await r.json();
      if(d.status === 'downloading'){
        lbl.textContent = `Скачивание ${label || d.lang}: ${d.progress}%`;
        bar.value = d.progress || 0;
      } else if(d.status === 'done'){
        clearInterval(langDlTimer);
        wrap.style.display = 'none';
        setStatus(`Пакет ${d.lang.toUpperCase()} скачан — переключаю...`);
        await switchLanguage(d.lang, false);
      } else if(d.status === 'error'){
        clearInterval(langDlTimer);
        lbl.textContent = `Ошибка: ${d.error}`;
      }
    } catch(e){}
  }, 800);
}

function highlightSentence(idx, scroll){
  const wantPage = Math.floor(idx / PAGE_SIZE);
  if(wantPage !== curPage) renderPage(wantPage);
  document.querySelectorAll('.sent.active').forEach(el=>{ el.classList.remove('active'); el.textContent = el.dataset.orig || el.textContent; });
  const el = document.getElementById('s_' + idx);
  if(!el) return;
  el.classList.add('active');
  if(!el.dataset.orig) el.dataset.orig = el.textContent;
  const words = sentences[idx].text.split(/\s+/).filter(Boolean);
  el.innerHTML = words.map((w,wi)=>`<span class="word" id="w_${idx}_${wi}">${escHtml(w)}</span>`).join(' ') + ' ';
  if(scroll) el.scrollIntoView({behavior:'smooth', block:'center'});
}

function escHtml(s){ return s.replace(/[&<>]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }

function computeWeights(words){
  return words.map(w=>{
    let sy = 0; for(const ch of w) if(VOWELS.has(ch)) sy++;
    let b = Math.max(0.8, sy*1.15 + Math.max(0, w.length-2)*0.14);
    if(/[.!?…]$/.test(w)) b += 1.4;
    else if(/[,;:—]$/.test(w)) b += 0.9;
    return b;
  });
}

function prefetch(idx, gen){
  if(idx < 0 || idx >= sentences.length || cache.has(idx) || gen !== runGen) return;
  const s = sentences[idx];
  let sp = document.getElementById('speakerSel').value || 'xenia';
  let inten = +document.getElementById('intSel').value || 3;
  if(roleMode !== 'off' && s.role && roleCast[s.role]){
    sp = roleCast[s.role].speaker || sp;
    inten = roleCast[s.role].intensity || inten;
  }
  const body = {
    text: s.text,
    speaker: sp,
    sample_rate: +document.getElementById('srSel').value || 24000,
    intensity: inten,
    pitch: document.getElementById('pitchSel').value || 'medium',
  };
  const p = fetch('/api/tts', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)})
    .then(async res=>{
      if(!res.ok) throw new Error(await res.text());
      const blob = await res.blob();
      if(blob.size < 100) return { url: null, words: [] };
      return { url: URL.createObjectURL(blob), words: sentences[idx].text.split(/\s+/).filter(Boolean) };
    });
  p.catch(()=>{});
  cache.set(idx, p);
  updateRam();
}

function clearCache(){
  for(const [, p] of cache.entries()){
    p.then(o=>{ try{ URL.revokeObjectURL(o.url); }catch(e){} }).catch(()=>{});
  }
  cache.clear();
  updateRam();
}

function updateMediaSession(idx){
  const s = sentences[idx];
  const role = (roleMode !== 'off' && s && s.role) ? s.role : (document.getElementById('speakerSel').value || 'Silero');
  const preview = s ? s.text.slice(0, 64) + (s.text.length > 64 ? '…' : '') : 'Silero Live Reader';
  const album = `${bookKey} (${idx + 1}/${sentences.length})`;
  const isPlay = playing && !audioEl.paused;
  if(window.AndroidBridge && window.AndroidBridge.updateMediaState){
    try { window.AndroidBridge.updateMediaState(preview, role, album, !!isPlay); } catch(e){}
  }
  if(!('mediaSession' in navigator)) return;
  try {
    navigator.mediaSession.metadata = new MediaMetadata({
      title: preview,
      artist: role,
      album: album,
      artwork: [{ src: '/icon.svg', sizes: '128x128', type: 'image/svg+xml' }],
    });
    navigator.mediaSession.playbackState = playing ? (audioEl.paused ? 'paused' : 'playing') : 'none';
  } catch(e){}
}

window.androidMediaAction = function(action){
  if(!sentences.length) return;
  if(action === 'play'){
    if(playing){ audioEl.play().catch(()=>{}); document.getElementById('btnPlay').textContent='⏸ Пауза'; setStatus('Читаю...'); }
    else { playLoop(curIdx); }
    updateMediaSession(curIdx);
  } else if(action === 'pause'){
    if(playing){ audioEl.pause(); document.getElementById('btnPlay').textContent='▶ Далее'; setStatus('Пауза'); updateMediaSession(curIdx); }
  } else if(action === 'toggle'){
    togglePlay(); updateMediaSession(curIdx);
  } else if(action === 'next'){
    nextSent();
  } else if(action === 'prev'){
    prevSent();
  } else if(action === 'stop'){
    stopAll();
    updateMediaSession(curIdx);
  }
};

function initMediaSession(){
  if(!('mediaSession' in navigator)) return;
  const safeSet = (action, fn) => {
    try { navigator.mediaSession.setActionHandler(action, fn); } catch(e){}
  };
  safeSet('play', ()=>{
    if(!sentences.length) return;
    if(playing){
      audioEl.play().catch(()=>{});
      document.getElementById('btnPlay').textContent = '⏸ Пауза';
      setStatus('Читаю...');
      if('mediaSession' in navigator) navigator.mediaSession.playbackState = 'playing';
    } else {
      playLoop(curIdx);
    }
  });
  safeSet('pause', ()=>{
    if(playing){
      audioEl.pause();
      document.getElementById('btnPlay').textContent = '▶ Далее';
      setStatus('Пауза');
      if('mediaSession' in navigator) navigator.mediaSession.playbackState = 'paused';
    }
  });
  safeSet('stop', ()=> stopAll());
  safeSet('previoustrack', ()=> prevSent());
  safeSet('nexttrack', ()=> nextSent());
  safeSet('seekbackward', ()=> prevSent());
  safeSet('seekforward', ()=> nextSent());
}

async function playLoop(startIdx){
  const gen = ++runGen;
  playing = true;
  document.getElementById('btnPlay').textContent = '⏸ Пауза';
  curIdx = startIdx;
  if('mediaSession' in navigator) navigator.mediaSession.playbackState = 'playing';

  while(playing && gen === runGen && curIdx < sentences.length){
    saveBookmark(bookKey, curIdx);
    document.getElementById('posRange').value = curIdx;
    document.getElementById('posLabel').textContent = `${curIdx+1} / ${sentences.length}`;
    highlightSentence(curIdx, true);
    updateMediaSession(curIdx);

    // Sequential single-ahead prefetch: NEVER run parallel torch threads on phone RAM!
    prefetch(curIdx, gen);
    setStatus(`Синтез ${curIdx+1}/${sentences.length}...`);

    let item;
    try { item = await cache.get(curIdx); }
    catch(e){ setStatus('Ошибка TTS: ' + e.message); break; }
    if(!playing || gen !== runGen) break;

    if(!item || !item.url){
      cache.delete(curIdx);
      updateRam();
      curIdx++;
      continue;
    }

    // Only start synthesizing N+1 AFTER N finished synthesizing!
    prefetch(curIdx + 1, gen);
    setStatus(`Читаю ${curIdx+1}/${sentences.length}...`);

    await new Promise(resolve=>{
      audioEl.src = item.url;
      audioEl.preservesPitch = true;
      audioEl.playbackRate = parseFloat(document.getElementById('speedSel').value || '1.0') || 1.0;
      const weights = computeWeights(item.words);
      const wsum = weights.reduce((a,b)=>a+b, 0) || 1;
      clearInterval(wordTimer);
      wordTimer = setInterval(()=>{
        if(!audioEl.duration || audioEl.paused) return;
        const frac = audioEl.currentTime / audioEl.duration;
        let acc = 0, wi = 0;
        for(let i=0;i<weights.length;i++){ acc += weights[i]/wsum; if(frac <= acc){ wi=i; break; } wi=i; }
        document.querySelectorAll('.word.active').forEach(x=>x.classList.remove('active'));
        const wEl = document.getElementById(`w_${curIdx}_${wi}`);
        if(wEl) wEl.classList.add('active');
      }, 45);

      audioEl.onplay = ()=>{
        if('mediaSession' in navigator) navigator.mediaSession.playbackState = 'playing';
        updateMediaSession(curIdx);
      };
      audioEl.onpause = ()=>{
        if(playing && 'mediaSession' in navigator) navigator.mediaSession.playbackState = 'paused';
        if(playing) updateMediaSession(curIdx);
      };
      audioEl.onended = ()=>{ clearInterval(wordTimer); resolve(); };
      audioEl.onerror = ()=>{ clearInterval(wordTimer); resolve(); };
      audioEl.play().catch(()=>resolve());
    });

    // Free RAM immediately — ZERO audio files saved!
    URL.revokeObjectURL(item.url);
    cache.delete(curIdx);
    updateRam();
    if(playing && gen === runGen) curIdx++;
  }
  if(gen === runGen){
    playing = false;
    clearInterval(wordTimer);
    document.getElementById('btnPlay').textContent = '▶ Читать';
    setStatus(curIdx >= sentences.length ? 'Чтение завершено.' : 'Остановлено.');
  }
}

function togglePlay(){
  if(!sentences.length) return;
  if(playing){
    if(audioEl.paused){
      audioEl.play().catch(()=>{});
      document.getElementById('btnPlay').textContent = '⏸ Пауза';
      setStatus('Читаю...');
      if('mediaSession' in navigator) navigator.mediaSession.playbackState = 'playing';
    } else {
      audioEl.pause();
      document.getElementById('btnPlay').textContent = '▶ Далее';
      setStatus('Пауза');
      if('mediaSession' in navigator) navigator.mediaSession.playbackState = 'paused';
    }
  } else {
    playLoop(curIdx);
  }
}
function stopAll(){
  runGen++; playing = false; clearInterval(wordTimer);
  audioEl.pause(); audioEl.src = '';
  clearCache();
  document.getElementById('btnPlay').textContent = '▶ Читать';
  if('mediaSession' in navigator) navigator.mediaSession.playbackState = 'none';
  setStatus('Остановлено.');
}
let settingsSyncTimer = null;
function saveVoiceSettings(){
  const cfg = {
    speaker: document.getElementById('speakerSel').value || 'xenia',
    sample_rate: String(document.getElementById('srSel').value || '24000'),
    intensity: String(document.getElementById('intSel').value || '3'),
    pitch: document.getElementById('pitchSel').value || 'medium',
    speed: String(document.getElementById('speedSel').value || '1.0'),
    roleMode: roleMode || 'off',
    lang: currentLang || 'ru',
  };
  try {
    localStorage.setItem('readSpeaker', cfg.speaker);
    localStorage.setItem('readSr', cfg.sample_rate);
    localStorage.setItem('readIntensity', cfg.intensity);
    localStorage.setItem('readPitch', cfg.pitch);
    localStorage.setItem('readSpeed', cfg.speed);
    localStorage.setItem('roleMode', cfg.roleMode);
  } catch(e){}
  clearTimeout(settingsSyncTimer);
  settingsSyncTimer = setTimeout(()=>{
    fetch('/api/state', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ settings: cfg }),
    }).catch(()=>{});
  }, 150);
}
function onVoiceSettingChanged(what){
  saveVoiceSettings();
  clearCache();
  if(what === 'speaker'){
    setStatus(`Голос: ${document.getElementById('speakerSel').value} — сохранён.`);
  } else if(what === 'sample_rate'){
    setStatus(`Качество: ${document.getElementById('srSel').value} Гц — сохранено.`);
  } else if(what === 'intensity'){
    setStatus(`Интенсивность: ${document.getElementById('intSel').value} — сохранена.`);
  }
}
function onSpeedChanged(){
  const spd = parseFloat(document.getElementById('speedSel').value || '1.0') || 1.0;
  audioEl.preservesPitch = true;
  audioEl.playbackRate = spd;
  saveVoiceSettings();
  setStatus(`Скорость чтения: ${spd}×`);
}
function onVoiceTuningChanged(){
  const pt = document.getElementById('pitchSel').value || 'medium';
  saveVoiceSettings();
  clearCache();
  setStatus(`Тембр (тон): ${pt} — применится со следующего предложения.`);
}
async function shutdownServer(){
  if(!confirm('Остановить фоновый сервер Silero в Termux?')) return;
  stopAll();
  try { await fetch('/api/shutdown', {method:'POST'}); } catch(e){}
  setStatus('Сервер остановлен. Можно закрыть окно.');
}
function seekTo(idx, autoPlay=false){
  if(!sentences.length) return;
  const target = Math.max(0, Math.min(sentences.length-1, idx));
  const shouldPlay = autoPlay || playing;
  stopAll(); curIdx = target;
  saveBookmark(bookKey, curIdx);
  highlightSentence(curIdx, true);
  document.getElementById('posRange').value = curIdx;
  document.getElementById('posLabel').textContent = `${curIdx+1} / ${sentences.length}`;
  if(shouldPlay) playLoop(curIdx);
}
function onRangePreview(v){ document.getElementById('posLabel').textContent = `${(+v)+1} / ${sentences.length}`; }
function prevSent(){ seekTo(curIdx - 1, playing); }
function nextSent(){ seekTo(curIdx + 1, playing); }

async function openPhoneBooks(){
  const box = document.getElementById('bList');
  box.innerHTML = '<div class="muted">Сканирование...</div>';
  document.getElementById('booksDlg').showModal();
  try {
    const res = await fetch('/api/books');
    const data = await res.json();
    if(!data.books || !data.books.length){
      box.innerHTML = '<div class="muted" style="white-space:normal">Файлы книг (.txt, .fb2, .epub, .zip, .docx) не найдены. Проверь, что в Termux выполнен <code>termux-setup-storage</code> и книга лежит в <b>Download</b>.</div>';
      return;
    }
    box.innerHTML = '';
    data.books.forEach(b=>{
      const row = document.createElement('div');
      row.className = 'ditem';
      const btn = document.createElement('button');
      btn.style.cssText = 'width:100%;text-align:left;overflow:hidden;text-overflow:ellipsis';
      btn.textContent = `${b.name} (${b.size_kb} КБ)`;
      btn.onclick = ()=> loadServerBook(b.path, b.name);
      row.appendChild(btn);
      box.appendChild(row);
    });
  } catch(e){
    box.innerHTML = `<div class="muted">Ошибка: ${escHtml(e.message)}</div>`;
  }
}

async function loadServerBook(path, name){
  document.getElementById('booksDlg').close();
  setStatus(`Чтение ${name}...`);
  try {
    const res = await fetch('/api/open_book', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({path}),
    });
    const data = await res.json();
    if(!res.ok) throw new Error(data.error || 'Ошибка открытия');
    if(!data.text || !data.text.trim()) throw new Error('Пустой текст.');
    try { localStorage.setItem('lastBook', JSON.stringify({type:'server', path, name})); } catch(e){}
    renderSentences(splitText(data.text), name);
  } catch(e){
    setStatus('Ошибка открытия: ' + e.message);
    alert('Ошибка: ' + e.message);
  }
}

async function handleFilePick(input){
  const file = input.files && input.files[0];
  if(!file) return;
  try {
    await openFile(file);
  } finally {
    input.value = '';
  }
}

async function openFile(file){
  if(!file) return;
  setStatus(`Чтение файла ${file.name}...`);
  try {
    const res = await fetch('/api/parse_file', {
      method: 'POST',
      headers: { 'X-Filename': encodeURIComponent(file.name), 'Content-Type': 'application/octet-stream' },
      body: await file.arrayBuffer(),
    });
    if(!res.ok){
      const err = await res.json().catch(()=>({error:'Ошибка разбора'}));
      throw new Error(err.error || 'Ошибка разбора');
    }
    const data = await res.json();
    if(!data.text || !data.text.trim()) throw new Error('В файле не найден текст.');
    try { localStorage.setItem('lastBook', JSON.stringify({type:'cached', name:file.name})); } catch(e){}
    renderSentences(splitText(data.text), file.name);
  } catch(e){
    setStatus('Ошибка открытия файла: ' + e.message);
    alert('Не удалось открыть файл: ' + e.message);
  }
}
function openPaste(){ document.getElementById('pasteDlg').showModal(); }
function applyPaste(){
  const t = document.getElementById('pasteArea').value;
  if(t.trim()) renderSentences(splitText(t), 'paste_text');
  document.getElementById('pasteDlg').close();
}

async function openAudit(){
  const box = document.getElementById('aList');
  box.innerHTML = '<div class="muted">Анализ страницы...</div>';
  document.getElementById('auditDlg').showModal();
  const start = curPage * PAGE_SIZE;
  const end = Math.min(sentences.length, start + PAGE_SIZE);
  const pageText = sentences.slice(start, end).map(s=>s.text).join('\n');
  const res = await fetch('/api/audit', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:pageText})});
  const data = await res.json();
  if(!data.issues || !data.issues.length){
    box.innerHTML = '<div class="muted">Потенциальных ошибок ударений на этой странице не найдено.</div>';
    return;
  }
  box.innerHTML = '';
  data.issues.forEach((it, i)=>{
    const row = document.createElement('div');
    row.className = 'ditem';
    row.style.cssText = 'flex-direction:column;align-items:stretch;gap:4px;padding:6px 0';
    const top = document.createElement('div');
    top.className = 'row';
    top.innerHTML = `<input type="checkbox" class="achk" data-word="${escHtml(it.word)}" ${it.kind==='ё'?'checked':''}> <b>${escHtml(it.word)}</b> <span class="muted">(${escHtml(it.kind)} ×${it.count}) — ${escHtml(it.note)}</span>`;
    const inp = document.createElement('input');
    inp.type = 'text';
    inp.className = 'aval';
    inp.value = it.suggestion;
    row.appendChild(top);
    row.appendChild(inp);
    box.appendChild(row);
  });
}
async function saveAuditFixes(){
  const chks = document.querySelectorAll('#aList .achk');
  const vals = document.querySelectorAll('#aList .aval');
  const autoInf = document.getElementById('aInflect').checked;
  let added = 0;
  for(let i=0;i<chks.length;i++){
    if(!chks[i].checked) continue;
    const k = chks[i].dataset.word;
    const v = vals[i].value.trim();
    if(k && v && k !== v){
      await fetch('/api/dict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({key:k, value:v, auto_inflect:autoInf})});
      added++;
    }
  }
  document.getElementById('auditDlg').close();
  clearCache();
  setStatus(`Сохранено правок: ${added} (применится со следующего предложения).`);
}
async function openDict(){ await loadDictUI(); document.getElementById('dictDlg').showModal(); }
async function loadDictUI(){
  const res = await fetch('/api/dict'); const d = await res.json();
  const box = document.getElementById('dList'); box.innerHTML = '';
  Object.entries(d).forEach(([k,v])=>{
    const row = document.createElement('div'); row.className='ditem';
    row.innerHTML = `<span><b>${escHtml(k)}</b> → ${escHtml(v)}</span>`;
    const del = document.createElement('button'); del.textContent='×';
    del.onclick = async ()=>{ await fetch('/api/dict', {method:'DELETE', headers:{'Content-Type':'application/json'}, body:JSON.stringify({key:k})}); loadDictUI(); };
    row.appendChild(del); box.appendChild(row);
  });
}
async function addDictRule(){
  const s = document.getElementById('dSrc').value.trim();
  const d = document.getElementById('dDst').value.trim();
  const autoInf = document.getElementById('dInflect').checked;
  if(!s || !d) return;
  const res = await fetch('/api/dict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({key:s, value:d, auto_inflect:autoInf})});
  const data = await res.json();
  document.getElementById('dSrc').value=''; document.getElementById('dDst').value='';
  clearCache();
  setStatus(`Словарь обновлён (правил: ${Object.keys(data).length}).`);
  loadDictUI();
}

async function init(){
  initMediaSession();
  let st = { last_book: null, bookmarks: {}, settings: {} };
  try {
    const stRes = await fetch('/api/state');
    if(stRes.ok) st = await stRes.json();
  } catch(e){}
  const srvCfg = (st && st.settings && typeof st.settings === 'object') ? st.settings : {};

  let savedSpeaker = srvCfg.speaker || null;
  let savedSr = srvCfg.sample_rate || null;
  let savedInt = srvCfg.intensity || null;
  let savedPitch = srvCfg.pitch || null;
  let savedSpd = srvCfg.speed || null;
  let savedRoleMode = srvCfg.roleMode || null;
  try {
    if(!savedSpeaker) savedSpeaker = localStorage.getItem('readSpeaker');
    if(!savedSr) savedSr = localStorage.getItem('readSr');
    if(!savedInt) savedInt = localStorage.getItem('readIntensity');
    if(!savedPitch) savedPitch = localStorage.getItem('readPitch');
    if(!savedSpd) savedSpd = localStorage.getItem('readSpeed');
    if(!savedRoleMode) savedRoleMode = localStorage.getItem('roleMode');
  } catch(e){}

  try{
    const res = await fetch('/api/info'); const info = await res.json();
    availableSpeakers = info.speakers || availableSpeakers;
    updateLangButton(info.lang || 'ru');
    const sel = document.getElementById('speakerSel');
    const chosenSp = (savedSpeaker && availableSpeakers.includes(savedSpeaker))
      ? savedSpeaker
      : (availableSpeakers.includes('xenia') ? 'xenia' : availableSpeakers[0]);
    sel.innerHTML = availableSpeakers.map(s=>`<option value="${s}" ${s===chosenSp?'selected':''}>${s}</option>`).join('');
    setStatus(`Silero готов (${info.speakers.join(', ')})`);
  }catch(e){ setStatus('Ошибка связи с сервером: ' + e.message); }
  try {
    const setIfValid = (id, val) => {
      if(val === null || val === undefined || val === '') return;
      const el = document.getElementById(id);
      if(!el) return;
      const strVal = String(val);
      if(Array.from(el.options).some(o => o.value === strVal)) el.value = strVal;
    };
    setIfValid('srSel', savedSr);
    setIfValid('intSel', savedInt);
    setIfValid('pitchSel', savedPitch);
    setIfValid('speedSel', savedSpd);
    if(savedRoleMode){
      roleMode = savedRoleMode;
      setIfValid('roleMode', savedRoleMode);
    }
  } catch(e){}

  // Auto-restore last book and reading position
  try {
    let lb = st.last_book;
    if(!lb){
      try { lb = JSON.parse(localStorage.getItem('lastBook') || 'null'); } catch(e){}
    }
    if(lb && lb.name){
      const srvPos = (st.bookmarks && typeof st.bookmarks[lb.name] === 'number') ? st.bookmarks[lb.name] : null;
      setStatus(`Открываю последнюю книгу: ${lb.name}...`);
      if(lb.type === 'server' && lb.path){
        const r = await fetch('/api/open_book', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ path: lb.path }),
        });
        if(r.ok){
          const d = await r.json();
          if(d.text && d.text.trim()){
            renderSentences(splitText(d.text), lb.name, srvPos);
            return;
          }
        }
      } else if(lb.type === 'cached'){
        const r = await fetch('/api/last_text');
        if(r.ok){
          const d = await r.json();
          if(d.text && d.text.trim()){
            renderSentences(splitText(d.text), d.filename || lb.name, srvPos);
            return;
          }
        }
      }
    }
  } catch(e){}

  const sample = "Привет! Это живая читалка Силеро версии пять точка шесть прямо на процессоре смартфона. Аудио генерируется в реальном времени прямо в память без сохранения файлов. Нажмите «Открыть файл», чтобы загрузить книгу, или нажмите на любое предложение для мгновенного перехода.";
  renderSentences(splitText(sample), 'welcome');
}
init();
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def _send_json(self, obj: Any, code: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            data = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/manifest.json":
            self._send_json({
                "name": "Silero Live Reader",
                "short_name": "Silero",
                "start_url": "/",
                "display": "standalone",
                "background_color": "#0f131a",
                "theme_color": "#181e29",
                "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
            })
        elif path == "/icon.svg":
            svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
                '<rect width="128" height="128" rx="28" fill="#181e29"/>'
                '<circle cx="64" cy="64" r="44" fill="#2563eb"/>'
                '<path d="M52 44l32 20-32 20z" fill="#ffffff"/>'
                '</svg>'
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(svg)))
            self.end_headers()
            self.wfile.write(svg)
        elif path == "/api/info":
            get_model(DEFAULT_THREADS)
            self._send_json({"model": str(_model_path), "lang": _current_lang, "speakers": _speakers, "threads": DEFAULT_THREADS})
        elif path == "/api/langs":
            self._send_json(get_langs_info())
        elif path == "/api/download_status":
            with _dl_lock:
                self._send_json(dict(_dl_state))
        elif path == "/api/books":
            exts = (".txt", ".fb2", ".epub", ".zip", ".docx", ".md", ".html", ".htm", ".srt")
            dirs = [Path("/root/Downloads"), Path("/sdcard/Download"), Path("/root/silero_reader"), BASE_DIR]
            found: list[dict[str, Any]] = []
            seen: set[str] = set()
            for d in dirs:
                if not d.exists():
                    continue
                try:
                    for fp in sorted(d.iterdir()):
                        if not fp.is_file():
                            continue
                        if fp.name == LAST_BOOK_TXT.name:
                            continue
                        low = fp.name.lower()
                        if not low.endswith(exts):
                            continue
                        rp = str(fp.resolve())
                        if rp in seen:
                            continue
                        seen.add(rp)
                        found.append({"name": fp.name, "path": rp, "size_kb": max(1, fp.stat().st_size // 1024)})
                except Exception:
                    continue
            self._send_json({"books": found})
        elif path == "/api/dict":
            self._send_json(load_dict())
        elif path == "/api/state":
            self._send_json(load_state())
        elif path == "/api/last_text":
            st = load_state()
            lb = st.get("last_book") or {}
            if LAST_BOOK_TXT.is_file():
                try:
                    txt = LAST_BOOK_TXT.read_text(encoding="utf-8")
                    self._send_json({"filename": lb.get("name") or "last_book.txt", "text": txt})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, code=500)
            else:
                self._send_json({"error": "No cached book"}, code=404)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path == "/api/shutdown":
            self._send_json({"ok": True})
            threading.Thread(target=lambda: os._exit(0), daemon=True).start()
        elif path == "/api/tts":
            try:
                body = self._read_json()
                wav_bytes = synthesize_wav_bytes(
                    text=str(body.get("text", "")),
                    speaker=str(body.get("speaker", "xenia")),
                    sample_rate=int(body.get("sample_rate", 24000)),
                    intensity=int(body.get("intensity", 3)),
                    pitch=str(body.get("pitch", "medium")),
                    cpu_threads=int(body.get("cpu_threads", DEFAULT_THREADS)),
                )
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(wav_bytes)
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=500)
        elif path == "/api/open_book":
            try:
                body = self._read_json()
                p = Path(str(body.get("path", "")))
                if not p.is_file():
                    raise FileNotFoundError(f"Файл не найден: {p}")
                # Allow only safe book directories
                rp = str(p.resolve())
                allowed = ("/root/Downloads", "/sdcard/Download", "/root/silero_reader", str(BASE_DIR.resolve()))
                if not any(rp.startswith(a) for a in allowed):
                    raise PermissionError("Доступ разрешён только к папкам Download и silero_reader.")
                text = parse_uploaded_book(p.name, p.read_bytes())
                record_last_book("server", p.name, path=rp)
                self._send_json({"filename": p.name, "text": text})
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=400)
        elif path == "/api/parse_file":
            try:
                import urllib.parse
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                fname = urllib.parse.unquote(self.headers.get("X-Filename") or "book.txt")
                text = parse_uploaded_book(fname, raw)
                record_last_book("cached", fname, cached_text=text)
                self._send_json({"filename": fname, "text": text})
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=400)
        elif path == "/api/state":
            try:
                body = self._read_json()
                if "key" in body and "pos" in body:
                    record_bookmark(str(body["key"]), int(body["pos"]))
                if isinstance(body.get("settings"), dict):
                    record_settings(body["settings"])
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=400)
        elif path == "/api/detect_lang":
            try:
                body = self._read_json()
                code = detect_language(str(body.get("text", "")))
                meta = LANG_MODELS.get(code) or LANG_MODELS["ru"]
                self._send_json({
                    "lang": code,
                    "label": meta["label"],
                    "file": meta["file"],
                    "url": meta["url"],
                    "installed": is_lang_installed(code),
                    "current": _current_lang,
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=400)
        elif path == "/api/download_lang":
            try:
                body = self._read_json()
                code = str(body.get("lang", "")).strip().lower()
                ok, msg = start_lang_download(code)
                self._send_json({"ok": ok, "message": msg}, code=200 if ok else 400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=400)
        elif path == "/api/switch_lang":
            try:
                body = self._read_json()
                code = str(body.get("lang", "")).strip().lower()
                if code not in LANG_MODELS:
                    raise ValueError(f"Неизвестный язык: {code}")
                if not is_lang_installed(code):
                    raise FileNotFoundError(f"Пакет {LANG_MODELS[code]['file']} не скачан.")
                get_model(DEFAULT_THREADS, lang=code)
                record_settings({"lang": code})
                self._send_json({
                    "lang": code,
                    "label": LANG_MODELS[code]["label"],
                    "speakers": _speakers,
                })
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=400)
        elif path == "/api/audit":
            try:
                body = self._read_json()
                issues = audit_page_text(str(body.get("text", "")))
                self._send_json({"issues": issues, "has_pymorphy": get_morph() is not None})
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=400)
        elif path == "/api/dict":
            body = self._read_json()
            k = str(body.get("key", "")).strip()
            v = str(body.get("value", "")).strip()
            auto_inf = bool(body.get("auto_inflect", True))
            if k and v:
                d = load_dict()
                new_rules = generate_inflections_lite(k, v) if auto_inf else {k: v}
                for rk, rv in new_rules.items():
                    for ex in list(d.keys()):
                        if ex.lower() == rk.lower():
                            del d[ex]
                    d[rk] = rv
                save_dict(d)
            self._send_json(load_dict())
        else:
            self.send_error(404)

    def do_DELETE(self) -> None:
        if self.path.split("?")[0] == "/api/dict":
            body = self._read_json()
            k = str(body.get("key", "")).strip()
            d = load_dict()
            d.pop(k, None)
            save_dict(d)
            self._send_json(d)
        else:
            self.send_error(404)

    def log_message(self, fmt: str, *args: Any) -> None:
        pass


def main() -> int:
    get_model(DEFAULT_THREADS)
    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    with Server((HOST, PORT), Handler) as srv:
        print(f"Silero Live Reader запущен: http://127.0.0.1:{PORT}/", flush=True)
        srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
