"""Постоянный словарь ударений и замен произношения (dictionary.json) с авто-склонением (pymorphy3)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import BASE_DIR

DICTIONARY_PATH = BASE_DIR / "dictionary.json"

STARTER_DICTIONARY: dict[str, str] = {
    "Силеро": "Сил+еро",
    "Аэлита": "Аэл+ита",
    "Twenty three": "Твенти три",
}

_WORD_BOUNDARY_LEFT = r"(?<![А-Яа-яЁёA-Za-z0-9_])"
_WORD_BOUNDARY_RIGHT = r"(?![А-Яа-яЁёA-Za-z0-9_])"
_RU_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
_RE_SINGLE_RU_WORD = re.compile(r"^[А-Яа-яЁё\-]+$")

_morph: Any = None


def _get_morph() -> Any:
    global _morph
    if _morph is None:
        import pymorphy3

        _morph = pymorphy3.MorphAnalyzer()
    return _morph


def load_dictionary() -> dict[str, str]:
    """Загружает пользовательский словарь ударений/замен. При отсутствии создаёт стартовый."""
    if not DICTIONARY_PATH.exists():
        save_dictionary(STARTER_DICTIONARY)
        return dict(STARTER_DICTIONARY)
    try:
        data = json.loads(DICTIONARY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip()}
    except Exception:
        pass
    return dict(STARTER_DICTIONARY)


def save_dictionary(entries: dict[str, str]) -> None:
    """Сохраняет словарь ударений в JSON (отсортировано, читаемо)."""
    cleaned = {
        str(k).strip(): str(v).strip()
        for k, v in entries.items()
        if str(k).strip() and str(v).strip()
    }
    ordered = dict(sorted(cleaned.items(), key=lambda kv: kv[0].lower()))
    DICTIONARY_PATH.write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _transfer_stress(source: str, stressed: str, target_form: str) -> str | None:
    """Переносит знак ударения '+' на ту же гласную основы (или на окончание при беглой гласной)."""
    if "+" not in stressed:
        return target_form

    plus_idx = stressed.find("+")
    clean_stressed = stressed.replace("+", "")
    if plus_idx >= len(clean_stressed):
        return None
    stressed_vowel = clean_stressed[plus_idx].lower()
    if stressed_vowel not in _RU_VOWELS:
        return None

    # Primary case: stressed vowel stays at exact same index in stem (99% of nouns/names)
    if plus_idx < len(target_form) and target_form[plus_idx].lower() == stressed_vowel:
        return target_form[:plus_idx] + "+" + target_form[plus_idx:]

    # Fallback: same vowel index counting from start if stem matched up to stress
    if plus_idx > 0 and target_form[:plus_idx].lower() == clean_stressed[:plus_idx].lower():
        # Handle fleeting vowel (e.g. "зам+ок" -> "замк+а", "замк+ом"): place '+' on first vowel in ending
        for i in range(plus_idx, len(target_form)):
            if target_form[i].lower() in _RU_VOWELS:
                return target_form[:i] + "+" + target_form[i:]

    # Last fallback: try matching stressed vowel count from start
    src_vowel_num = sum(1 for ch in clean_stressed[:plus_idx] if ch.lower() in _RU_VOWELS)
    seen = 0
    for i, ch in enumerate(target_form):
        if ch.lower() in _RU_VOWELS:
            if seen == src_vowel_num:
                return target_form[:i] + "+" + target_form[i:]
            seen += 1
    return None


def _match_source_case(source: str, form: str) -> str:
    if not form:
        return form
    if source.isupper():
        return form.upper()
    if source[0].isupper():
        return form[0].upper() + form[1:]
    return form.lower()


def _best_parse(morph: Any, source: str) -> Any:
    """Выбирает наиболее точный разбор слова (учитывает имя собственное и очевидный род по окончанию)."""
    parses = morph.parse(source)
    if not parses:
        return None
    low = source.lower()
    masc_a_exceptions = {"илья", "никита", "савва", "лука", "фома", "кузьма", "дядя", "папа", "дедушка", "мужчина", "юноша", "слуга"}
    want_gender: str | None = None
    if low.endswith(("а", "я")) and low not in masc_a_exceptions:
        want_gender = "femn"
    elif not low.endswith(("а", "я", "о", "е", "и", "у", "ю", "ы", "э", "ь")):
        want_gender = "masc"

    def score(p: Any) -> tuple[int, int, float]:
        is_proper = 1 if (source[0].isupper() and any(t in p.tag for t in ("Name", "Surn", "Patr", "Geox", "Orgn"))) else 0
        is_noun = 1 if p.tag.POS == "NOUN" else 0
        gender_ok = 1 if (want_gender is None or want_gender in p.tag) else 0
        # Exact gender + NOUN beats wrong-gender statistical guess for sci-fi names like Аэлита / Тускуб
        return (is_noun, gender_ok, is_proper + float(p.score))

    best = max(parses, key=score)
    return best


def generate_inflections(
    source: str,
    stressed: str,
    max_forms: int = 24,
) -> dict[str, str]:
    """Генерирует словарь {словоформа: словоформа_с_+} для русского слова через pymorphy3."""
    src = source.strip()
    dst = stressed.strip()
    result: dict[str, str] = {src: dst}

    # Auto-inflect only single Russian words whose replacement matches the word itself (ignoring '+')
    if not _RE_SINGLE_RU_WORD.match(src):
        return result
    if dst.replace("+", "").lower() != src.lower():
        return result
    if dst.count("+") != 1:
        return result

    try:
        morph = _get_morph()
        parsed = _best_parse(morph, src)
        if parsed is None:
            return result
        # Skip indeclinable words or single-form words
        lexeme = parsed.lexeme
        if not lexeme:
            return result

        # Prefer singular+plural noun/adj/name forms cleanly
        seen_low: set[str] = {src.lower()}
        # Detect if noun is proper name with 'Sing' only or normal noun
        for item in lexeme:
            if len(result) >= max_forms:
                break
            raw_form = item.word
            if not raw_form or raw_form.lower() in seen_low:
                continue
            # Keep same part of speech to avoid weird cross-POS forms
            if parsed.tag.POS and item.tag.POS and item.tag.POS != parsed.tag.POS:
                continue
            cased = _match_source_case(src, raw_form)
            stressed_form = _transfer_stress(src, dst, cased)
            if stressed_form:
                seen_low.add(raw_form.lower())
                result[cased] = stressed_form
    except Exception:
        pass

    return result


def add_or_update_rule(
    source: str,
    target: str,
    auto_inflect: bool = False,
) -> tuple[dict[str, str], dict[str, str]]:
    """Добавляет правило (и опционально все склонения). Возвращает (весь_словарь, добавленные_правила)."""
    src = source.strip()
    dst = target.strip()
    if not src or not dst:
        raise ValueError("Укажите исходное слово/фразу и вариант произношения.")

    new_rules = generate_inflections(src, dst) if auto_inflect else {src: dst}
    data = load_dictionary()
    for k, v in new_rules.items():
        for existing in list(data.keys()):
            if existing.lower() == k.lower():
                del data[existing]
        data[k] = v
    save_dictionary(data)
    return data, new_rules


def remove_rule(source: str) -> dict[str, str]:
    data = load_dictionary()
    target_low = source.strip().lower()
    for existing in list(data.keys()):
        if existing.lower() == target_low:
            del data[existing]
    save_dictionary(data)
    return data


def _apply_to_plain_chunk(chunk: str, rules: list[tuple[str, str]], engine: str) -> str:
    if not chunk or not rules:
        return chunk
    out = chunk
    for src, dst in rules:
        eff_dst = dst if engine == "silero" else dst.replace("+", "")
        if not eff_dst:
            continue
        pattern = re.compile(
            f"{_WORD_BOUNDARY_LEFT}{re.escape(src)}{_WORD_BOUNDARY_RIGHT}",
            flags=re.IGNORECASE | re.UNICODE,
        )
        out = pattern.sub(lambda _m, rep=eff_dst: rep, out)
    return out


def apply_pronunciation(
    text: str,
    engine: str = "silero",
    ssml_mode: bool = False,
    dictionary: dict[str, str] | None = None,
) -> str:
    """Применяет словарь ударений и замен к тексту. В SSML-режиме не трогает содержимое <тегов>."""
    if not text:
        return text
    entries = dictionary if dictionary is not None else load_dictionary()
    if not entries:
        return text

    # Longest phrases first so multi-word rules win over single words
    rules = sorted(entries.items(), key=lambda kv: len(kv[0]), reverse=True)

    if not ssml_mode or "<" not in text:
        return _apply_to_plain_chunk(text, rules, engine=engine)

    # Split preserving XML/SSML tags untouched
    parts = re.split(r"(<[^>]+>)", text)
    for i in range(0, len(parts), 2):
        parts[i] = _apply_to_plain_chunk(parts[i], rules, engine=engine)
    return "".join(parts)


_NUM_ONES_M = ["", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_NUM_ONES_F = ["", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_NUM_TEENS = ["десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать"]
_NUM_TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
_NUM_HUNDREDS = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]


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
        parts.append(_NUM_HUNDREDS[h])
    if 10 <= rem <= 19:
        parts.append(_NUM_TEENS[rem - 10])
    else:
        t, o = divmod(rem, 10)
        if t:
            parts.append(_NUM_TENS[t])
        if o:
            parts.append((_NUM_ONES_F if female else _NUM_ONES_M)[o])
    return parts


def int_to_ru_words(n: int) -> str:
    if n == 0:
        return "ноль"
    words: list[str] = []
    if n < 0:
        words.append("минус")
        n = -n
    if n >= 1_000_000_000_000:
        return " ".join(_NUM_ONES_M[int(ch)] if ch != "0" else "ноль" for ch in str(n))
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


def _expand_numbers_plain(text: str) -> str:
    if not any(ch.isdigit() for ch in text):
        return text
    out = re.sub(r"№\s*", "номер ", text)
    out = re.sub(
        r"(\d+)\s*%",
        lambda m: f"{int_to_ru_words(int(m.group(1)))} {_plural_ru(int(m.group(1)), ('процент', 'процента', 'процентов'))}",
        out,
    )

    def _dec(m: re.Match[str]) -> str:
        ip = int(m.group(1))
        fp_str = m.group(2)
        fp = int(fp_str)
        frac_unit = (
            _plural_ru(fp, ("десятая", "десятых", "десятых"))
            if len(fp_str) == 1
            else (_plural_ru(fp, ("сотая", "сотых", "сотых")) if len(fp_str) == 2 else "")
        )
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
    out = re.sub(
        r"\b(\d{1,3}(?:[ \u00a0]\d{3})+)\b",
        lambda m: int_to_ru_words(int(re.sub(r"\D", "", m.group(1)))),
        out,
    )
    out = re.sub(r"\d+", lambda m: int_to_ru_words(int(m.group(0))), out)
    return out


def expand_numbers_ru(text: str, ssml_mode: bool = False) -> str:
    """Переводит арабские цифры, дроби, проценты и № в русские слова (сохраняя SSML-теги)."""
    if not text or not any(ch.isdigit() for ch in text):
        return text
    if not ssml_mode or "<" not in text:
        return _expand_numbers_plain(text)
    parts = re.split(r"(<[^>]+>)", text)
    for i in range(0, len(parts), 2):
        parts[i] = _expand_numbers_plain(parts[i])
    return "".join(parts)
