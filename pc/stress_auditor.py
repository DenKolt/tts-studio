"""Аудитор ударений, омографов, пропущенной «ё», редких имён и латиницы для TTS."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pronunciation import (
    _get_morph,
    apply_pronunciation,
    generate_inflections,
    load_dictionary,
    save_dictionary,
)

# Омографы с подвижным ударением: {слово: [вариант1, вариант2, ...]}
HOMOGRAPHS: dict[str, tuple[str, list[str]]] = {
    "замок": ("крепость / дверной затвор", ["з+амок", "зам+ок"]),
    "замки": ("крепости / дверные", ["з+амки", "замк+и"]),
    "замков": ("крепостей / дверных", ["з+амков", "замк+ов"]),
    "мука": ("страдание / пшеничная", ["м+ука", "мук+а"]),
    "муки": ("страдания / пшеничной", ["м+уки", "мук+и"]),
    "атлас": ("карт / ткань", ["+атлас", "атл+ас"]),
    "хлопок": ("растение / удар", ["хл+опок", "хлоп+ок"]),
    "орган": ("тела / инструмент", ["+орган", "орг+ан"]),
    "стоит": ("цена / находиться", ["ст+оит", "сто+ит"]),
    "пропасть": ("обрыв / исчезнуть", ["пр+опасть", "проп+асть"]),
    "кружки": ("для питья / секции", ["кр+ужки", "кружк+и"]),
    "белки": ("зверьки / глаза, яйца", ["б+елки", "белк+и"]),
    "дорога": ("путь / ценна", ["дор+ога", "дорог+а"]),
    "плачу": ("рыдаю / отдаю деньги", ["пл+ачу", "плач+у"]),
    "мою": ("чищу / моя (вин.п.)", ["м+ою", "мо+ю"]),
    "уже": ("сравн. от узкий / наречие", ["+уже", "уж+е"]),
    "духи": ("призраки / парфюм", ["д+ухи", "дух+и"]),
    "вина": ("проступок / напитка", ["вин+а", "в+ина"]),
    "село": ("деревня / солнце село", ["сел+о", "с+ело"]),
    "поры": ("время / кожи", ["пор+ы", "п+оры"]),
    "ирис": ("цветок / конфета", ["+ирис", "ир+ис"]),
    "полки": ("мебель / войско", ["п+олки", "полк+и"]),
    "парить": ("в воздухе / варить", ["пар+ить", "п+арить"]),
    "пилить": ("пилой / гнать пыль", ["пил+ить"]),
    "сорок": ("число / птиц", ["с+орок", "сор+ок"]),
    "стрелки": ("часов / люди", ["стр+елки", "стрелк+и"]),
    "трусы": ("одежда / боязливые", ["трус+ы", "тр+усы"]),
    "угольный": ("из угля / угловой", ["+угольный", "уг+ольный"]),
    "чудный": ("прекрасный / странный", ["ч+удный", "чудн+ой"]),
    "большая": ("великая / бОльшая", ["больш+ая", "б+ольшая"]),
    "большую": ("великую / бОльшую", ["больш+ую", "б+ольшую"]),
    "большой": ("великий / бОльший", ["больш+ой", "б+ольшой"]),
    "звонит": ("ударение на последний слог", ["звон+ит"]),
    "звонят": ("ударение на последний слог", ["звон+ят"]),
    "договор": ("норма: догов+ор", ["догов+ор"]),
    "торты": ("норма: т+орты", ["т+орты"]),
    "красивее": ("норма: крас+ивее", ["крас+ивее"]),
    "щавель": ("норма: щав+ель", ["щав+ель"]),
    "каталог": ("норма: катал+ог", ["катал+ог"]),
    # Падежно-числовые омографы (род.п. ед.ч. / им.-вин.п. мн.ч.)
    "глаза": ("мн.ч. глаз+а / род.п. ед.ч. гл+аза", ["глаз+а", "гл+аза"]),
    "руки": ("мн.ч. р+уки / род.п. ед.ч. рук+и", ["р+уки", "рук+и"]),
    "ноги": ("мн.ч. н+оги / род.п. ед.ч. ног+и", ["н+оги", "ног+и"]),
    "дома": ("мн.ч. дом+а / род.п. и наречие д+ома", ["дом+а", "д+ома"]),
    "воды": ("мн.ч. в+оды / род.п. ед.ч. вод+ы", ["в+оды", "вод+ы"]),
    "земли": ("мн.ч. з+емли / род.п. ед.ч. земл+и", ["з+емли", "земл+и"]),
    "стены": ("мн.ч. ст+ены / род.п. ед.ч. стен+ы", ["ст+ены", "стен+ы"]),
    "окна": ("мн.ч. +окна / род.п. ед.ч. окн+а", ["+окна", "окн+а"]),
    "лица": ("мн.ч. л+ица / род.п. ед.ч. лиц+а", ["л+ица", "лиц+а"]),
    "слова": ("мн.ч. слов+а / род.п. ед.ч. сл+ова", ["слов+а", "сл+ова"]),
    "дела": ("мн.ч. дел+а / род.п. ед.ч. д+ела", ["дел+а", "д+ела"]),
    "места": ("мн.ч. мест+а / род.п. ед.ч. м+еста", ["мест+а", "м+еста"]),
    "сердца": ("мн.ч. сердц+а / род.п. ед.ч. с+ердца", ["сердц+а", "с+ердца"]),
    "голоса": ("мн.ч. голос+а / род.п. ед.ч. г+олоса", ["голос+а", "г+олоса"]),
    "города": ("мн.ч. город+а / род.п. ед.ч. г+орода", ["город+а", "г+орода"]),
    "берега": ("мн.ч. берег+а / род.п. ед.ч. б+ерега", ["берег+а", "б+ерега"]),
    "стороны": ("мн.ч. ст+ороны / род.п. ед.ч. сторон+ы", ["ст+ороны", "сторон+ы"]),
    "тела": ("мн.ч. тел+а / род.п. ед.ч. т+ела", ["тел+а", "т+ела"]),
    "моря": ("мн.ч. мор+я / род.п. ед.ч. м+оря", ["мор+я", "м+оря"]),
    "поля": ("мн.ч. пол+я / род.п. ед.ч. п+оля", ["пол+я", "п+оля"]),
    "леса": ("мн.ч. лес+а / род.п. ед.ч. л+еса", ["лес+а", "л+еса"]),
    "снега": ("мн.ч. снег+а / род.п. ед.ч. сн+ега", ["снег+а", "сн+ега"]),
    "цвета": ("мн.ч. цвет+а / род.п. ед.ч. цв+ета", ["цвет+а", "цв+ета"]),
    "вечера": ("мн.ч. вечер+а / род.п. ед.ч. в+ечера", ["вечер+а", "в+ечера"]),
    "номера": ("мн.ч. номер+а / род.п. ед.ч. н+омера", ["номер+а", "н+омера"]),
    "уши": ("проверьте ударение +уши", ["+уши"]),
    "океана": ("ударение оке+ана", ["оке+ана"]),
    "небо": ("обычно н+ебо (небеса) / редко нёбо (рот)", ["н+ебо", "нёбо"]),
    "ведро": ("обычно ведр+о (посуда) / редко вёдро (погода)", ["ведр+о", "вёдро"]),
}

# Частые слова с пропущенной буквой «ё» (заменяем сразу на однозначную «ё»-форму)
MISSING_YO_MAP: dict[str, str] = {
    "еще": "ещё",
    "пришел": "пришёл",
    "ушел": "ушёл",
    "нашел": "нашёл",
    "пошел": "пошёл",
    "вышел": "вышел",
    "шел": "шёл",
    "прошел": "прошёл",
    "подошел": "подошёл",
    "перешел": "перешёл",
    "обойдем": "обойдём",
    "пойдем": "пойдём",
    "идем": "идём",
    "ждем": "ждём",
    "живет": "живёт",
    "зовет": "зовёт",
    "берет": "берёт",
    "дает": "даёт",
    "встает": "встаёт",
    "пьет": "пьёт",
    "бьет": "бьёт",
    "льет": "льёт",
    "поет": "поёт",
    "жмет": "жмёт",
    "ревет": "ревёт",
    "слезы": "слёзы",
    "слез": "слёз",
    "звезды": "звёзды",
    "звезд": "звёзд",
    "черный": "чёрный",
    "черная": "чёрная",
    "черное": "чёрное",
    "черные": "чёрные",
    "темный": "тёмный",
    "темная": "тёмная",
    "темное": "тёмное",
    "темные": "тёмные",
    "теплый": "тёплый",
    "теплая": "тёплая",
    "теплое": "тёплое",
    "теплые": "тёплые",
    "тепел": "тёпел",
    "желтый": "жёлтый",
    "желтая": "жёлтая",
    "желтое": "жёлтое",
    "зеленый": "зелёный",
    "зеленая": "зелёная",
    "зеленое": "зелёное",
    "мертвый": "мёртвый",
    "мертвая": "мёртвая",
    "легкий": "лёгкий",
    "легкая": "лёгкая",
    "тяжелый": "тяжёлый",
    "тяжелая": "тяжёлая",
    "веселый": "весёлый",
    "далекий": "далёкий",
    "вперед": "вперёд",
    "обращен": "обращён",
    "черт": "чёрт",
    "перечел": "перечёл",
    "прочел": "прочёл",
    "расчет": "расчёт",
    "прием": "приём",
    "подъем": "подъём",
    "объем": "объём",
    "ружье": "ружьё",
    "копье": "копьё",
    "веревка": "верёвка",
    "веревочки": "верёвочки",
    "узнает": "узнаёт",
}

_RE_TOKEN = re.compile(r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\-']*[A-Za-zА-Яа-яЁё]|[A-Za-zА-Яа-яЁё]{2,}")
_RE_LATIN = re.compile(r"^[A-Za-z][A-Za-z0-9\-']*$")
_RE_CYR = re.compile(r"^[А-Яа-яЁё\-]+$")
_RU_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")


@dataclass
class StressIssue:
    word: str
    kind: str  # "yo" | "homograph" | "unknown" | "latin" | "abbr"
    kind_label: str
    suggestion: str
    note: str
    count: int = 1
    context: str = ""
    candidates: list[str] = field(default_factory=list)
    selected: bool = False  # Pre-checked only when suggestion is confident (yo / ortho norm)


def _extract_context(text: str, start: int, end: int, radius: int = 38) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    snippet = text[left:right].replace("\n", " ").strip()
    if left > 0:
        snippet = "…" + snippet
    if right < len(text):
        snippet = snippet + "…"
    return snippet


def _syllable_count(word: str) -> int:
    return sum(1 for ch in word if ch in _RU_VOWELS)


def audit_text_stresses(
    text: str,
    dictionary: dict[str, str] | None = None,
    include_unknown: bool = True,
    include_homographs: bool = True,
    include_yo: bool = True,
    include_latin_abbr: bool = True,
    max_issues: int = 250,
) -> list[StressIssue]:
    """Сканирует текст и находит слова, требующие проверки ударений / «ё» / произношения."""
    if not text or not text.strip():
        return []

    entries = dictionary if dictionary is not None else load_dictionary()
    known_dict_low = {k.lower() for k in entries.keys()}

    morph = _get_morph()
    issues: dict[str, StressIssue] = {}

    for m in _RE_TOKEN.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        if len(raw) < 2:
            continue
        # Already covered by dictionary.json
        if low in known_dict_low:
            continue
        # Already manually stressed with '+' right before vowel
        end = m.end()
        start = m.start()
        if "+" in text[max(0, start - 1) : end]:
            continue

        if low in issues:
            issues[low].count += 1
            continue

        ctx = _extract_context(text, start, end)

        # 1. Missing 'ё' (skip ambiguous ones where plain 'е' is valid unless noted)
        if include_yo and low in MISSING_YO_MAP:
            repl = MISSING_YO_MAP[low]
            if repl == low:
                continue
            if raw[0].isupper():
                repl = repl[0].upper() + repl[1:]
            ambig = low in ("ведро", "небо", "узнает", "все")
            issues[low] = StressIssue(
                word=raw,
                kind="yo",
                kind_label="Буква «ё»",
                suggestion=repl,
                note="Возможный пропуск «ё»" if ambig else "Рекомендуется «ё»",
                count=1,
                context=ctx,
                candidates=[repl],
                selected=not ambig,
            )
            continue

        # 2. Known Russian homographs & orthoepic traps
        if include_homographs and low in HOMOGRAPHS:
            note, cands = HOMOGRAPHS[low]
            cands_cased = [
                (c[0].upper() + c[1:] if raw[0].isupper() and not c.startswith("+") else c)
                for c in cands
            ]
            # Auto-select only unambiguous orthoepic norms (single option)
            is_norm = len(cands_cased) == 1
            issues[low] = StressIssue(
                word=raw,
                kind="homograph",
                kind_label="Омограф / норма",
                suggestion=cands_cased[0],
                note=note,
                count=1,
                context=ctx,
                candidates=cands_cased,
                selected=is_norm,
            )
            continue

        # 3. Latin words & ALL-CAPS abbreviations
        if include_latin_abbr:
            if _RE_LATIN.match(raw) and len(raw) >= 2:
                issues[low] = StressIssue(
                    word=raw,
                    kind="latin",
                    kind_label="Латиница",
                    suggestion=raw,
                    note="Рекомендуется русская транскрипция",
                    count=1,
                    context=ctx,
                    selected=False,
                )
                continue
            if raw.isupper() and _RE_CYR.match(raw) and 2 <= len(raw) <= 6:
                issues[low] = StressIssue(
                    word=raw,
                    kind="abbr",
                    kind_label="Аббревиатура",
                    suggestion=raw,
                    note="Проверьте прочтение аббревиатуры",
                    count=1,
                    context=ctx,
                    selected=False,
                )
                continue

        # 4. Unknown/rare Russian words & proper names (2+ syllables only — monosyllables don't need stress!)
        if include_unknown and _RE_CYR.match(raw) and _syllable_count(raw) >= 2:
            if raw.endswith("-") or raw.startswith("-"):
                continue
            parses = morph.parse(raw)
            if not parses:
                continue
            best = parses[0]
            # Flag words absent from pymorphy3 OpenCorpora dict (rare names, sci-fi terms, neologisms)
            if not best.is_known:
                issues[low] = StressIssue(
                    word=raw,
                    kind="unknown",
                    kind_label="Редкое / имя",
                    suggestion=raw,
                    note="Нет в словаре OpenCorpora — поставьте «+» перед ударной гласной",
                    count=1,
                    context=ctx,
                    selected=False,
                )

    # Sort: high frequency first, then yo/homograph/unknown/latin
    kind_rank = {"yo": 0, "homograph": 1, "latin": 2, "abbr": 3, "unknown": 4}
    result = sorted(issues.values(), key=lambda x: (-x.count, kind_rank.get(x.kind, 9), x.word.lower()))
    return result[:max_issues]


def apply_audit_fixes(
    text: str,
    fixes: list[tuple[str, str]],
    auto_inflect: bool = True,
    save_to_dict: bool = True,
) -> tuple[str, dict[str, str]]:
    """
    Применяет список исправлений (word, replacement) к тексту и опционально
    сохраняет их (со всеми склонениями через pymorphy3) в dictionary.json.
    Возвращает (исправленный_текст, добавленные_правила_словаря).
    """
    added_rules: dict[str, str] = {}
    for src, dst in fixes:
        src = src.strip()
        dst = dst.strip()
        if not src or not dst or src == dst:
            continue
        if auto_inflect:
            inf = generate_inflections(src, dst)
        else:
            inf = {src: dst}
        added_rules.update(inf)

    if save_to_dict and added_rules:
        cur = load_dictionary()
        for k, v in added_rules.items():
            for ex in list(cur.keys()):
                if ex.lower() == k.lower():
                    del cur[ex]
            cur[k] = v
        save_dictionary(cur)

    updated_text = apply_pronunciation(text, engine="silero", dictionary=added_rules) if added_rules else text
    return updated_text, added_rules
