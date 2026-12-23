"""Движок многоголосой озвучки книг (аудиокнига по ролям) для Silero CPU."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from audio_io import export_audio, find_ffmpeg
from engines.silero_engine import SileroEngine
from file_loader import load_text_file

NARRATOR_NAME = "Автор (Рассказчик)"
DIALOGUE_UNKNOWN = "Диалог (неизвестный)"

# Глаголы речи для автоопределения говорящего в русских книгах
_SPEECH_VERBS = (
    r"сказал[аи]?|ответил[аи]?|спросил[аи]?|произнес(?:ла|ли)?|произнёс|"
    r"крикнул[аи]?|закричал[аи]?|прошептал[аи]?|шепнул[аи]?|пробормотал[аи]?|"
    r"воскликнул[аи]?|заметил[аи]?|добавил[аи]?|продолжил[аи]?|возразил[аи]?|"
    r"вздохнул[аи]?|усмехнул(?:ся|ась|ись)|улыбнул(?:ся|ась|ись)|засмеял(?:ся|ась|ись)|"
    r"проговорил[аи]?|вымолвил[аи]?|буркнул[аи]?|рявкнул[аи]?|пояснил[аи]?|"
    r"сообщил[аи]?|подтвердил[аи]?|отозвал(?:ся|ась|ись)|перебил[аи]?|позвал[аи]?|"
    r"поинтересовал(?:ся|ась|ись)|протянул[аи]?|одернул[аи]?|одёрнул[аи]?|"
    r"заявил[аи]?|объяснил[аи]?|кивнул[аи]?|попросил[аи]?|приказал[аи]?|велел[аи]?"
)

_RE_ATTRIB_AFTER = re.compile(
    rf"^(?:{_SPEECH_VERBS})\s+([А-ЯЁ][а-яё\-]+)(?:\s+([А-ЯЁ][а-яё\-]+))?",
    re.UNICODE,
)
_RE_ATTRIB_NAME_FIRST = re.compile(
    rf"^([А-ЯЁ][а-яё\-]+)\s+(?:[а-яё]+\s+){{0,2}}(?:{_SPEECH_VERBS})\b",
    re.UNICODE,
)
_RE_TAG_LINE = re.compile(
    r"^\s*(?:\[([^\[\]]{1,40})\]|([A-Za-zА-Яа-яЁё0-9 _\-]{1,35}))\s*:\s*(.+)$",
    re.UNICODE,
)
_RE_DASH_START = re.compile(r"^\s*[—–\-]\s+")
# Direct speech split: split ONLY at real attribution dashes (", — сказал..." / "! — ответила...")
_RE_AUTHOR_SPLIT = re.compile(r"(?<=[,!?…])\s*[—–]\s+(?=[а-яё])")
_RE_QUOTED = re.compile(r"«([^»]{2,})»")

# Heuristic Russian female name endings for auto-voice assignment
_FEMALE_HINT_WORDS = {
    "мама", "мать", "бабушка", "сестра", "дочь", "жена", "девушка", "женщина",
    "девочка", "дама", "тётя", "тетя", "подруга", "хозяйка", "невеста", "королева",
    "принцесса", "она",
}
_MALE_HINT_WORDS = {
    "папа", "отец", "дед", "дедушка", "брат", "сын", "муж", "парень", "мужчина",
    "мальчик", "дядя", "друг", "хозяин", "король", "принц", "капитан", "доктор",
    "майор", "полковник", "инспектор", "он",
}

_STOP_NAMES = {
    "Он", "Она", "Они", "Оно", "Мы", "Вы", "Я", "Ты", "Но", "Да", "Нет",
    "И", "А", "В", "На", "По", "Не", "Ни", "Так", "Вот", "Там", "Тут",
    "Тогда", "Потом", "Вдруг", "Снова", "Сразу", "Тихо", "Громко", "Быстро",
    "Медленно", "Устало", "Смущённо", "Смущенно", "Весело", "Грустно", "Строго",
    "Сердито", "Холодно", "Тепло", "Осторожно", "Резко", "Спокойно",
}


def _guess_gender(name: str) -> str:
    low = name.strip().lower()
    if low in _FEMALE_HINT_WORDS:
        return "f"
    if low in _MALE_HINT_WORDS:
        return "m"
    if low.endswith(("а", "я")) and low not in ("илья", "никита", "савва", "лука", "фома", "кузьма", "дядя", "папа", "дедушка", "мужчина"):
        return "f"
    return "m"


def _detect_speaker_from_attribution(author_text: str) -> str | None:
    s = author_text.strip(" ,.!?:;—–-")
    if not s:
        return None
    m1 = _RE_ATTRIB_AFTER.match(s)
    if m1:
        cand = m1.group(1)
        if cand not in _STOP_NAMES and len(cand) >= 2:
            return cand
    m2 = _RE_ATTRIB_NAME_FIRST.match(s)
    if m2:
        cand = m2.group(1)
        if cand not in _STOP_NAMES and len(cand) >= 2:
            return cand
    # Also check lowercase role words: "сказала девушка", "ответил капитан"
    m_role = re.search(
        rf"(?:{_SPEECH_VERBS})\s+([а-яё]{{3,20}})",
        s.lower(),
    )
    if m_role:
        word = m_role.group(1)
        if word in _FEMALE_HINT_WORDS or word in _MALE_HINT_WORDS:
            if word not in ("он", "она"):
                return word.capitalize()
    return None


@dataclass
class CharacterVoice:
    name: str
    speaker: str = "xenia"
    intensity: int = 3
    speed: float = 1.0  # FFmpeg atempo (0.6..1.8)
    pitch_semitones: float = 0.0  # (-8..+8)
    pause_after_ms: int = 250
    sample_rate: int = 0  # 0 = use global book SR


@dataclass
class BookSegment:
    character: str
    text: str
    pause_after_ms: int | None = None


@dataclass
class AudiobookProject:
    source_path: str = ""
    title: str = "audiobook"
    parse_mode: str = "auto"  # "auto" | "tags" | "single"
    segments: list[BookSegment] = field(default_factory=list)
    characters: dict[str, CharacterVoice] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "title": self.title,
            "parse_mode": self.parse_mode,
            "characters": {k: asdict(v) for k, v in self.characters.items()},
            "segments": [asdict(s) for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AudiobookProject":
        chars: dict[str, CharacterVoice] = {}
        for k, v in (data.get("characters") or {}).items():
            chars[k] = CharacterVoice(**v)
        segs = [BookSegment(**s) for s in (data.get("segments") or [])]
        return cls(
            source_path=str(data.get("source_path", "")),
            title=str(data.get("title", "audiobook")),
            parse_mode=str(data.get("parse_mode", "auto")),
            segments=segs,
            characters=chars,
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "AudiobookProject":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def count_by_character(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self.segments:
            counts[s.character] = counts.get(s.character, 0) + 1
        return counts


def auto_assign_voices(
    characters: dict[str, CharacterVoice],
    available_speakers: list[str],
) -> None:
    """Умно распределяет доступные голоса Silero между автором и персонажами."""
    if not available_speakers:
        return
    # Known Silero v3/v4/v5 RU speaker genders
    female_known = {"xenia", "baya", "kseniya", "irina", "natasha", "ru_zhadyra", "ru_diana"}
    male_known = {"aidar", "eugene", "ruslan", "ru_eduard", "ru_artur"}

    females = [s for s in available_speakers if s.lower() in female_known]
    males = [s for s in available_speakers if s.lower() in male_known]
    if not females:
        females = list(available_speakers)
    if not males:
        males = list(available_speakers)

    # Narrator defaults to xenia / aidar / first speaker
    f_idx = 0
    m_idx = 0
    if NARRATOR_NAME in characters:
        pref = "aidar" if "aidar" in available_speakers else ("eugene" if "eugene" in available_speakers else available_speakers[0])
        characters[NARRATOR_NAME].speaker = pref
        characters[NARRATOR_NAME].pitch_semitones = 0.0
        characters[NARRATOR_NAME].speed = 1.0
        characters[NARRATOR_NAME].pause_after_ms = 350
        # Avoid giving the first character the exact same voice as the narrator
        if pref in males and len(males) > 1:
            males = [s for s in males if s != pref] + [pref]
        if pref in females and len(females) > 1:
            females = [s for s in females if s != pref] + [pref]

    for name, cv in characters.items():
        if name == NARRATOR_NAME:
            continue
        g = _guess_gender(name)
        if g == "f":
            sp = females[f_idx % len(females)]
            # Slightly offset pitch if cycling past available voices
            cycle = f_idx // len(females)
            cv.speaker = sp
            cv.pitch_semitones = float([0.0, 1.5, -1.5, 2.5, -2.5][cycle % 5])
            f_idx += 1
        else:
            sp = males[m_idx % len(males)]
            cycle = m_idx // len(males)
            cv.speaker = sp
            cv.pitch_semitones = float([0.0, -1.5, 1.5, -2.5, 2.5][cycle % 5])
            m_idx += 1
        cv.pause_after_ms = 220


def clean_book_text(text: str) -> str:
    """Нормализует типографику книги для более естественной озвучки."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = text.replace("\u200b", "")
    # Normalize spaced hyphens / bullets? Keep line-leading dashes!
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def parse_book_text(
    text: str,
    mode: str = "auto",
    available_speakers: list[str] | None = None,
    title: str = "audiobook",
    source_path: str = "",
) -> AudiobookProject:
    """Разбивает текст книги на реплики с автоопределением персонажей."""
    cleaned = clean_book_text(text)
    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    segments: list[BookSegment] = []

    if mode == "single":
        for ln in lines:
            segments.append(BookSegment(character=NARRATOR_NAME, text=ln))

    elif mode == "tags":
        cur_char = NARRATOR_NAME
        for ln in lines:
            m = _RE_TAG_LINE.match(ln)
            if m:
                raw_name = (m.group(1) or m.group(2) or "").strip()
                body = m.group(3).strip()
                if raw_name and body and len(raw_name) <= 35:
                    cur_char = raw_name
                    segments.append(BookSegment(character=cur_char, text=body))
                    continue
            segments.append(BookSegment(character=cur_char, text=ln))

    else:
        # Auto mode: Russian direct speech ("— Реплика, — сказал Иван.") + «цитаты»
        last_two_speakers: list[str] = []
        for ln in lines:
            # Explicit tag line inside book (strict: 1-2 words, capitalized, e.g. "Иван:" or "[Капитан Иван]:")
            m_tag = _RE_TAG_LINE.match(ln)
            if m_tag and not ln.startswith(("—", "–", "-")):
                raw_name = (m_tag.group(1) or m_tag.group(2) or "").strip()
                body = m_tag.group(3).strip()
                words = raw_name.split()
                is_bracketed = m_tag.group(1) is not None
                looks_like_name = (
                    is_bracketed
                    or (1 <= len(words) <= 2 and words[0][0].isupper() and all(w.isalpha() for w in words))
                )
                if (
                    raw_name
                    and body
                    and looks_like_name
                    and not raw_name.isdigit()
                    and raw_name.lower() not in ("http", "https", "глава", "часть", "эпилог", "пролог", "примечание", "письмо")
                ):
                    segments.append(BookSegment(character=raw_name, text=body))
                    if raw_name not in last_two_speakers[-1:]:
                        last_two_speakers.append(raw_name)
                    continue

            if _RE_DASH_START.match(ln):
                body = _RE_DASH_START.sub("", ln).strip()
                parts = _RE_AUTHOR_SPLIT.split(body)
                # Build alternating speech / author parts
                detected_name: str | None = None
                for idx, part in enumerate(parts):
                    if idx % 2 == 1:
                        cand = _detect_speaker_from_attribution(part)
                        if cand:
                            detected_name = cand
                            break
                if detected_name:
                    speaker_label = detected_name
                    if not last_two_speakers or last_two_speakers[-1] != speaker_label:
                        last_two_speakers.append(speaker_label)
                elif len(last_two_speakers) >= 2:
                    # Simple alternating two-character dialogue heuristic
                    speaker_label = last_two_speakers[-2]
                    last_two_speakers.append(speaker_label)
                elif len(last_two_speakers) == 1:
                    speaker_label = last_two_speakers[0]
                else:
                    speaker_label = DIALOGUE_UNKNOWN

                for idx, part in enumerate(parts):
                    p = part.strip(" ,")
                    if not p or not re.search(r"[А-Яа-яЁёA-Za-z0-9]", p):
                        continue
                    char = speaker_label if (idx % 2 == 0) else NARRATOR_NAME
                    segments.append(BookSegment(character=char, text=p))
            else:
                # Check if narration introduces someone + quoted speech «...»
                q_matches = list(_RE_QUOTED.finditer(ln))
                if q_matches and len(q_matches) == 1:
                    q = q_matches[0]
                    before = ln[: q.start()].strip()
                    quoted = q.group(1).strip()
                    after = ln[q.end() :].strip()
                    # Only split quotes if it looks like spoken dialogue (has attribution or !/?)
                    cand = _detect_speaker_from_attribution(after) or _detect_speaker_from_attribution(before)
                    if cand or any(ch in quoted for ch in "!?"):
                        if before:
                            segments.append(BookSegment(character=NARRATOR_NAME, text=before))
                        sp = cand or (last_two_speakers[-1] if last_two_speakers else DIALOGUE_UNKNOWN)
                        segments.append(BookSegment(character=sp, text=quoted))
                        if after:
                            segments.append(BookSegment(character=NARRATOR_NAME, text=after))
                        continue
                segments.append(BookSegment(character=NARRATOR_NAME, text=ln))

    # Build character dictionary preserving encounter order
    chars: dict[str, CharacterVoice] = {}
    for seg in segments:
        if seg.character not in chars:
            chars[seg.character] = CharacterVoice(name=seg.character)

    if available_speakers:
        auto_assign_voices(chars, available_speakers)

    return AudiobookProject(
        source_path=source_path,
        title=title,
        parse_mode=mode,
        segments=segments,
        characters=chars,
    )


def parse_book_file(
    file_path: str | Path,
    mode: str = "auto",
    available_speakers: list[str] | None = None,
) -> AudiobookProject:
    p = Path(file_path)
    text = load_text_file(p)
    return parse_book_text(
        text,
        mode=mode,
        available_speakers=available_speakers,
        title=p.stem,
        source_path=str(p),
    )


def _apply_char_fx(
    audio: np.ndarray,
    sample_rate: int,
    speed: float,
    pitch_semitones: float,
) -> np.ndarray:
    """Применяет индивидуальный темп и тон персонажа через FFmpeg."""
    if abs(speed - 1.0) <= 0.02 and abs(pitch_semitones) <= 0.05:
        return audio
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return audio

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_in, \
         tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf_out:
        in_path = Path(tf_in.name)
        out_path = Path(tf_out.name)
    try:
        sf.write(str(in_path), np.clip(audio, -1.0, 1.0).astype(np.float32), sample_rate, subtype="FLOAT")
        filters: list[str] = []
        if abs(pitch_semitones) > 0.05:
            ratio = 2.0 ** (pitch_semitones / 12.0)
            filters.append(f"asetrate={int(round(sample_rate * ratio))}")
            filters.append(f"aresample={sample_rate}")
            comp = 1.0 / ratio
            while comp > 2.0:
                filters.append("atempo=2.0")
                comp /= 2.0
            while comp < 0.5:
                filters.append("atempo=0.5")
                comp /= 0.5
            if abs(comp - 1.0) > 0.005:
                filters.append(f"atempo={comp:.4f}")
        s = float(speed)
        while s > 2.0:
            filters.append("atempo=2.0")
            s /= 2.0
        while s < 0.5:
            filters.append("atempo=0.5")
            s /= 0.5
        if abs(s - 1.0) > 0.005:
            filters.append(f"atempo={s:.4f}")

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(in_path),
            "-af", ",".join(filters),
            "-ar", str(sample_rate), "-ac", "1",
            "-c:a", "pcm_f32le", str(out_path),
        ]
        subprocess.run(cmd, check=True, creationflags=creationflags)
        res, _ = sf.read(str(out_path), dtype="float32")
        return res
    except Exception:
        return audio
    finally:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)


def synthesize_segment(
    engine: SileroEngine,
    segment: BookSegment,
    char_voice: CharacterVoice,
    language: str,
    model_name: str,
    sample_rate: int = 48000,
    put_accent: bool = True,
    put_yo: bool = True,
    put_stress_homo: bool = True,
    put_yo_homo: bool = True,
    stress_single_vowel: bool = True,
    cpu_threads: int = 4,
) -> tuple[np.ndarray, int]:
    """Синтезирует одну реплику указанным голосом Silero с индивидуальным тоном/темпом."""
    eff_sr = char_voice.sample_rate if char_voice.sample_rate > 0 else sample_rate
    audio, sr = engine.synthesize(
        text=segment.text,
        language=language,
        model_name=model_name,
        speaker=char_voice.speaker,
        sample_rate=eff_sr,
        put_accent=put_accent,
        put_yo=put_yo,
        put_stress_homo=put_stress_homo,
        put_yo_homo=put_yo_homo,
        stress_single_vowel=stress_single_vowel,
        intensity=char_voice.intensity,
        chunk_silence=0.12,
        cpu_threads=cpu_threads,
    )
    audio = _apply_char_fx(audio, sr, char_voice.speed, char_voice.pitch_semitones)
    return audio, sr


def render_audiobook(
    project: AudiobookProject,
    engine: SileroEngine,
    output_path: str | Path,
    language: str = "ru",
    model_name: str = "v5_6_ru",
    sample_rate: int = 48000,
    put_accent: bool = True,
    put_yo: bool = True,
    put_stress_homo: bool = True,
    put_yo_homo: bool = True,
    stress_single_vowel: bool = True,
    cpu_threads: int = 4,
    fmt: str = "mp3",
    bitrate: str = "192k",
    normalize: bool = True,
    save_parts_dir: str | Path | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Path:
    """Рендерит всю многоголосую аудиокнигу и сохраняет итоговый файл (и опционально реплики)."""
    if not project.segments:
        raise ValueError("Нет реплик для озвучки.")

    engine.load(language, model_name, cpu_threads=cpu_threads)
    parts_dir = Path(save_parts_dir) if save_parts_dir else None
    if parts_dir:
        parts_dir.mkdir(parents=True, exist_ok=True)

    # Stream directly to a temporary float32 WAV on disk so even 10-hour books use low RAM!
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        master_wav = Path(tf.name)

    total = len(project.segments)
    t0 = time.time()
    try:
        with sf.SoundFile(
            str(master_wav), mode="w", samplerate=sample_rate, channels=1, subtype="FLOAT", format="WAV"
        ) as writer:
            for idx, seg in enumerate(project.segments):
                if cancel_check and cancel_check():
                    raise RuntimeError("Сборка аудиокниги отменена.")
                txt = seg.text.strip()
                if not txt or not re.search(r"[А-Яа-яЁёA-Za-z0-9]", txt):
                    continue
                cv = project.characters.get(seg.character) or CharacterVoice(name=seg.character)

                elapsed = max(0.01, time.time() - t0)
                eta_str = ""
                if idx > 0:
                    avg = elapsed / idx
                    rem = int(avg * (total - idx))
                    m, s = divmod(rem, 60)
                    eta_str = f" • осталось ~{m:02d}:{s:02d}"

                if progress_cb:
                    pct = int(idx * 94 / max(1, total))
                    short = txt[:38] + ("…" if len(txt) > 38 else "")
                    progress_cb(
                        pct,
                        f"[{idx + 1}/{total}] {seg.character} ({cv.speaker}): «{short}»{eta_str}",
                    )

                audio, sr = synthesize_segment(
                    engine=engine,
                    segment=seg,
                    char_voice=cv,
                    language=language,
                    model_name=model_name,
                    sample_rate=sample_rate,
                    put_accent=put_accent,
                    put_yo=put_yo,
                    put_stress_homo=put_stress_homo,
                    put_yo_homo=put_yo_homo,
                    stress_single_vowel=stress_single_vowel,
                    cpu_threads=cpu_threads,
                )
                if sr != sample_rate:
                    import soxr

                    audio = soxr.resample(audio, sr, sample_rate)

                if parts_dir is not None:
                    safe_name = re.sub(r'[<>:"/\\|?*]', "_", seg.character)[:25]
                    sf.write(str(parts_dir / f"{idx + 1:04d}_{safe_name}.wav"), audio, sample_rate)

                writer.write(np.clip(audio, -1.0, 1.0).astype(np.float32))

                pause_ms = seg.pause_after_ms if seg.pause_after_ms is not None else cv.pause_after_ms
                if pause_ms > 0 and idx < total - 1:
                    gap = np.zeros(int(sample_rate * (pause_ms / 1000.0)), dtype=np.float32)
                    writer.write(gap)

        if progress_cb:
            progress_cb(96, f"Финальный экспорт в {out.name}...")

        final_data, final_sr = sf.read(str(master_wav), dtype="float32")
        saved = export_audio(
            final_data,
            final_sr,
            out,
            fmt=fmt,
            bitrate=bitrate,
            normalize=normalize,
        )
        if progress_cb:
            progress_cb(100, f"Аудиокнига готова: {saved.name}")
        return saved
    finally:
        master_wav.unlink(missing_ok=True)
