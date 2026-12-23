"""Потоковый движок «Живая читалка» (синтез в реальном времени прямо в ОЗУ, 0 МБ аудиофайлов на диске)."""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sounddevice as sd

from config import BASE_DIR
from engines.piper_engine import PiperEngine
from engines.silero_engine import SileroEngine
from pronunciation import apply_pronunciation

BOOKMARKS_PATH = BASE_DIR / "bookmarks.json"
_RU_VOWELS = set("аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouyAEIOUY")


@dataclass
class ReaderSentence:
    index: int
    text: str
    character: str = ""
    paragraph_break: bool = False
    words: list[tuple[int, int, str]] = field(default_factory=list)  # (start_char, end_char, word)


@dataclass
class ReaderConfig:
    engine: str = "silero"  # "silero" | "piper"
    silero_language: str = "ru"
    silero_model: str = "v5_6_ru"
    silero_speaker: str = "xenia"
    silero_sr: int = 24000
    silero_intensity: int = 3
    silero_pitch: str = "medium"
    silero_threads: int = 4
    piper_model: str = "ru_RU-irina-medium"
    piper_speaker_id: int | None = None
    piper_length_scale: float = 1.0
    volume: float = 1.0
    pause_ms: int = 220
    output_device: int | None = None
    use_project_cast: bool = False
    project_cast: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class _AudioPacket:
    generation: int
    sent_idx: int
    character: str
    audio: np.ndarray
    sample_rate: int
    # List of (start_sec, end_sec, word_idx) aligned to trimmed speech region
    word_timings: list[tuple[float, float, int]]


def _extract_words(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^\s]+", text)]


def split_text_to_sentences(text: str, max_len: int = 340) -> list[ReaderSentence]:
    """Разбивает текст на предложения/короткие фразы для быстрого старта и плавной подсветки."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n+", cleaned) if p.strip()]
    sentences: list[ReaderSentence] = []
    idx = 0

    for p_num, para in enumerate(paragraphs):
        raw_parts = re.split(r"(?<=[.!?…])\s+(?=[«\"—–A-ZА-ЯЁ0-9])", para)
        first_in_para = True
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            # Split extra-long sentences by commas/semicolons so first audio arrives fast (<0.3s)
            chunks: list[str] = []
            if len(part) > max_len:
                sub = ""
                for piece in re.split(r"(?<=[,;:])\s+", part):
                    if len(sub) + len(piece) + 1 <= max_len:
                        sub = f"{sub} {piece}".strip()
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = piece
                if sub:
                    chunks.append(sub)
            else:
                chunks = [part]

            for ch in chunks:
                if not re.search(r"[А-Яа-яЁёA-Za-z0-9]", ch):
                    continue
                sentences.append(
                    ReaderSentence(
                        index=idx,
                        text=ch,
                        paragraph_break=(first_in_para and p_num > 0),
                        words=_extract_words(ch),
                    )
                )
                first_in_para = False
                idx += 1

    return sentences


def sentences_from_project_dict(data: dict[str, Any]) -> tuple[list[ReaderSentence], dict[str, dict[str, Any]]]:
    """Загружает реплики и роли из проекта аудиокниги (.json) для потоковой многоголосой читалки."""
    cast = data.get("characters") or {}
    raw_segs = data.get("segments") or []
    sentences: list[ReaderSentence] = []
    idx = 0
    for seg in raw_segs:
        txt = str(seg.get("text", "")).strip()
        char = str(seg.get("character", "")).strip()
        if not txt or not re.search(r"[А-Яа-яЁёA-Za-z0-9]", txt):
            continue
        sentences.append(
            ReaderSentence(
                index=idx,
                text=txt,
                character=char,
                paragraph_break=True,
                words=_extract_words(txt),
            )
        )
        idx += 1
    return sentences, cast


def compute_word_timings(
    audio: np.ndarray,
    sample_rate: int,
    words: list[tuple[int, int, str]],
) -> list[tuple[float, float, int]]:
    """
    Вычисляет таймкоды слов относительно реальной области речи (с отсечением тишины по краям)
    и взвешиванием по числу слогов + паузам на знаках препинания.
    """
    if audio.size == 0 or not words:
        return []
    total_dur = len(audio) / max(1, sample_rate)

    # Detect speech start/end via short RMS envelope (15 ms window)
    win = max(1, int(sample_rate * 0.015))
    abs_a = np.abs(audio)
    peak = float(np.max(abs_a)) if abs_a.size else 0.0
    if peak < 1e-4:
        speech_start, speech_end = 0.0, total_dur
    else:
        thresh = max(0.008, peak * 0.04)
        idx_active = np.where(abs_a > thresh)[0]
        if idx_active.size > 0:
            speech_start = max(0.0, (int(idx_active[0]) - win) / sample_rate)
            speech_end = min(total_dur, (int(idx_active[-1]) + win) / sample_rate)
        else:
            speech_start, speech_end = 0.0, total_dur

    span = max(0.05, speech_end - speech_start)

    weights: list[float] = []
    for _, _, w in words:
        sylls = sum(1 for ch in w if ch in _RU_VOWELS)
        base = max(0.8, sylls * 1.15 + max(0, len(w) - 2) * 0.14)
        # Trailing punctuation adds slight pause weight
        if w.endswith((".", "!", "?", "…")):
            base += 1.4
        elif w.endswith((",", ";", ":", "—", "–")):
            base += 0.9
        weights.append(base)

    wsum = sum(weights) or 1.0
    timings: list[tuple[float, float, int]] = []
    cur = speech_start
    for i, wt in enumerate(weights):
        dur = span * (wt / wsum)
        end = min(speech_end, cur + dur) if i < len(weights) - 1 else speech_end
        timings.append((cur, end, i))
        cur = end
    return timings


# ------------------------------------------------------------------
# Bookmarks persistence (tiny JSON, ZERO audio files!)
# ------------------------------------------------------------------
def load_bookmarks() -> dict[str, Any]:
    if not BOOKMARKS_PATH.exists():
        return {}
    try:
        data = json.loads(BOOKMARKS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_bookmark(source_key: str, sent_index: int) -> None:
    if not source_key:
        return
    data = load_bookmarks()
    data[source_key] = {"sent_index": int(sent_index), "ts": time.time()}
    try:
        BOOKMARKS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def get_bookmark(source_key: str) -> int:
    if not source_key:
        return 0
    item = load_bookmarks().get(source_key)
    if isinstance(item, dict):
        return int(item.get("sent_index", 0))
    return 0


# ------------------------------------------------------------------
# Real-time Producer-Consumer Streaming Engine (RAM ONLY)
# ------------------------------------------------------------------
class LiveReaderEngine:
    """
    Потоковый синтез предложений прямо в ОЗУ (буфер maxsize=2..3) параллельно
    с воспроизведением через sounddevice и сигналами подсветки слов.
    """

    def __init__(
        self,
        silero: SileroEngine,
        piper: PiperEngine,
        on_sentence: Callable[[int, str], None] | None = None,
        on_word: Callable[[int, int], None] | None = None,
        on_buffer: Callable[[int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.silero = silero
        self.piper = piper
        self.on_sentence = on_sentence
        self.on_word = on_word
        self.on_buffer = on_buffer
        self.on_status = on_status
        self.on_finished = on_finished
        self.on_error = on_error

        self.sentences: list[ReaderSentence] = []
        self.config = ReaderConfig()
        self.source_key: str = ""

        self._lock = threading.Lock()
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = running, clear = paused
        self._stop_event = threading.Event()
        self._generation = 0
        self._current_idx = 0
        self._buffer: queue.Queue[_AudioPacket] = queue.Queue(maxsize=3)
        self._synth_thread: threading.Thread | None = None
        self._play_thread: threading.Thread | None = None

        self.is_running = False
        self.is_paused = False

    def set_document(
        self,
        sentences: list[ReaderSentence],
        source_key: str = "",
    ) -> None:
        self.stop()
        self.sentences = sentences
        self.source_key = source_key
        self._current_idx = 0

    def update_config(self, cfg: ReaderConfig) -> None:
        with self._lock:
            self.config = cfg

    @property
    def current_index(self) -> int:
        return self._current_idx

    def _clear_buffer(self) -> None:
        while True:
            try:
                self._buffer.get_nowait()
            except queue.Empty:
                break
        if self.on_buffer:
            self.on_buffer(0)

    def start(self, start_index: int = 0) -> None:
        if not self.sentences:
            return
        self.stop()
        start_index = max(0, min(len(self.sentences) - 1, int(start_index)))
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._current_idx = start_index
            self._stop_event.clear()
            self._pause_event.set()
            self.is_running = True
            self.is_paused = False
        self._clear_buffer()

        self._synth_thread = threading.Thread(
            target=self._producer_loop, args=(gen, start_index), daemon=True
        )
        self._play_thread = threading.Thread(
            target=self._consumer_loop, args=(gen,), daemon=True
        )
        self._synth_thread.start()
        self._play_thread.start()

    def seek(self, target_index: int) -> None:
        """Мгновенный переход к выбранному предложению со сбросом ОЗУ-буфера."""
        self.start(target_index)

    def toggle_pause(self) -> bool:
        if not self.is_running:
            return False
        if self.is_paused:
            self.is_paused = False
            self._pause_event.set()
            if self.on_status:
                self.on_status("Воспроизведение...")
        else:
            self.is_paused = True
            self._pause_event.clear()
            if self.on_status:
                self.on_status("Пауза")
        return self.is_paused

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            self._stop_event.set()
            self._pause_event.set()
            self.is_running = False
            self.is_paused = False
        self._clear_buffer()
        if self._play_thread and self._play_thread.is_alive() and self._play_thread is not threading.current_thread():
            self._play_thread.join(timeout=0.8)
        if self._synth_thread and self._synth_thread.is_alive() and self._synth_thread is not threading.current_thread():
            self._synth_thread.join(timeout=0.8)
        if self.on_buffer:
            self.on_buffer(0)

    def _synthesize_one(self, sent: ReaderSentence, cfg: ReaderConfig) -> tuple[np.ndarray, int]:
        # Live dictionary substitution (stress marks + replacements)
        text = sent.text
        if cfg.engine == "silero":
            text = apply_pronunciation(text, engine="silero")
            speaker = cfg.silero_speaker
            intensity = cfg.silero_intensity
            if cfg.use_project_cast and sent.character and sent.character in cfg.project_cast:
                cv = cfg.project_cast[sent.character]
                speaker = str(cv.get("speaker") or speaker)
                intensity = int(cv.get("intensity") or intensity)
            use_ssml = cfg.silero_pitch in ("x-low", "low", "high", "x-high")
            return self.silero.synthesize(
                text=text,
                language=cfg.silero_language,
                model_name=cfg.silero_model,
                speaker=speaker,
                sample_rate=cfg.silero_sr,
                intensity=intensity,
                ssml_mode=use_ssml,
                ssml_wrap_auto=use_ssml,
                ssml_pitch=cfg.silero_pitch,
                chunk_silence=0.08,
                cpu_threads=cfg.silero_threads,
                use_dictionary=False,  # already applied above
            )
        else:
            text = apply_pronunciation(text, engine="piper")
            return self.piper.synthesize(
                text=text,
                model_key=cfg.piper_model,
                speaker_id=cfg.piper_speaker_id,
                length_scale=cfg.piper_length_scale,
                sentence_silence=0.1,
                volume=1.0,
                normalize_audio=True,
                use_dictionary=False,
            )

    def _producer_loop(self, gen: int, start_idx: int) -> None:
        idx = start_idx
        total = len(self.sentences)
        while idx < total and not self._stop_event.is_set() and gen == self._generation:
            sent = self.sentences[idx]
            with self._lock:
                cfg = ReaderConfig(**self.config.__dict__)
            try:
                audio, sr = self._synthesize_one(sent, cfg)
            except Exception as exc:
                if gen == self._generation and not self._stop_event.is_set():
                    if self.on_error:
                        self.on_error(f"Ошибка синтеза предл. {idx + 1}: {exc}")
                break

            if self._stop_event.is_set() or gen != self._generation:
                break

            timings = compute_word_timings(audio, sr, sent.words)
            pkt = _AudioPacket(
                generation=gen,
                sent_idx=idx,
                character=sent.character,
                audio=audio,
                sample_rate=sr,
                word_timings=timings,
            )

            # Bounded wait so stop/seek stays instantaneous
            while not self._stop_event.is_set() and gen == self._generation:
                try:
                    self._buffer.put(pkt, timeout=0.1)
                    if self.on_buffer:
                        self.on_buffer(self._buffer.qsize())
                    break
                except queue.Full:
                    continue
            idx += 1

    def _consumer_loop(self, gen: int) -> None:
        total = len(self.sentences)
        stream: sd.OutputStream | None = None
        stream_sr = 0
        stream_dev: int | None = None
        last_sent_played = -1

        try:
            while not self._stop_event.is_set() and gen == self._generation:
                self._pause_event.wait(timeout=0.1)
                if not self._pause_event.is_set():
                    continue

                try:
                    pkt = self._buffer.get(timeout=0.1)
                except queue.Empty:
                    if last_sent_played >= total - 1:
                        break
                    # Check if producer finished naturally
                    if self._synth_thread and not self._synth_thread.is_alive():
                        break
                    continue

                if pkt.generation != gen or self._stop_event.is_set():
                    continue
                if self.on_buffer:
                    self.on_buffer(self._buffer.qsize())

                self._current_idx = pkt.sent_idx
                save_bookmark(self.source_key, pkt.sent_idx)
                if self.on_sentence:
                    self.on_sentence(pkt.sent_idx, pkt.character)

                with self._lock:
                    vol = float(self.config.volume)
                    pause_ms = int(self.config.pause_ms)
                    dev = self.config.output_device

                # Re-open audio stream only if sample rate or device changed
                if stream is None or stream_sr != pkt.sample_rate or stream_dev != dev:
                    if stream is not None:
                        try:
                            stream.stop()
                            stream.close()
                        except Exception:
                            pass
                    stream = sd.OutputStream(
                        samplerate=pkt.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=dev,
                    )
                    stream.start()
                    stream_sr = pkt.sample_rate
                    stream_dev = dev

                audio = pkt.audio
                if abs(vol - 1.0) > 0.02:
                    audio = np.clip(audio * vol, -1.0, 1.0).astype(np.float32)

                block = max(256, int(pkt.sample_rate * 0.04))  # 40 ms chunks -> crisp word highlight
                pos = 0
                n = len(audio)
                last_word_idx = -1
                t_ptr = 0
                timings = pkt.word_timings

                while pos < n and not self._stop_event.is_set() and gen == self._generation:
                    if not self._pause_event.is_set():
                        self._pause_event.wait(timeout=0.1)
                        continue
                    cur_sec = pos / max(1, pkt.sample_rate)
                    while t_ptr < len(timings) and cur_sec >= timings[t_ptr][1]:
                        t_ptr += 1
                    if t_ptr < len(timings) and timings[t_ptr][2] != last_word_idx:
                        last_word_idx = timings[t_ptr][2]
                        if self.on_word:
                            self.on_word(pkt.sent_idx, last_word_idx)

                    chunk = audio[pos : pos + block].reshape(-1, 1)
                    stream.write(chunk)
                    pos += len(chunk)

                # Brief silent gap between sentences
                if pause_ms > 0 and not self._stop_event.is_set() and gen == self._generation:
                    gap = np.zeros((int(pkt.sample_rate * pause_ms / 1000.0), 1), dtype=np.float32)
                    stream.write(gap)

                last_sent_played = pkt.sent_idx
                # Explicitly release RAM for played PCM packet
                del pkt

        except Exception as exc:
            if gen == self._generation and not self._stop_event.is_set():
                if self.on_error:
                    self.on_error(str(exc))
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            if gen == self._generation:
                self.is_running = False
                self.is_paused = False
                if self.on_finished and not self._stop_event.is_set():
                    self.on_finished()
