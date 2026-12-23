"""Модуль аудио: сохранение в разные форматы, постобработка FFmpeg, воспроизведение, микрофон и STT."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

from config import VOSK_MODELS_DIR

EXPORT_FORMATS = [
    ("wav", "WAV (без сжатия PCM)"),
    ("mp3", "MP3 (универсальный)"),
    ("ogg", "OGG Vorbis"),
    ("flac", "FLAC (lossless сжатие)"),
    ("m4a", "M4A / AAC"),
    ("aac", "AAC"),
    ("opus", "OPUS (малый размер)"),
]

BITRATE_OPTIONS = ["64k", "96k", "128k", "160k", "192k", "256k", "320k"]
WAV_SUBTYPES = [
    ("PCM_16", "16-bit PCM"),
    ("PCM_24", "24-bit PCM"),
    ("FLOAT", "32-bit Float"),
]
SAMPLE_RATE_OPTIONS = [
    (0, "Как у модели"),
    (8000, "8 000 Гц"),
    (16000, "16 000 Гц"),
    (22050, "22 050 Гц"),
    (24000, "24 000 Гц"),
    (44100, "44 100 Гц"),
    (48000, "48 000 Гц"),
]


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    # Fallback common winget location
    win_candidates = list(
        Path(os.environ.get("LOCALAPPDATA", "")).glob(
            "Microsoft/WinGet/Packages/Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe"
        )
    )
    if win_candidates:
        return str(win_candidates[0])
    return None


def list_audio_devices() -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Возвращает (input_devices, output_devices) в виде [(index, display_name)]."""
    inputs: list[tuple[int, str]] = []
    outputs: list[tuple[int, str]] = []
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        for idx, dev in enumerate(devices):
            api_name = ""
            try:
                api_name = hostapis[dev["hostapi"]]["name"]
            except Exception:
                pass
            # Filter out duplicate exotic WDM-KS if huge, keep clean MME / DirectSound / WASAPI
            label = f"{dev['name']} ({api_name})" if api_name else dev["name"]
            if dev.get("max_input_channels", 0) > 0:
                inputs.append((idx, label))
            if dev.get("max_output_channels", 0) > 0:
                outputs.append((idx, label))
    except Exception:
        pass
    return inputs, outputs


def _build_atempo_chain(speed: float) -> list[str]:
    """FFmpeg atempo supports 0.5..2.0 per stage; chain for extreme speeds."""
    filters: list[str] = []
    s = float(speed)
    while s > 2.0:
        filters.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        filters.append("atempo=0.5")
        s /= 0.5
    if abs(s - 1.0) > 0.005:
        filters.append(f"atempo={s:.4f}")
    return filters


def export_audio(
    audio: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
    fmt: str = "wav",
    bitrate: str = "192k",
    wav_subtype: str = "PCM_16",
    target_sample_rate: int = 0,
    channels: int = 1,
    normalize: bool = False,
    post_speed: float = 1.0,
    post_pitch_semitones: float = 0.0,
) -> Path:
    """Сохраняет numpy float32 mono/stereo аудио в выбранный формат с опциональной постобработкой."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = fmt.lower().lstrip(".")
    if out.suffix.lower() != f".{fmt}":
        out = out.with_suffix(f".{fmt}")

    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0:
        raise ValueError("Пустой аудио-буфер — нечего сохранять.")
    data = np.clip(data, -1.0, 1.0)

    out_sr = target_sample_rate if target_sample_rate and target_sample_rate > 0 else sample_rate
    need_ffmpeg = (
        fmt not in ("wav", "flac")
        or abs(post_speed - 1.0) > 0.01
        or abs(post_pitch_semitones) > 0.05
        or normalize
        or out_sr != sample_rate
    )

    # Fast native path when no FFmpeg processing needed
    if not need_ffmpeg:
        if channels == 2 and data.ndim == 1:
            data = np.column_stack([data, data])
        if fmt == "wav":
            sf.write(str(out), data, sample_rate, subtype=wav_subtype, format="WAV")
        elif fmt == "flac":
            sf.write(str(out), data, sample_rate, format="FLAC")
        return out

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        if fmt in ("wav", "flac", "ogg"):
            if channels == 2 and data.ndim == 1:
                data = np.column_stack([data, data])
            sf.write(str(out), data, sample_rate, format=fmt.upper())
            return out
        raise RuntimeError(
            f"Для экспорта в формат .{fmt} и постобработки требуется FFmpeg, но он не найден в PATH."
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)

    try:
        sf.write(str(tmp_wav), data, sample_rate, subtype="FLOAT", format="WAV")

        af_filters: list[str] = []
        if abs(post_pitch_semitones) > 0.05:
            ratio = 2.0 ** (post_pitch_semitones / 12.0)
            af_filters.append(f"asetrate={int(round(sample_rate * ratio))}")
            af_filters.append(f"aresample={sample_rate}")
            # Compensate duration change from pitch shift
            af_filters.extend(_build_atempo_chain(1.0 / ratio))

        if abs(post_speed - 1.0) > 0.01:
            af_filters.extend(_build_atempo_chain(post_speed))

        if normalize:
            af_filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp_wav)]
        if af_filters:
            cmd += ["-af", ",".join(af_filters)]

        # Opus only accepts specific sample rates; resample cleanly if needed
        eff_out_sr = out_sr
        if fmt == "opus" and eff_out_sr not in (8000, 12000, 16000, 24000, 48000):
            eff_out_sr = 24000 if eff_out_sr <= 24000 else 48000

        cmd += ["-ar", str(eff_out_sr), "-ac", str(channels)]

        if fmt == "wav":
            codec = {"PCM_16": "pcm_s16le", "PCM_24": "pcm_s24le", "FLOAT": "pcm_f32le"}.get(
                wav_subtype, "pcm_s16le"
            )
            cmd += ["-c:a", codec]
        elif fmt == "mp3":
            cmd += ["-c:a", "libmp3lame", "-b:a", bitrate]
        elif fmt == "ogg":
            # libvorbis rejects high CBR bitrates on mono/22050Hz; VBR quality works on all SR/channels
            vorbis_q = {
                "64k": "1",
                "96k": "2",
                "128k": "4",
                "160k": "5",
                "192k": "6",
                "256k": "8",
                "320k": "9",
            }.get(bitrate, "5")
            cmd += ["-c:a", "libvorbis", "-q:a", vorbis_q]
        elif fmt == "opus":
            cmd += ["-c:a", "libopus", "-b:a", bitrate]
        elif fmt == "flac":
            cmd += ["-c:a", "flac"]
        elif fmt in ("m4a", "aac"):
            cmd += ["-c:a", "aac", "-b:a", bitrate]

        cmd.append(str(out))

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Ошибка FFmpeg: {proc.stderr.strip() or proc.stdout.strip()}")
        return out
    finally:
        try:
            tmp_wav.unlink(missing_ok=True)
        except Exception:
            pass


def read_audio_file(path: str | Path) -> tuple[np.ndarray, int]:
    """Читает аудиофайл (при необходимости декодирует через FFmpeg)."""
    p = Path(path)
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return data, int(sr)
    except Exception:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = Path(tmp.name)
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            subprocess.run(
                [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(p), str(tmp_wav)],
                check=True,
                creationflags=creationflags,
            )
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            return data, int(sr)
        finally:
            tmp_wav.unlink(missing_ok=True)


class AudioPlayer:
    """Потоковый неблокирующий плеер через sounddevice."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.is_playing = False

    def play(
        self,
        audio: np.ndarray,
        sample_rate: int,
        device: int | None = None,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        self.stop()
        self._stop_event.clear()
        data = np.asarray(audio, dtype=np.float32)
        if data.size == 0:
            if on_finished:
                on_finished()
            return
        if data.ndim == 1:
            data = data.reshape(-1, 1)

        def _worker() -> None:
            self.is_playing = True
            stream = None
            try:
                block = 2048
                stream = sd.OutputStream(
                    samplerate=sample_rate,
                    channels=data.shape[1],
                    dtype="float32",
                    device=device,
                    blocksize=block,
                )
                stream.start()
                pos = 0
                total = len(data)
                while pos < total and not self._stop_event.is_set():
                    chunk = data[pos : pos + block]
                    stream.write(chunk)
                    pos += len(chunk)
            except Exception:
                pass
            finally:
                if stream is not None:
                    try:
                        stream.stop()
                        stream.close()
                    except Exception:
                        pass
                self.is_playing = False
                if on_finished:
                    on_finished()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        self.is_playing = False


class MicRecorder:
    """Запись с микрофона с живым измерителем уровня сигнала (RMS)."""

    def __init__(self) -> None:
        self._stream: sd.InputStream | None = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self.sample_rate = 16000
        self.is_recording = False
        self._level_cb: Callable[[float], None] | None = None

    def start(
        self,
        sample_rate: int = 16000,
        device: int | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> None:
        self.stop()
        self.sample_rate = sample_rate
        self._level_cb = on_level
        with self._lock:
            self._chunks = []

        def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            chunk = indata[:, 0].copy()
            with self._lock:
                self._chunks.append(chunk)
            if self._level_cb is not None:
                rms = float(np.sqrt(np.mean(np.square(chunk)) + 1e-12))
                level = min(1.0, rms * 6.0)
                self._level_cb(level)

        self._stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
            callback=_callback,
        )
        self._stream.start()
        self.is_recording = True

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.is_recording = False
        if self._level_cb is not None:
            try:
                self._level_cb(0.0)
            except Exception:
                pass
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            audio = np.concatenate(self._chunks, axis=0)
            self._chunks = []
            return audio


def list_vosk_models() -> list[Path]:
    """Ищет распакованные модели Vosk в models/vosk."""
    if not VOSK_MODELS_DIR.exists():
        return []
    found: list[Path] = []
    for child in sorted(VOSK_MODELS_DIR.iterdir()):
        if child.is_dir() and ((child / "conf").exists() or (child / "am").exists()):
            found.append(child)
    return found


_vosk_cache: dict[str, object] = {}


def transcribe_audio(
    audio: np.ndarray,
    sample_rate: int,
    backend: str = "vosk",
    language: str = "ru-RU",
    vosk_model_path: Path | None = None,
) -> str:
    """Распознаёт речь из numpy float32 аудио (офлайн Vosk или онлайн Google Speech)."""
    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0:
        raise ValueError("Нет записанного аудио для распознавания.")
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if backend == "vosk":
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        if vosk_model_path is None:
            models = list_vosk_models()
            if not models:
                raise FileNotFoundError(
                    "Офлайн-модель Vosk не найдена в models/vosk/. Скачайте модель или выберите Google STT."
                )
            vosk_model_path = models[0]

        key = str(vosk_model_path)
        model = _vosk_cache.get(key)
        if model is None:
            model = Model(key)
            _vosk_cache[key] = model

        # Resample to 16000 Hz mono int16 if needed
        target_sr = 16000
        if sample_rate != target_sr:
            import soxr

            data = soxr.resample(data, sample_rate, target_sr)
        pcm16 = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)

        rec = KaldiRecognizer(model, target_sr)
        rec.SetWords(False)
        raw = pcm16.tobytes()
        step = 4000 * 2
        texts: list[str] = []
        for i in range(0, len(raw), step):
            chunk = raw[i : i + step]
            if rec.AcceptWaveform(chunk):
                part = json.loads(rec.Result()).get("text", "").strip()
                if part:
                    texts.append(part)
        tail = json.loads(rec.FinalResult()).get("text", "").strip()
        if tail:
            texts.append(tail)
        return " ".join(texts).strip()

    # Google SpeechRecognition fallback (requires internet)
    import speech_recognition as sr_lib

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = Path(tmp.name)
    try:
        pcm16 = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(tmp_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())

        recognizer = sr_lib.Recognizer()
        with sr_lib.AudioFile(str(tmp_wav)) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data, language=language).strip()
    finally:
        tmp_wav.unlink(missing_ok=True)
