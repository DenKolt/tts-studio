"""Главное окно PyQt6 для TTS Studio (Piper & Silero на CPU + микрофон)."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QCloseEvent, QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from audio_io import (
    BITRATE_OPTIONS,
    EXPORT_FORMATS,
    SAMPLE_RATE_OPTIONS,
    WAV_SUBTYPES,
    AudioPlayer,
    MicRecorder,
    export_audio,
    find_ffmpeg,
    list_audio_devices,
    list_vosk_models,
    read_audio_file,
    transcribe_audio,
)
from config import (
    APP_NAME,
    APP_VERSION,
    OUTPUT_DIR,
    RECORDINGS_DIR,
    load_settings,
    save_settings,
)
from engines.piper_engine import PiperEngine
from engines.silero_engine import SileroEngine
from file_loader import FILE_DIALOG_FILTER, SUPPORTED_EXTENSIONS, load_text_file
from gui.workers import TaskWorker


def _make_card(title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(8)
    if title:
        lbl = QLabel(title)
        lbl.setObjectName("sectionTitle")
        layout.addWidget(lbl)
    return frame, layout


def _slider_row(
    min_val: float,
    max_val: float,
    step: float,
    value: float,
    decimals: int = 2,
    suffix: str = "",
    tooltip: str = "",
) -> tuple[QWidget, QSlider, QDoubleSpinBox]:
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(8)
    scale = int(round(1.0 / step))
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setMinimum(int(round(min_val * scale)))
    slider.setMaximum(int(round(max_val * scale)))
    slider.setValue(int(round(value * scale)))
    slider.setSingleStep(1)

    spin = QDoubleSpinBox()
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setRange(min_val, max_val)
    spin.setValue(value)
    spin.setSuffix(suffix)
    spin.setFixedWidth(86)

    def on_slider(iv: int) -> None:
        spin.blockSignals(True)
        spin.setValue(iv / scale)
        spin.blockSignals(False)

    def on_spin(fv: float) -> None:
        slider.blockSignals(True)
        slider.setValue(int(round(fv * scale)))
        slider.blockSignals(False)

    slider.valueChanged.connect(on_slider)
    spin.valueChanged.connect(on_spin)
    if tooltip:
        slider.setToolTip(tooltip)
        spin.setToolTip(tooltip)
    h.addWidget(slider, 1)
    h.addWidget(spin)
    return w, slider, spin


class MainWindow(QMainWindow):
    mic_level_signal = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1280, 820)
        self.setMinimumSize(1020, 680)
        self.setAcceptDrops(True)

        self.settings = load_settings()
        self.piper = PiperEngine()
        self.silero = SileroEngine()
        self.player = AudioPlayer()
        self.recorder = MicRecorder()

        self._active_worker: TaskWorker | None = None
        self._load_worker: TaskWorker | None = None
        self._stt_worker: TaskWorker | None = None

        self._last_audio: np.ndarray | None = None
        self._last_sr: int = 24000
        self._last_saved_path: Path | None = None
        self._recorded_audio: np.ndarray | None = None
        self._recorded_sr: int = 16000
        self._rec_seconds: int = 0
        self._loaded_file_name: str = ""
        self._updating_ui = False

        self._rec_timer = QTimer(self)
        self._rec_timer.setInterval(1000)
        self._rec_timer.timeout.connect(self._on_rec_tick)
        self.mic_level_signal.connect(self._on_mic_level)

        self._build_ui()
        self._populate_devices()
        self._restore_settings_to_ui()
        self._update_ffmpeg_hint()
        self._update_vosk_hint()

        # Auto-load currently selected model softly in background
        QTimer.singleShot(150, self._maybe_autoload_current_model)

    # ------------------------------------------------------------------
    # UI Build
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_v = QVBoxLayout(root)
        main_v.setContentsMargins(14, 12, 14, 12)
        main_v.setSpacing(10)

        # Top header bar
        header = QHBoxLayout()
        header.setSpacing(12)
        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title_lbl = QLabel("TTS Studio")
        title_lbl.setObjectName("appTitle")
        sub_lbl = QLabel("Офлайн-озвучка текста на CPU: Piper и Silero • Файлы • Аудиоформаты • Микрофон")
        sub_lbl.setObjectName("appSubtitle")
        title_box.addWidget(title_lbl)
        title_box.addWidget(sub_lbl)
        header.addLayout(title_box)
        header.addStretch(1)

        # Engine switch buttons
        self.engine_group = QButtonGroup(self)
        self.btn_engine_piper = QPushButton("Piper (CPU)")
        self.btn_engine_piper.setObjectName("engineBtn")
        self.btn_engine_piper.setCheckable(True)
        self.btn_engine_silero = QPushButton("Silero (CPU)")
        self.btn_engine_silero.setObjectName("engineBtn")
        self.btn_engine_silero.setCheckable(True)
        self.engine_group.addButton(self.btn_engine_piper)
        self.engine_group.addButton(self.btn_engine_silero)
        self.btn_engine_piper.clicked.connect(lambda: self._switch_engine("piper"))
        self.btn_engine_silero.clicked.connect(lambda: self._switch_engine("silero"))
        header.addWidget(self.btn_engine_piper)
        header.addWidget(self.btn_engine_silero)

        self.btn_audiobook = QPushButton("Аудиокнига по ролям")
        self.btn_audiobook.setObjectName("successBtn")
        self.btn_audiobook.setToolTip("Многоголосая озвучка книг через Silero: назначьте свои голоса разным персонажам")
        self.btn_audiobook.clicked.connect(self._open_audiobook_dialog)
        header.addWidget(self.btn_audiobook)

        self.btn_live_reader = QPushButton("Живая читалка")
        self.btn_live_reader.setObjectName("primaryBtn")
        self.btn_live_reader.setToolTip("Потоковое чтение в реальном времени прямо в ОЗУ (0 аудиофайлов) с караоке-подсветкой слов")
        self.btn_live_reader.clicked.connect(self._open_live_reader)
        header.addWidget(self.btn_live_reader)

        self.btn_dict = QPushButton("Словарь ударений")
        self.btn_dict.setToolTip("Постоянный словарь ударений (+) и замен произношения для будущих генераций")
        self.btn_dict.clicked.connect(self._open_dictionary_dialog)
        header.addWidget(self.btn_dict)

        self.btn_audit = QPushButton("Проверить ударения")
        self.btn_audit.setToolTip("Проверить весь текст на омографы, пропущенную «ё», редкие имена и сохранить исправления со склонениями в словарь")
        self.btn_audit.clicked.connect(self._open_stress_audit)
        header.addWidget(self.btn_audit)

        cpu_badge = QLabel(f"CPU • {os.cpu_count() or 1} пот.")
        cpu_badge.setObjectName("badgeCpu")
        header.addWidget(cpu_badge)

        main_v.addLayout(header)

        # Horizontal splitter: Left workspace / Right settings
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(6)

        left_widget = QWidget()
        left_v = QVBoxLayout(left_widget)
        left_v.setContentsMargins(0, 0, 6, 0)
        left_v.setSpacing(10)

        left_v.addWidget(self._build_text_card(), 1)
        left_v.addWidget(self._build_mic_card(), 0)
        left_v.addWidget(self._build_output_card(), 0)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setMinimumWidth(360)
        right_scroll.setMaximumWidth(480)
        right_container = QWidget()
        right_v = QVBoxLayout(right_container)
        right_v.setContentsMargins(6, 0, 2, 0)
        right_v.setSpacing(10)

        right_v.addWidget(self._build_model_card())
        right_v.addWidget(self._build_engine_params_card())
        right_v.addWidget(self._build_devices_card())
        right_v.addStretch(1)

        right_scroll.setWidget(right_container)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        main_v.addWidget(splitter, 1)

    def _build_text_card(self) -> QFrame:
        card, v = _make_card()
        top = QHBoxLayout()
        top.setSpacing(6)
        lbl = QLabel("Текст для озвучки")
        lbl.setObjectName("sectionTitle")
        top.addWidget(lbl)
        self.lbl_loaded_file = QLabel("")
        self.lbl_loaded_file.setObjectName("muted")
        top.addWidget(self.lbl_loaded_file, 1)

        btn_open = QPushButton("Открыть файл...")
        btn_open.setToolTip("Поддерживаются TXT, MD, DOCX, PDF, RTF, FB2, EPUB, HTML, SRT, CSV, JSON, XML")
        btn_open.clicked.connect(self._open_text_file)
        btn_paste = QPushButton("Вставить")
        btn_paste.clicked.connect(self._paste_clipboard)
        btn_sample = QPushButton("Пример")
        btn_sample.clicked.connect(self._insert_sample_text)
        btn_clear = QPushButton("Очистить")
        btn_clear.clicked.connect(self._clear_text)
        for b in (btn_open, btn_paste, btn_sample, btn_clear):
            top.addWidget(b)
        v.addLayout(top)

        # SSML helper strip (shown only for Silero SSML)
        self.ssml_toolbar = QWidget()
        ssml_h = QHBoxLayout(self.ssml_toolbar)
        ssml_h.setContentsMargins(0, 0, 0, 0)
        ssml_h.setSpacing(5)
        ssml_h.addWidget(QLabel("SSML:"))
        chips = [
            ("<speak>...</speak>", "<speak>", "</speak>"),
            ("Темп +", '<prosody rate="fast">', "</prosody>"),
            ("Темп −", '<prosody rate="slow">', "</prosody>"),
            ("Тон ↑", '<prosody pitch="high">', "</prosody>"),
            ("Тон ↓", '<prosody pitch="low">', "</prosody>"),
            ("Пауза 0.5с", '<break time="500ms"/>', ""),
            ("Пауза 1с", '<break time="1000ms"/>', ""),
            ("+ударение", "+", ""),
        ]
        for label, open_tag, close_tag in chips:
            b = QPushButton(label)
            b.setObjectName("chipBtn")
            b.clicked.connect(lambda _=False, o=open_tag, c=close_tag: self._wrap_selection(o, c))
            ssml_h.addWidget(b)
        ssml_h.addStretch(1)
        self.ssml_toolbar.setVisible(False)
        v.addWidget(self.ssml_toolbar)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText(
            "Введите текст для озвучки или перетащите сюда файл (.txt, .docx, .pdf, .fb2, .epub, .rtf, .md, .html, .srt)..."
        )
        self.text_edit.textChanged.connect(self._update_text_stats)
        v.addWidget(self.text_edit, 1)

        bottom = QHBoxLayout()
        self.lbl_text_stats = QLabel("Символов: 0 • Слов: 0")
        self.lbl_text_stats.setObjectName("muted")
        bottom.addWidget(self.lbl_text_stats)
        bottom.addStretch(1)
        hint = QLabel("Перетаскивание файлов (Drag & Drop) поддерживается")
        hint.setObjectName("muted")
        bottom.addWidget(hint)
        v.addLayout(bottom)
        return card

    def _build_mic_card(self) -> QFrame:
        card, v = _make_card()
        head = QHBoxLayout()
        lbl = QLabel("Микрофон и распознавание речи")
        lbl.setObjectName("sectionTitle")
        head.addWidget(lbl)
        self.lbl_vosk_status = QLabel("")
        head.addWidget(self.lbl_vosk_status)
        head.addStretch(1)
        self.lbl_rec_timer = QLabel("00:00")
        self.lbl_rec_timer.setObjectName("muted")
        head.addWidget(self.lbl_rec_timer)
        v.addLayout(head)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.btn_mic_record = QPushButton("Записать с микрофона")
        self.btn_mic_record.setObjectName("dangerBtn")
        self.btn_mic_record.clicked.connect(self._toggle_mic_recording)
        row1.addWidget(self.btn_mic_record)

        self.vu_meter = QProgressBar()
        self.vu_meter.setObjectName("vuMeter")
        self.vu_meter.setRange(0, 100)
        self.vu_meter.setValue(0)
        self.vu_meter.setTextVisible(False)
        row1.addWidget(self.vu_meter, 1)

        self.btn_mic_play = QPushButton("Прослушать")
        self.btn_mic_play.setEnabled(False)
        self.btn_mic_play.clicked.connect(self._play_recording)
        self.btn_mic_save = QPushButton("Сохранить запись...")
        self.btn_mic_save.setEnabled(False)
        self.btn_mic_save.clicked.connect(self._save_recording)
        self.btn_audio_to_text = QPushButton("Файл аудио → текст")
        self.btn_audio_to_text.setToolTip("Загрузить аудиофайл с диска и распознать его в текстовое поле")
        self.btn_audio_to_text.clicked.connect(self._transcribe_audio_file)
        for b in (self.btn_mic_play, self.btn_mic_save, self.btn_audio_to_text):
            row1.addWidget(b)
        v.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(QLabel("STT движок:"))
        self.combo_stt_backend = QComboBox()
        self.combo_stt_backend.addItem("Vosk (офлайн, CPU)", "vosk")
        self.combo_stt_backend.addItem("Google Speech (онлайн)", "google")
        self.combo_stt_backend.currentIndexChanged.connect(self._save_ui_settings)
        row2.addWidget(self.combo_stt_backend)

        row2.addWidget(QLabel("Язык:"))
        self.combo_stt_lang = QComboBox()
        for code, name in [
            ("ru-RU", "Русский"),
            ("en-US", "English (US)"),
            ("en-GB", "English (UK)"),
            ("de-DE", "Deutsch"),
            ("es-ES", "Español"),
            ("fr-FR", "Français"),
            ("uk-UA", "Українська"),
        ]:
            self.combo_stt_lang.addItem(name, code)
        self.combo_stt_lang.currentIndexChanged.connect(self._save_ui_settings)
        row2.addWidget(self.combo_stt_lang)

        self.chk_stt_append = QCheckBox("Добавлять в конец текста")
        self.chk_stt_append.setChecked(True)
        row2.addWidget(self.chk_stt_append)
        row2.addStretch(1)

        self.btn_mic_transcribe = QPushButton("Распознать запись в текст")
        self.btn_mic_transcribe.setEnabled(False)
        self.btn_mic_transcribe.clicked.connect(self._transcribe_recording)
        row2.addWidget(self.btn_mic_transcribe)
        v.addLayout(row2)
        return card

    def _build_output_card(self) -> QFrame:
        card, v = _make_card("Сохранение и воспроизведение")

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        grid.addWidget(QLabel("Формат:"), 0, 0)
        self.combo_format = QComboBox()
        for ext, label in EXPORT_FORMATS:
            self.combo_format.addItem(label, ext)
        self.combo_format.currentIndexChanged.connect(self._on_format_changed)
        grid.addWidget(self.combo_format, 0, 1)

        self.lbl_quality = QLabel("Качество:")
        grid.addWidget(self.lbl_quality, 0, 2)
        self.combo_quality = QComboBox()
        grid.addWidget(self.combo_quality, 0, 3)

        grid.addWidget(QLabel("Частота:"), 0, 4)
        self.combo_export_sr = QComboBox()
        for sr, label in SAMPLE_RATE_OPTIONS:
            self.combo_export_sr.addItem(label, sr)
        grid.addWidget(self.combo_export_sr, 0, 5)

        grid.addWidget(QLabel("Каналы:"), 0, 6)
        self.combo_channels = QComboBox()
        self.combo_channels.addItem("Моно", 1)
        self.combo_channels.addItem("Стерео", 2)
        grid.addWidget(self.combo_channels, 0, 7)

        # Post-processing row
        grid.addWidget(QLabel("Скорость FFmpeg:"), 1, 0)
        self.spin_post_speed = QDoubleSpinBox()
        self.spin_post_speed.setRange(0.5, 2.5)
        self.spin_post_speed.setSingleStep(0.05)
        self.spin_post_speed.setValue(1.0)
        self.spin_post_speed.setSuffix("×")
        self.spin_post_speed.setToolTip("Постобработка темпа через FFmpeg atempo (удобно для Silero без SSML)")
        grid.addWidget(self.spin_post_speed, 1, 1)

        grid.addWidget(QLabel("Тон (±полут.):"), 1, 2)
        self.spin_post_pitch = QDoubleSpinBox()
        self.spin_post_pitch.setRange(-12.0, 12.0)
        self.spin_post_pitch.setSingleStep(0.5)
        self.spin_post_pitch.setValue(0.0)
        self.spin_post_pitch.setToolTip("Сдвиг высоты тона при сохранении через FFmpeg (0 = без изменений)")
        grid.addWidget(self.spin_post_pitch, 1, 3)

        self.chk_normalize_out = QCheckBox("Нормализация (-16 LUFS)")
        grid.addWidget(self.chk_normalize_out, 1, 4, 1, 2)

        self.lbl_ffmpeg_badge = QLabel("")
        grid.addWidget(self.lbl_ffmpeg_badge, 1, 6, 1, 2, Qt.AlignmentFlag.AlignRight)

        v.addLayout(grid)

        # Folder & filename row
        path_row = QHBoxLayout()
        path_row.setSpacing(6)
        path_row.addWidget(QLabel("Папка:"))
        self.edit_output_dir = QLineEdit()
        path_row.addWidget(self.edit_output_dir, 2)
        btn_browse_dir = QPushButton("Обзор...")
        btn_browse_dir.clicked.connect(self._choose_output_dir)
        btn_open_dir = QPushButton("Открыть")
        btn_open_dir.clicked.connect(self._open_output_dir)
        path_row.addWidget(btn_browse_dir)
        path_row.addWidget(btn_open_dir)

        path_row.addWidget(QLabel("Имя файла:"))
        self.edit_filename = QLineEdit()
        self.edit_filename.setPlaceholderText("tts_output")
        self.edit_filename.setFixedWidth(150)
        path_row.addWidget(self.edit_filename)
        self.chk_timestamp = QCheckBox("+ дата/время")
        self.chk_timestamp.setChecked(True)
        path_row.addWidget(self.chk_timestamp)
        v.addLayout(path_row)

        # Actions row
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_preview = QPushButton("Прослушать")
        self.btn_preview.setObjectName("primaryBtn")
        self.btn_preview.clicked.connect(self._on_preview_clicked)

        self.btn_save = QPushButton("Сохранить аудио")
        self.btn_save.setObjectName("successBtn")
        self.btn_save.clicked.connect(self._on_save_clicked)

        self.btn_stop = QPushButton("Стоп")
        self.btn_stop.clicked.connect(self._on_stop_clicked)

        self.btn_replay = QPushButton("▶ Повторить")
        self.btn_replay.setEnabled(False)
        self.btn_replay.clicked.connect(self._replay_last)

        self.btn_save_as = QPushButton("Сохранить как...")
        self.btn_save_as.setEnabled(False)
        self.btn_save_as.setToolTip("Экспортировать уже озвученное аудио в другой формат без повторного синтеза")
        self.btn_save_as.clicked.connect(self._save_last_as)

        act_row.addWidget(self.btn_preview)
        act_row.addWidget(self.btn_save)
        act_row.addWidget(self.btn_stop)
        act_row.addStretch(1)
        act_row.addWidget(self.btn_replay)
        act_row.addWidget(self.btn_save_as)
        v.addLayout(act_row)

        # Progress & status
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(220)
        prog_row.addWidget(self.progress_bar)
        self.lbl_status = QLabel("Готово к работе.")
        self.lbl_status.setObjectName("muted")
        prog_row.addWidget(self.lbl_status, 1)
        v.addLayout(prog_row)

        return card

    def _build_model_card(self) -> QFrame:
        card, v = _make_card("Модель, язык и голос")
        form = QFormLayout()
        form.setSpacing(7)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self.combo_language = QComboBox()
        self.combo_language.currentIndexChanged.connect(self._on_language_changed)
        form.addRow("Язык:", self.combo_language)

        self.combo_model = QComboBox()
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        form.addRow("Модель:", self.combo_model)

        self.combo_speaker = QComboBox()
        self.combo_speaker.currentIndexChanged.connect(self._on_speaker_changed)
        form.addRow("Голос / Спикер:", self.combo_speaker)

        v.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_download_model = QPushButton("Скачать модель")
        self.btn_download_model.clicked.connect(self._download_selected_model)
        self.btn_import_model = QPushButton("Добавить файл...")
        self.btn_import_model.clicked.connect(self._import_local_model)
        self.btn_refresh_catalog = QPushButton("Обновить каталог")
        self.btn_refresh_catalog.clicked.connect(self._refresh_catalog_online)
        btn_row.addWidget(self.btn_download_model)
        btn_row.addWidget(self.btn_import_model)
        btn_row.addWidget(self.btn_refresh_catalog)
        v.addLayout(btn_row)

        self.lbl_model_info = QLabel("Модель не загружена")
        self.lbl_model_info.setObjectName("muted")
        self.lbl_model_info.setWordWrap(True)
        v.addWidget(self.lbl_model_info)
        return card

    def _build_engine_params_card(self) -> QFrame:
        card, v = _make_card("Настройки движка")
        self.params_stack = QStackedWidget()

        # --- Piper page ---
        piper_page = QWidget()
        pf = QFormLayout(piper_page)
        pf.setContentsMargins(0, 0, 0, 0)
        pf.setSpacing(7)

        w, _, self.spin_piper_length = _slider_row(
            0.30, 2.50, 0.01, 1.0, 2, "×",
            "length_scale: < 1.0 быстрее, > 1.0 медленнее",
        )
        pf.addRow("Скорость (length_scale):", w)

        w, _, self.spin_piper_noise = _slider_row(
            0.0, 1.50, 0.01, 0.667, 3, "",
            "noise_scale: вариативность и выразительность тембра",
        )
        pf.addRow("Вариативность (noise):", w)

        w, _, self.spin_piper_noise_w = _slider_row(
            0.0, 1.50, 0.01, 0.80, 3, "",
            "noise_w_scale: вариативность длительности фонем и ритма",
        )
        pf.addRow("Ритм фонем (noise_w):", w)

        w, _, self.spin_piper_silence = _slider_row(
            0.0, 3.0, 0.05, 0.20, 2, " с",
            "sentence_silence: пауза между предложениями/частями",
        )
        pf.addRow("Пауза (silence):", w)

        w, _, self.spin_piper_volume = _slider_row(
            0.1, 2.0, 0.05, 1.0, 2, "×",
            "volume: множитель громкости синтеза",
        )
        pf.addRow("Громкость (volume):", w)

        self.chk_piper_normalize = QCheckBox("Нормализация аудио внутри Piper (normalize_audio)")
        self.chk_piper_normalize.setChecked(True)
        pf.addRow("", self.chk_piper_normalize)

        btn_piper_reset = QPushButton("Сбросить к параметрам модели (.json)")
        btn_piper_reset.clicked.connect(self._reset_piper_defaults)
        pf.addRow("", btn_piper_reset)

        for widget in (
            self.spin_piper_length,
            self.spin_piper_noise,
            self.spin_piper_noise_w,
            self.spin_piper_silence,
            self.spin_piper_volume,
        ):
            widget.valueChanged.connect(self._save_ui_settings)
        self.chk_piper_normalize.toggled.connect(self._save_ui_settings)

        # --- Silero page ---
        silero_page = QWidget()
        sf = QFormLayout(silero_page)
        sf.setContentsMargins(0, 0, 0, 0)
        sf.setSpacing(7)

        self.combo_silero_sr = QComboBox()
        for sr in (8000, 24000, 48000):
            self.combo_silero_sr.addItem(f"{sr} Гц", sr)
        self.combo_silero_sr.currentIndexChanged.connect(self._save_ui_settings)
        sf.addRow("Частота модели:", self.combo_silero_sr)

        self.spin_silero_threads = QSpinBox()
        self.spin_silero_threads.setRange(1, max(1, os.cpu_count() or 4))
        self.spin_silero_threads.setValue(min(4, max(1, os.cpu_count() or 2)))
        self.spin_silero_threads.valueChanged.connect(self._save_ui_settings)
        sf.addRow("Потоки CPU:", self.spin_silero_threads)

        w, _, self.spin_silero_silence = _slider_row(
            0.0, 3.0, 0.05, 0.15, 2, " с",
            "Пауза между автоматически разбитыми частями текста",
        )
        self.spin_silero_silence.valueChanged.connect(self._save_ui_settings)
        sf.addRow("Пауза между частями:", w)

        self.spin_silero_intensity = QSpinBox()
        self.spin_silero_intensity.setRange(1, 5)
        self.spin_silero_intensity.setValue(3)
        self.spin_silero_intensity.setToolTip("intensity: параметр выразительности для Silero v5")
        self.spin_silero_intensity.valueChanged.connect(self._save_ui_settings)
        sf.addRow("Интенсивность (v5):", self.spin_silero_intensity)

        self.chk_silero_accent = QCheckBox("Авто-ударения (put_accent)")
        self.chk_silero_yo = QCheckBox("Авто-буква «ё» (put_yo)")
        self.chk_silero_stress_homo = QCheckBox("Ударения в омографах (put_stress_homo)")
        self.chk_silero_yo_homo = QCheckBox("Буква «ё» в омографах (put_yo_homo)")
        self.chk_silero_single_vowel = QCheckBox("Ударение на одиночные гласные (stress_single_vowel)")
        for cb in (
            self.chk_silero_accent,
            self.chk_silero_yo,
            self.chk_silero_stress_homo,
            self.chk_silero_yo_homo,
            self.chk_silero_single_vowel,
        ):
            cb.setChecked(True)
            cb.toggled.connect(self._save_ui_settings)
            sf.addRow("", cb)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #2b3547;")
        sf.addRow(sep)

        self.chk_silero_ssml = QCheckBox("Режим SSML разметки")
        self.chk_silero_ssml.toggled.connect(self._on_ssml_toggled)
        sf.addRow("", self.chk_silero_ssml)

        self.chk_silero_ssml_wrap = QCheckBox("Авто-обёртка текста в <prosody>")
        self.chk_silero_ssml_wrap.toggled.connect(self._save_ui_settings)
        sf.addRow("", self.chk_silero_ssml_wrap)

        self.combo_ssml_rate = QComboBox()
        for val, lbl in [
            ("x-slow", "x-slow (очень медленно)"),
            ("slow", "slow (медленно)"),
            ("medium", "medium (обычно)"),
            ("fast", "fast (быстро)"),
            ("x-fast", "x-fast (очень быстро)"),
            ("80%", "80%"),
            ("120%", "120%"),
            ("140%", "140%"),
        ]:
            self.combo_ssml_rate.addItem(lbl, val)
        self.combo_ssml_rate.currentIndexChanged.connect(self._save_ui_settings)
        sf.addRow("SSML темп (rate):", self.combo_ssml_rate)

        self.combo_ssml_pitch = QComboBox()
        for val, lbl in [
            ("x-low", "x-low (очень низкий)"),
            ("low", "low (низкий)"),
            ("medium", "medium (обычный)"),
            ("high", "high (высокий)"),
            ("x-high", "x-high (очень высокий)"),
        ]:
            self.combo_ssml_pitch.addItem(lbl, val)
        self.combo_ssml_pitch.currentIndexChanged.connect(self._save_ui_settings)
        sf.addRow("SSML тон (pitch):", self.combo_ssml_pitch)

        tip = QLabel("Подсказка: в Silero можно ставить ручное ударение знаком «+» перед гласной (например, за+мок / замо+к).")
        tip.setObjectName("muted")
        tip.setWordWrap(True)
        sf.addRow(tip)

        self.params_stack.addWidget(piper_page)
        self.params_stack.addWidget(silero_page)
        v.addWidget(self.params_stack)
        return card

    def _build_devices_card(self) -> QFrame:
        card, v = _make_card("Аудиоустройства")
        form = QFormLayout()
        form.setSpacing(7)

        self.combo_out_device = QComboBox()
        self.combo_out_device.currentIndexChanged.connect(self._save_ui_settings)
        form.addRow("Вывод звука:", self.combo_out_device)

        self.combo_in_device = QComboBox()
        self.combo_in_device.currentIndexChanged.connect(self._save_ui_settings)
        form.addRow("Микрофон:", self.combo_in_device)

        self.combo_mic_sr = QComboBox()
        for sr in (16000, 22050, 44100, 48000):
            self.combo_mic_sr.addItem(f"{sr} Гц", sr)
        self.combo_mic_sr.currentIndexChanged.connect(self._save_ui_settings)
        form.addRow("Частота записи:", self.combo_mic_sr)

        self.combo_mic_fmt = QComboBox()
        for ext, label in EXPORT_FORMATS:
            self.combo_mic_fmt.addItem(ext.upper(), ext)
        self.combo_mic_fmt.currentIndexChanged.connect(self._save_ui_settings)
        form.addRow("Формат записи:", self.combo_mic_fmt)

        v.addLayout(form)
        btn_refresh = QPushButton("Обновить список устройств")
        btn_refresh.clicked.connect(self._populate_devices)
        v.addWidget(btn_refresh)
        return card

    # ------------------------------------------------------------------
    # Settings / population helpers
    # ------------------------------------------------------------------
    def _populate_devices(self) -> None:
        inputs, outputs = list_audio_devices()
        saved_in = self.settings.get("input_device")
        saved_out = self.settings.get("output_device")

        self.combo_in_device.blockSignals(True)
        self.combo_in_device.clear()
        self.combo_in_device.addItem("По умолчанию (система)", None)
        for idx, name in inputs:
            self.combo_in_device.addItem(name, idx)
        pos = self.combo_in_device.findData(saved_in)
        self.combo_in_device.setCurrentIndex(max(0, pos))
        self.combo_in_device.blockSignals(False)

        self.combo_out_device.blockSignals(True)
        self.combo_out_device.clear()
        self.combo_out_device.addItem("По умолчанию (система)", None)
        for idx, name in outputs:
            self.combo_out_device.addItem(name, idx)
        pos = self.combo_out_device.findData(saved_out)
        self.combo_out_device.setCurrentIndex(max(0, pos))
        self.combo_out_device.blockSignals(False)

    def _restore_settings_to_ui(self) -> None:
        self._updating_ui = True
        try:
            s = self.settings
            self.edit_output_dir.setText(s.get("output_dir") or str(OUTPUT_DIR))
            self.edit_filename.setText(s.get("filename_prefix") or "tts_output")

            self.combo_format.setCurrentIndex(max(0, self.combo_format.findData(s.get("output_format", "wav"))))
            self._refresh_quality_combo()
            self.combo_export_sr.setCurrentIndex(max(0, self.combo_export_sr.findData(int(s.get("export_sample_rate", 0)))))
            self.combo_channels.setCurrentIndex(max(0, self.combo_channels.findData(int(s.get("export_channels", 1)))))
            self.chk_normalize_out.setChecked(bool(s.get("normalize_output", False)))
            self.spin_post_speed.setValue(float(s.get("post_speed", 1.0)))
            self.spin_post_pitch.setValue(float(s.get("post_pitch_semitones", 0.0)))

            self.combo_stt_backend.setCurrentIndex(max(0, self.combo_stt_backend.findData(s.get("stt_backend", "vosk"))))
            self.combo_stt_lang.setCurrentIndex(max(0, self.combo_stt_lang.findData(s.get("stt_language", "ru-RU"))))
            self.combo_mic_sr.setCurrentIndex(max(0, self.combo_mic_sr.findData(int(s.get("mic_sample_rate", 16000)))))
            self.combo_mic_fmt.setCurrentIndex(max(0, self.combo_mic_fmt.findData(s.get("mic_format", "wav"))))

            # Piper settings
            ps = s.get("piper", {})
            self.spin_piper_length.setValue(float(ps.get("length_scale", 1.0)))
            self.spin_piper_noise.setValue(float(ps.get("noise_scale", 0.667)))
            self.spin_piper_noise_w.setValue(float(ps.get("noise_w_scale", 0.8)))
            self.spin_piper_silence.setValue(float(ps.get("sentence_silence", 0.2)))
            self.spin_piper_volume.setValue(float(ps.get("volume", 1.0)))
            self.chk_piper_normalize.setChecked(bool(ps.get("normalize_audio", True)))

            # Silero settings
            ss = s.get("silero", {})
            self.spin_silero_threads.setValue(int(ss.get("cpu_threads", min(4, max(1, os.cpu_count() or 2)))))
            self.spin_silero_silence.setValue(float(ss.get("chunk_silence", 0.15)))
            self.spin_silero_intensity.setValue(int(ss.get("intensity", 3)))
            self.chk_silero_accent.setChecked(bool(ss.get("put_accent", True)))
            self.chk_silero_yo.setChecked(bool(ss.get("put_yo", True)))
            self.chk_silero_stress_homo.setChecked(bool(ss.get("put_stress_homo", True)))
            self.chk_silero_yo_homo.setChecked(bool(ss.get("put_yo_homo", True)))
            self.chk_silero_single_vowel.setChecked(bool(ss.get("stress_single_vowel", True)))
            self.chk_silero_ssml.setChecked(bool(ss.get("ssml_mode", False)))
            self.chk_silero_ssml_wrap.setChecked(bool(ss.get("ssml_wrap_auto", False)))
            self.combo_ssml_rate.setCurrentIndex(max(0, self.combo_ssml_rate.findData(ss.get("ssml_rate", "medium"))))
            self.combo_ssml_pitch.setCurrentIndex(max(0, self.combo_ssml_pitch.findData(ss.get("ssml_pitch", "medium"))))

            engine = s.get("engine", "piper")
            self._apply_engine_switch(engine)
        finally:
            self._updating_ui = False

    def _save_ui_settings(self) -> None:
        if self._updating_ui:
            return
        s = self.settings
        s["engine"] = "piper" if self.btn_engine_piper.isChecked() else "silero"
        s["output_dir"] = self.edit_output_dir.text().strip() or str(OUTPUT_DIR)
        s["filename_prefix"] = self.edit_filename.text().strip() or "tts_output"
        s["output_format"] = self.combo_format.currentData() or "wav"
        if s["output_format"] == "wav":
            s["wav_subtype"] = self.combo_quality.currentData() or "PCM_16"
        else:
            s["bitrate"] = self.combo_quality.currentData() or "192k"
        s["export_sample_rate"] = int(self.combo_export_sr.currentData() or 0)
        s["export_channels"] = int(self.combo_channels.currentData() or 1)
        s["normalize_output"] = self.chk_normalize_out.isChecked()
        s["post_speed"] = float(self.spin_post_speed.value())
        s["post_pitch_semitones"] = float(self.spin_post_pitch.value())
        s["input_device"] = self.combo_in_device.currentData()
        s["output_device"] = self.combo_out_device.currentData()
        s["stt_backend"] = self.combo_stt_backend.currentData() or "vosk"
        s["stt_language"] = self.combo_stt_lang.currentData() or "ru-RU"
        s["mic_sample_rate"] = int(self.combo_mic_sr.currentData() or 16000)
        s["mic_format"] = self.combo_mic_fmt.currentData() or "wav"

        s["piper"]["length_scale"] = float(self.spin_piper_length.value())
        s["piper"]["noise_scale"] = float(self.spin_piper_noise.value())
        s["piper"]["noise_w_scale"] = float(self.spin_piper_noise_w.value())
        s["piper"]["sentence_silence"] = float(self.spin_piper_silence.value())
        s["piper"]["volume"] = float(self.spin_piper_volume.value())
        s["piper"]["normalize_audio"] = self.chk_piper_normalize.isChecked()

        if s["engine"] == "piper":
            if self.combo_language.currentData():
                s["piper"]["language"] = self.combo_language.currentData()
            if self.combo_model.currentData():
                s["piper"]["model_key"] = self.combo_model.currentData()
            s["piper"]["speaker_id"] = self.combo_speaker.currentData()
        else:
            if self.combo_language.currentData():
                s["silero"]["language"] = self.combo_language.currentData()
            if self.combo_model.currentData():
                s["silero"]["model_name"] = self.combo_model.currentData()
            if self.combo_speaker.currentData():
                s["silero"]["speaker"] = self.combo_speaker.currentData()

        s["silero"]["sample_rate"] = int(self.combo_silero_sr.currentData() or 48000)
        s["silero"]["cpu_threads"] = int(self.spin_silero_threads.value())
        s["silero"]["chunk_silence"] = float(self.spin_silero_silence.value())
        s["silero"]["intensity"] = int(self.spin_silero_intensity.value())
        s["silero"]["put_accent"] = self.chk_silero_accent.isChecked()
        s["silero"]["put_yo"] = self.chk_silero_yo.isChecked()
        s["silero"]["put_stress_homo"] = self.chk_silero_stress_homo.isChecked()
        s["silero"]["put_yo_homo"] = self.chk_silero_yo_homo.isChecked()
        s["silero"]["stress_single_vowel"] = self.chk_silero_single_vowel.isChecked()
        s["silero"]["ssml_mode"] = self.chk_silero_ssml.isChecked()
        s["silero"]["ssml_wrap_auto"] = self.chk_silero_ssml_wrap.isChecked()
        s["silero"]["ssml_rate"] = self.combo_ssml_rate.currentData() or "medium"
        s["silero"]["ssml_pitch"] = self.combo_ssml_pitch.currentData() or "medium"
        save_settings(s)

    def _update_ffmpeg_hint(self) -> None:
        if find_ffmpeg():
            self.lbl_ffmpeg_badge.setText("FFmpeg OK")
            self.lbl_ffmpeg_badge.setObjectName("badgeOk")
        else:
            self.lbl_ffmpeg_badge.setText("Нет FFmpeg")
            self.lbl_ffmpeg_badge.setObjectName("badgeWarn")
        self.lbl_ffmpeg_badge.style().unpolish(self.lbl_ffmpeg_badge)
        self.lbl_ffmpeg_badge.style().polish(self.lbl_ffmpeg_badge)

    def _update_vosk_hint(self) -> None:
        models = list_vosk_models()
        if models:
            self.lbl_vosk_status.setText(f"Vosk: {models[0].name}")
            self.lbl_vosk_status.setObjectName("badgeOk")
        else:
            self.lbl_vosk_status.setText("Vosk не найден")
            self.lbl_vosk_status.setObjectName("badgeWarn")
        self.lbl_vosk_status.style().unpolish(self.lbl_vosk_status)
        self.lbl_vosk_status.style().polish(self.lbl_vosk_status)

    def _refresh_quality_combo(self) -> None:
        fmt = self.combo_format.currentData() or "wav"
        self.combo_quality.blockSignals(True)
        self.combo_quality.clear()
        if fmt == "wav":
            self.lbl_quality.setText("Разрядность:")
            self.combo_quality.setEnabled(True)
            for code, lbl in WAV_SUBTYPES:
                self.combo_quality.addItem(lbl, code)
            pos = self.combo_quality.findData(self.settings.get("wav_subtype", "PCM_16"))
            self.combo_quality.setCurrentIndex(max(0, pos))
        elif fmt == "flac":
            self.lbl_quality.setText("Сжатие:")
            self.combo_quality.addItem("Lossless", "lossless")
            self.combo_quality.setEnabled(False)
        else:
            self.lbl_quality.setText("Битрейт:")
            self.combo_quality.setEnabled(True)
            for br in BITRATE_OPTIONS:
                self.combo_quality.addItem(f"{br}bps", br)
            pos = self.combo_quality.findData(self.settings.get("bitrate", "192k"))
            self.combo_quality.setCurrentIndex(max(0, pos))
        self.combo_quality.blockSignals(False)

    def _on_format_changed(self) -> None:
        self._refresh_quality_combo()
        self._save_ui_settings()

    # ------------------------------------------------------------------
    # Engine / Language / Model selection
    # ------------------------------------------------------------------
    def _current_engine(self) -> str:
        return "piper" if self.btn_engine_piper.isChecked() else "silero"

    def _switch_engine(self, engine: str) -> None:
        self._apply_engine_switch(engine)
        self._save_ui_settings()
        self._maybe_autoload_current_model()

    def _apply_engine_switch(self, engine: str) -> None:
        is_piper = engine == "piper"
        self.btn_engine_piper.setChecked(is_piper)
        self.btn_engine_silero.setChecked(not is_piper)
        self.params_stack.setCurrentIndex(0 if is_piper else 1)
        self.ssml_toolbar.setVisible((not is_piper) and self.chk_silero_ssml.isChecked())
        self._populate_languages()

    def _populate_languages(self) -> None:
        engine = self._current_engine()
        self.combo_language.blockSignals(True)
        self.combo_language.clear()
        if engine == "piper":
            self.combo_language.addItem("Все языки", "__ALL__")
            for code, name in self.piper.get_languages():
                self.combo_language.addItem(name, code)
            target = self.settings["piper"].get("language", "ru_RU")
        else:
            for code, name in self.silero.get_languages():
                self.combo_language.addItem(name, code)
            target = self.settings["silero"].get("language", "ru")

        pos = self.combo_language.findData(target)
        self.combo_language.setCurrentIndex(max(0, pos))
        self.combo_language.blockSignals(False)
        self._populate_models()

    def _on_language_changed(self) -> None:
        self._populate_models()
        self._save_ui_settings()

    def _populate_models(self) -> None:
        engine = self._current_engine()
        lang = self.combo_language.currentData()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        if engine == "piper":
            voices = self.piper.get_voices_for_language(lang)
            for v in voices:
                mark = "✓ " if v.is_local else "↓ "
                sp = f", {v.num_speakers} спик." if v.num_speakers > 1 else ""
                sz = f" • {v.size_mb} МБ" if v.size_mb else ""
                self.combo_model.addItem(f"{mark}{v.name} [{v.quality}]{sp}{sz}", v.key)
            target = self.settings["piper"].get("model_key")
        else:
            models = self.silero.get_models_for_language(str(lang))
            for m in models:
                mark = "✓ " if m.is_local else "↓ "
                sz = f" • {m.size_mb} МБ" if m.size_mb else ""
                self.combo_model.addItem(f"{mark}{m.model_name}{sz}", m.model_name)
            target = self.settings["silero"].get("model_name")

        pos = self.combo_model.findData(target)
        self.combo_model.setCurrentIndex(max(0, pos))
        self.combo_model.blockSignals(False)
        self._update_model_buttons_and_info()

    def _on_model_changed(self) -> None:
        self._update_model_buttons_and_info()
        self._save_ui_settings()
        self._maybe_autoload_current_model()

    def _on_speaker_changed(self) -> None:
        self._save_ui_settings()

    def _on_ssml_toggled(self, checked: bool) -> None:
        self.ssml_toolbar.setVisible(self._current_engine() == "silero" and checked)
        self._save_ui_settings()

    def _update_model_buttons_and_info(self) -> None:
        engine = self._current_engine()
        if engine == "piper":
            key = self.combo_model.currentData()
            entry = self.piper.entries.get(key) if key else None
            is_local = bool(entry and entry.is_local)
            self.btn_download_model.setEnabled(bool(entry and entry.files and not is_local))
            self.btn_download_model.setText("Скачана" if is_local else "Скачать модель")
            if entry and not is_local:
                self.lbl_model_info.setText(f"Не скачана ({entry.size_mb} МБ). Нажмите «Скачать модель».")
                self.combo_speaker.clear()
                self.combo_speaker.addItem("Сначала скачайте модель", None)
        else:
            lang = str(self.combo_language.currentData() or "")
            mname = str(self.combo_model.currentData() or "")
            entry = self.silero.entries.get((lang, mname))
            is_local = bool(entry and entry.is_local)
            self.btn_download_model.setEnabled(bool(entry and entry.url and not is_local))
            self.btn_download_model.setText("Скачана" if is_local else "Скачать модель")
            if entry and not is_local:
                self.lbl_model_info.setText("Не скачана. Нажмите «Скачать модель».")
                self.combo_speaker.clear()
                self.combo_speaker.addItem("Сначала скачайте модель", None)

    def _maybe_autoload_current_model(self) -> None:
        engine = self._current_engine()
        if engine == "piper":
            key = self.combo_model.currentData()
            entry = self.piper.entries.get(key) if key else None
            if not entry or not entry.is_local:
                return
            self._set_status(f"Загрузка Piper ({key}) на CPU...")
            self._start_load_worker(lambda: ("piper", self.piper.load(key)))
        else:
            lang = str(self.combo_language.currentData() or "")
            mname = str(self.combo_model.currentData() or "")
            entry = self.silero.entries.get((lang, mname))
            if not entry or not entry.is_local:
                return
            threads = int(self.spin_silero_threads.value())
            self._set_status(f"Загрузка Silero ({mname}) на CPU...")
            self._start_load_worker(lambda: ("silero", self.silero.load(lang, mname, cpu_threads=threads)))

    def _start_load_worker(self, fn: Any) -> None:
        if self._load_worker and self._load_worker.isRunning():
            return
        w = TaskWorker(fn)
        w.finished_ok.connect(self._on_model_loaded)
        w.failed.connect(lambda err: self._set_status(f"Ошибка загрузки модели: {err}"))
        self._load_worker = w
        w.start()

    def _on_model_loaded(self, payload: tuple[str, dict[str, Any]]) -> None:
        engine, info = payload
        if engine != self._current_engine():
            return
        if engine == "piper":
            sp_map = info.get("speaker_id_map", {}) or {"По умолчанию (0)": 0}
            saved_sp = self.settings["piper"].get("speaker_id")
            self.combo_speaker.blockSignals(True)
            self.combo_speaker.clear()
            for name, sid in sp_map.items():
                self.combo_speaker.addItem(f"{name} (ID {sid})", sid)
            pos = self.combo_speaker.findData(saved_sp)
            self.combo_speaker.setCurrentIndex(max(0, pos))
            self.combo_speaker.blockSignals(False)
            self.lbl_model_info.setText(
                f"Загружена (CPU) • {info.get('sample_rate')} Гц • "
                f"спикеров: {info.get('num_speakers')} • голос eSpeak: {info.get('espeak_voice')}"
            )
            self._set_status(f"Piper готов: {info.get('key')}")
        else:
            speakers = info.get("speakers", []) or ["default"]
            saved_sp = self.settings["silero"].get("speaker")
            self.combo_speaker.blockSignals(True)
            self.combo_speaker.clear()
            for sp in speakers:
                self.combo_speaker.addItem(sp, sp)
            pos = self.combo_speaker.findData(saved_sp)
            self.combo_speaker.setCurrentIndex(max(0, pos))
            self.combo_speaker.blockSignals(False)

            srs = info.get("sample_rates", [48000])
            cur_sr = int(self.settings["silero"].get("sample_rate", srs[-1]))
            self.combo_silero_sr.blockSignals(True)
            self.combo_silero_sr.clear()
            for sr in srs:
                self.combo_silero_sr.addItem(f"{sr} Гц", sr)
            pos_sr = self.combo_silero_sr.findData(cur_sr)
            self.combo_silero_sr.setCurrentIndex(pos_sr if pos_sr >= 0 else self.combo_silero_sr.count() - 1)
            self.combo_silero_sr.blockSignals(False)

            self.chk_silero_accent.setEnabled(bool(info.get("supports_put_accent")))
            self.chk_silero_yo.setEnabled(bool(info.get("supports_put_yo")))
            self.chk_silero_stress_homo.setEnabled(bool(info.get("supports_put_stress_homo")))
            self.chk_silero_yo_homo.setEnabled(bool(info.get("supports_put_yo_homo")))
            self.chk_silero_single_vowel.setEnabled(bool(info.get("supports_stress_single_vowel")))
            self.spin_silero_intensity.setEnabled(bool(info.get("supports_intensity")))
            self.chk_silero_ssml.setEnabled(bool(info.get("supports_ssml")))
            self.chk_silero_ssml_wrap.setEnabled(bool(info.get("supports_ssml")))

            params_str = ", ".join(info.get("apply_params", []))
            self.lbl_model_info.setText(
                f"Загружена (CPU) • спикеров: {len(speakers)} • параметры: {params_str}"
            )
            self._set_status(f"Silero готов: {info.get('model_name')}")

    def _reset_piper_defaults(self) -> None:
        info = self.piper.get_model_info()
        if not info:
            return
        self.spin_piper_length.setValue(float(info.get("length_scale", 1.0)))
        self.spin_piper_noise.setValue(float(info.get("noise_scale", 0.667)))
        self.spin_piper_noise_w.setValue(float(info.get("noise_w_scale", 0.8)))
        self.spin_piper_silence.setValue(0.2)
        self.spin_piper_volume.setValue(1.0)
        self.chk_piper_normalize.setChecked(True)
        self._set_status("Параметры Piper сброшены к значениям из конфига модели.")

    def _download_selected_model(self) -> None:
        if self._active_worker and self._active_worker.isRunning():
            return
        engine = self._current_engine()
        if engine == "piper":
            key = self.combo_model.currentData()
            if not key:
                return
            self._set_busy(True)

            def task() -> str:
                self.piper.download_voice(key, progress_cb=worker.emit_progress)
                return key

        else:
            lang = str(self.combo_language.currentData() or "")
            mname = str(self.combo_model.currentData() or "")
            if not lang or not mname:
                return
            self._set_busy(True)

            def task() -> str:
                self.silero.download_model(lang, mname, progress_cb=worker.emit_progress)
                return mname

        worker = TaskWorker(task)
        worker.progress.connect(self._on_progress)

        def done(_res: object) -> None:
            self._set_busy(False)
            self.progress_bar.setValue(100)
            self._populate_models()
            self._maybe_autoload_current_model()

        def fail(err: str) -> None:
            self._set_busy(False)
            self._set_status(f"Ошибка загрузки: {err}")
            QMessageBox.warning(self, "Ошибка загрузки модели", err)

        worker.finished_ok.connect(done)
        worker.failed.connect(fail)
        self._active_worker = worker
        worker.start()

    def _import_local_model(self) -> None:
        engine = self._current_engine()
        if engine == "piper":
            path, _ = QFileDialog.getOpenFileName(
                self, "Выберите модель Piper (.onnx)", "", "ONNX модели (*.onnx)"
            )
            if not path:
                return
            try:
                key = self.piper.import_local_onnx(path)
                self.settings["piper"]["model_key"] = key
                self._populate_languages()
                self._populate_models()
                pos = self.combo_model.findData(key)
                if pos >= 0:
                    self.combo_model.setCurrentIndex(pos)
                self._set_status(f"Модель Piper добавлена: {key}")
            except Exception as exc:
                QMessageBox.warning(self, "Ошибка импорта", str(exc))
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Выберите модель Silero (.pt / .jit)", "", "PyTorch модели (*.pt *.jit)"
            )
            if not path:
                return
            try:
                lang, mname = self.silero.import_local_model(path)
                self.settings["silero"]["language"] = lang
                self.settings["silero"]["model_name"] = mname
                self._populate_languages()
                self._set_status(f"Модель Silero добавлена: {mname}")
            except Exception as exc:
                QMessageBox.warning(self, "Ошибка импорта", str(exc))

    def _refresh_catalog_online(self) -> None:
        engine = self._current_engine()
        self._set_busy(True)
        self._set_status("Обновление каталога моделей...")

        def task() -> None:
            if engine == "piper":
                self.piper.refresh_catalog_online()
            else:
                self.silero.refresh_catalog_online()

        w = TaskWorker(task)
        w.finished_ok.connect(
            lambda _: (
                self._set_busy(False),
                self._populate_languages(),
                self._set_status("Каталог моделей обновлён."),
            )
        )
        w.failed.connect(
            lambda err: (
                self._set_busy(False),
                QMessageBox.warning(self, "Ошибка обновления каталога", err),
            )
        )
        self._active_worker = w
        w.start()

    # ------------------------------------------------------------------
    # Text & File Loading
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                self._load_text_from_path(p)
                return

    def _open_text_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть текстовый файл", "", FILE_DIALOG_FILTER
        )
        if path:
            self._load_text_from_path(Path(path))

    def _load_text_from_path(self, path: Path) -> None:
        self._set_status(f"Чтение файла {path.name}...")
        w = TaskWorker(load_text_file, path)

        def done(text: str) -> None:
            self.text_edit.setPlainText(text)
            self._loaded_file_name = path.stem
            self.lbl_loaded_file.setText(f"[{path.name}]")
            self.edit_filename.setText(path.stem)
            self._set_status(f"Загружен файл: {path.name} ({len(text)} симв.)")

        def fail(err: str) -> None:
            self._set_status(f"Ошибка чтения файла: {err}")
            QMessageBox.warning(self, "Ошибка чтения файла", err)

        w.finished_ok.connect(done)
        w.failed.connect(fail)
        self._active_worker = w
        w.start()

    def _paste_clipboard(self) -> None:
        txt = QApplication.clipboard().text()
        if txt:
            self.text_edit.setPlainText(txt)

    def _clear_text(self) -> None:
        self.text_edit.clear()
        self.lbl_loaded_file.setText("")
        self._loaded_file_name = ""

    def _insert_sample_text(self) -> None:
        if self._current_engine() == "silero":
            info = self.silero.get_model_info()
            ex = info.get("example_text") or ""
            if ex:
                self.text_edit.setPlainText(ex)
                return
        self.text_edit.setPlainText(
            "Привет! Это локальная студия озвучки текста на процессоре. "
            "Поддерживаются движки Piper и Silero, чтение документов различных форматов, "
            "сохранение аудио в WAV, MP3, OGG, FLAC и M4A, а также запись и распознавание речи с микрофона."
        )

    def _wrap_selection(self, open_tag: str, close_tag: str) -> None:
        cursor = self.text_edit.textCursor()
        selected = cursor.selectedText()
        if close_tag:
            cursor.insertText(f"{open_tag}{selected}{close_tag}")
        else:
            cursor.insertText(f"{open_tag}{selected}")
        self.text_edit.setFocus()

    def _update_text_stats(self) -> None:
        text = self.text_edit.toPlainText()
        chars = len(text)
        words = len(text.split()) if text.strip() else 0
        self.lbl_text_stats.setText(f"Символов: {chars} • Слов: {words}")

    # ------------------------------------------------------------------
    # Synthesis / Playback / Export
    # ------------------------------------------------------------------
    def _collect_output_path(self) -> Path:
        folder = Path(self.edit_output_dir.text().strip() or OUTPUT_DIR)
        folder.mkdir(parents=True, exist_ok=True)
        prefix = self.edit_filename.text().strip() or "tts_output"
        # Sanitize filename for Windows
        for ch in '<>:"/\\|?*':
            prefix = prefix.replace(ch, "_")
        fmt = self.combo_format.currentData() or "wav"
        if self.chk_timestamp.isChecked():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"{prefix}_{ts}.{fmt}"
        else:
            fname = f"{prefix}.{fmt}"
        return folder / fname

    def _run_synthesis(self, save_to_disk: bool) -> None:
        if self._active_worker and self._active_worker.isRunning():
            return
        text = self.text_edit.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "Нет текста", "Введите текст или откройте файл для озвучки.")
            return

        engine = self._current_engine()
        if engine == "piper":
            model_key = self.combo_model.currentData()
            entry = self.piper.entries.get(model_key) if model_key else None
            if not entry or not entry.is_local:
                QMessageBox.information(self, "Модель не скачана", "Сначала скачайте выбранную модель Piper.")
                return
            params = {
                "model_key": model_key,
                "speaker_id": self.combo_speaker.currentData(),
                "length_scale": float(self.spin_piper_length.value()),
                "noise_scale": float(self.spin_piper_noise.value()),
                "noise_w_scale": float(self.spin_piper_noise_w.value()),
                "sentence_silence": float(self.spin_piper_silence.value()),
                "volume": float(self.spin_piper_volume.value()),
                "normalize_audio": self.chk_piper_normalize.isChecked(),
            }
        else:
            lang = str(self.combo_language.currentData() or "")
            mname = str(self.combo_model.currentData() or "")
            entry = self.silero.entries.get((lang, mname))
            if not entry or not entry.is_local:
                QMessageBox.information(self, "Модель не скачана", "Сначала скачайте выбранную модель Silero.")
                return
            params = {
                "language": lang,
                "model_name": mname,
                "speaker": self.combo_speaker.currentData(),
                "sample_rate": int(self.combo_silero_sr.currentData() or 48000),
                "put_accent": self.chk_silero_accent.isChecked(),
                "put_yo": self.chk_silero_yo.isChecked(),
                "put_stress_homo": self.chk_silero_stress_homo.isChecked(),
                "put_yo_homo": self.chk_silero_yo_homo.isChecked(),
                "stress_single_vowel": self.chk_silero_single_vowel.isChecked(),
                "intensity": int(self.spin_silero_intensity.value()),
                "ssml_mode": self.chk_silero_ssml.isChecked(),
                "ssml_wrap_auto": self.chk_silero_ssml_wrap.isChecked(),
                "ssml_rate": self.combo_ssml_rate.currentData() or "medium",
                "ssml_pitch": self.combo_ssml_pitch.currentData() or "medium",
                "chunk_silence": float(self.spin_silero_silence.value()),
                "cpu_threads": int(self.spin_silero_threads.value()),
            }

        out_path = self._collect_output_path() if save_to_disk else None
        export_kwargs = {
            "fmt": self.combo_format.currentData() or "wav",
            "bitrate": self.combo_quality.currentData() if self.combo_format.currentData() != "wav" else "192k",
            "wav_subtype": self.combo_quality.currentData() if self.combo_format.currentData() == "wav" else "PCM_16",
            "target_sample_rate": int(self.combo_export_sr.currentData() or 0),
            "channels": int(self.combo_channels.currentData() or 1),
            "normalize": self.chk_normalize_out.isChecked(),
            "post_speed": float(self.spin_post_speed.value()),
            "post_pitch_semitones": float(self.spin_post_pitch.value()),
        }

        self._save_ui_settings()
        self.player.stop()
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self._set_status("Запуск синтеза речи на CPU...")

        def task() -> tuple[np.ndarray, int, Path | None]:
            if engine == "piper":
                audio, sr = self.piper.synthesize(
                    text=text,
                    progress_cb=worker.emit_progress,
                    cancel_check=worker.is_cancelled,
                    **params,
                )
            else:
                audio, sr = self.silero.synthesize(
                    text=text,
                    progress_cb=worker.emit_progress,
                    cancel_check=worker.is_cancelled,
                    **params,
                )
            saved: Path | None = None
            if save_to_disk and out_path is not None:
                worker.emit_progress(96, f"Сохранение в {out_path.name}...")
                saved = export_audio(audio, sr, out_path, **export_kwargs)
            return audio, sr, saved

        worker = TaskWorker(task)
        worker.progress.connect(self._on_progress)

        def done(res: tuple[np.ndarray, int, Path | None]) -> None:
            audio, sr, saved = res
            self._last_audio = audio
            self._last_sr = sr
            self._last_saved_path = saved
            self.btn_replay.setEnabled(True)
            self.btn_save_as.setEnabled(True)
            self._set_busy(False)
            self.progress_bar.setValue(100)
            dur = len(audio) / max(1, sr)
            if saved is not None:
                self._set_status(f"Сохранено ({dur:.1f} с): {saved}")
            else:
                self._set_status(f"Озвучено ({dur:.1f} с, {sr} Гц) — воспроизведение...")
                self._replay_last()

        def fail(err: str) -> None:
            self._set_busy(False)
            self._set_status(f"Ошибка: {err}")
            if "отменён" not in err.lower():
                QMessageBox.warning(self, "Ошибка синтеза", err)

        worker.finished_ok.connect(done)
        worker.failed.connect(fail)
        self._active_worker = worker
        worker.start()

    def _on_preview_clicked(self) -> None:
        self._run_synthesis(save_to_disk=False)

    def _on_save_clicked(self) -> None:
        self._run_synthesis(save_to_disk=True)

    def _on_stop_clicked(self) -> None:
        self.player.stop()
        if self._active_worker and self._active_worker.isRunning():
            self._active_worker.cancel()
            self._set_status("Отмена операции...")
        else:
            self._set_status("Остановлено.")

    def _replay_last(self) -> None:
        if self._last_audio is None:
            return
        dev = self.combo_out_device.currentData()
        self.player.play(self._last_audio, self._last_sr, device=dev)

    def _save_last_as(self) -> None:
        if self._last_audio is None:
            return
        filt = ";;".join(f"{lbl} (*.{ext})" for ext, lbl in EXPORT_FORMATS)
        default_ext = self.combo_format.currentData() or "wav"
        default_path = str(self._collect_output_path().with_suffix(f".{default_ext}"))
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить аудио как...", default_path, filt)
        if not path:
            return
        p = Path(path)
        fmt = p.suffix.lower().lstrip(".") or default_ext
        try:
            saved = export_audio(
                self._last_audio,
                self._last_sr,
                p,
                fmt=fmt,
                bitrate=self.combo_quality.currentData() if self.combo_format.currentData() != "wav" else "192k",
                wav_subtype=self.combo_quality.currentData() if self.combo_format.currentData() == "wav" else "PCM_16",
                target_sample_rate=int(self.combo_export_sr.currentData() or 0),
                channels=int(self.combo_channels.currentData() or 1),
                normalize=self.chk_normalize_out.isChecked(),
                post_speed=float(self.spin_post_speed.value()),
                post_pitch_semitones=float(self.spin_post_pitch.value()),
            )
            self._last_saved_path = saved
            self._set_status(f"Экспортировано: {saved}")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка сохранения", str(exc))

    def _choose_output_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Выберите папку для сохранения", self.edit_output_dir.text())
        if d:
            self.edit_output_dir.setText(d)
            self._save_ui_settings()

    def _open_output_dir(self) -> None:
        d = Path(self.edit_output_dir.text().strip() or OUTPUT_DIR)
        d.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(d))
        else:
            subprocess.Popen(["xdg-open", str(d)])

    # ------------------------------------------------------------------
    # Microphone & STT
    # ------------------------------------------------------------------
    def _toggle_mic_recording(self) -> None:
        if not self.recorder.is_recording:
            try:
                sr = int(self.combo_mic_sr.currentData() or 16000)
                dev = self.combo_in_device.currentData()
                self._rec_seconds = 0
                self.lbl_rec_timer.setText("00:00")
                self.recorder.start(
                    sample_rate=sr,
                    device=dev,
                    on_level=lambda lvl: self.mic_level_signal.emit(lvl),
                )
                self._rec_timer.start()
                self.btn_mic_record.setText("Остановить запись")
                self._set_status("Идёт запись с микрофона...")
            except Exception as exc:
                QMessageBox.warning(self, "Ошибка микрофона", str(exc))
        else:
            self._rec_timer.stop()
            audio = self.recorder.stop()
            self.btn_mic_record.setText("Записать с микрофона")
            if audio.size > 0:
                self._recorded_audio = audio
                self._recorded_sr = self.recorder.sample_rate
                self.btn_mic_play.setEnabled(True)
                self.btn_mic_save.setEnabled(True)
                self.btn_mic_transcribe.setEnabled(True)
                dur = len(audio) / max(1, self._recorded_sr)
                self._set_status(f"Запись завершена ({dur:.1f} с). Можно прослушать, сохранить или распознать.")
            else:
                self._set_status("Запись пуста.")

    def _on_rec_tick(self) -> None:
        self._rec_seconds += 1
        m, s = divmod(self._rec_seconds, 60)
        self.lbl_rec_timer.setText(f"{m:02d}:{s:02d}")

    def _on_mic_level(self, level: float) -> None:
        self.vu_meter.setValue(int(max(0.0, min(1.0, level)) * 100))

    def _play_recording(self) -> None:
        if self._recorded_audio is None:
            return
        dev = self.combo_out_device.currentData()
        self.player.play(self._recorded_audio, self._recorded_sr, device=dev)

    def _save_recording(self) -> None:
        if self._recorded_audio is None:
            return
        ext = self.combo_mic_fmt.currentData() or "wav"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = str(RECORDINGS_DIR / f"mic_{ts}.{ext}")
        filt = ";;".join(f"{lbl} (*.{e})" for e, lbl in EXPORT_FORMATS)
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить запись с микрофона", default_path, filt)
        if not path:
            return
        p = Path(path)
        fmt = p.suffix.lower().lstrip(".") or ext
        try:
            saved = export_audio(self._recorded_audio, self._recorded_sr, p, fmt=fmt)
            self._set_status(f"Запись сохранена: {saved}")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка сохранения записи", str(exc))

    def _transcribe_recording(self) -> None:
        if self._recorded_audio is None:
            return
        self._run_stt(self._recorded_audio, self._recorded_sr)

    def _transcribe_audio_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите аудиофайл для распознавания",
            "",
            "Аудио (*.wav *.mp3 *.ogg *.flac *.m4a *.aac *.opus *.wma);;Все файлы (*.*)",
        )
        if not path:
            return
        self._set_status(f"Декодирование {Path(path).name}...")
        w = TaskWorker(read_audio_file, path)

        def loaded(res: tuple[np.ndarray, int]) -> None:
            audio, sr = res
            self._recorded_audio = audio
            self._recorded_sr = sr
            self.btn_mic_play.setEnabled(True)
            self.btn_mic_save.setEnabled(True)
            self.btn_mic_transcribe.setEnabled(True)
            self._run_stt(audio, sr)

        w.finished_ok.connect(loaded)
        w.failed.connect(lambda err: QMessageBox.warning(self, "Ошибка чтения аудио", err))
        self._stt_worker = w
        w.start()

    def _run_stt(self, audio: np.ndarray, sr: int) -> None:
        backend = self.combo_stt_backend.currentData() or "vosk"
        lang = self.combo_stt_lang.currentData() or "ru-RU"
        self.btn_mic_transcribe.setEnabled(False)
        self._set_status(f"Распознавание речи ({backend})...")

        w = TaskWorker(transcribe_audio, audio, sr, backend=backend, language=lang)

        def done(text: str) -> None:
            self.btn_mic_transcribe.setEnabled(True)
            if not text:
                self._set_status("Речь не распознана (пустой результат).")
                return
            if self.chk_stt_append.isChecked() and self.text_edit.toPlainText().strip():
                self.text_edit.setPlainText(self.text_edit.toPlainText().rstrip() + "\n" + text)
            else:
                self.text_edit.setPlainText(text)
            self._set_status(f"Распознано символов: {len(text)}")

        def fail(err: str) -> None:
            self.btn_mic_transcribe.setEnabled(True)
            self._set_status(f"Ошибка STT: {err}")
            QMessageBox.warning(self, "Ошибка распознавания речи", err)

        w.finished_ok.connect(done)
        w.failed.connect(fail)
        self._stt_worker = w
        w.start()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _set_busy(self, busy: bool) -> None:
        self.btn_preview.setEnabled(not busy)
        self.btn_save.setEnabled(not busy)
        self.btn_download_model.setEnabled(not busy and self.btn_download_model.text() != "Скачана")
        self.btn_refresh_catalog.setEnabled(not busy)

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self._set_status(msg)

    def _open_audiobook_dialog(self) -> None:
        from gui.audiobook_dialog import AudiobookDialog

        dlg = AudiobookDialog(
            silero=self.silero,
            player=self.player,
            default_language=self.settings["silero"].get("language", "ru"),
            default_model=self.settings["silero"].get("model_name", "v5_6_ru"),
            default_sr=int(self.settings["silero"].get("sample_rate", 48000)),
            default_threads=int(self.settings["silero"].get("cpu_threads", 4)),
            parent=self,
        )
        dlg.exec()

    def _open_live_reader(self) -> None:
        from gui.live_reader_dialog import LiveReaderDialog

        dlg = LiveReaderDialog(
            silero=self.silero,
            piper=self.piper,
            initial_text=self.text_edit.toPlainText(),
            initial_engine=self._current_engine(),
            silero_language=self.settings["silero"].get("language", "ru"),
            silero_model=self.settings["silero"].get("model_name", "v5_6_ru"),
            silero_speaker=self.settings["silero"].get("speaker", "xenia"),
            silero_sr=int(self.settings["silero"].get("sample_rate", 24000)),
            silero_threads=int(self.settings["silero"].get("cpu_threads", 4)),
            piper_model=self.settings["piper"].get("model_key", "ru_RU-irina-medium"),
            output_device=self.combo_out_device.currentData(),
            parent=self,
        )
        dlg.exec()

    def _open_dictionary_dialog(self) -> None:
        from gui.dictionary_dialog import DictionaryDialog

        selected = self.text_edit.textCursor().selectedText().strip()
        dlg = DictionaryDialog(
            silero=self.silero,
            player=self.player,
            initial_word=selected,
            silero_language=self.settings["silero"].get("language", "ru"),
            silero_model=self.settings["silero"].get("model_name", "v5_6_ru"),
            silero_speaker=self.settings["silero"].get("speaker", "xenia"),
            silero_sr=int(self.settings["silero"].get("sample_rate", 48000)),
            parent=self,
        )
        dlg.exec()

    def _open_stress_audit(self) -> None:
        from gui.stress_audit_dialog import StressAuditDialog

        text = self.text_edit.toPlainText()
        if not text.strip():
            QMessageBox.information(self, "Нет текста", "Введите текст или откройте файл для проверки ударений.")
            return
        dlg = StressAuditDialog(
            source_text=text,
            silero=self.silero,
            player=self.player,
            silero_language=self.settings["silero"].get("language", "ru"),
            silero_model=self.settings["silero"].get("model_name", "v5_6_ru"),
            silero_speaker=self.settings["silero"].get("speaker", "xenia"),
            silero_sr=int(self.settings["silero"].get("sample_rate", 48000)),
            parent=self,
        )
        if dlg.exec() and dlg.result_text is not None:
            self.text_edit.setPlainText(dlg.result_text)
            self._set_status(
                f"Ударения проверены: добавлено правил в словарь — {dlg.added_rules_count}, текст обновлён."
            )
        elif dlg.added_rules_count > 0:
            self._set_status(f"Добавлено правил в словарь: {dlg.added_rules_count}.")

    def _set_status(self, msg: str) -> None:
        self.lbl_status.setText(msg)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._save_ui_settings()
        self.player.stop()
        if self.recorder.is_recording:
            self.recorder.stop()
        if self._active_worker and self._active_worker.isRunning():
            self._active_worker.cancel()
        super().closeEvent(event)
