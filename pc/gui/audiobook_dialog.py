"""Окно многоголосой озвучки книг (аудиокнига по ролям) на Silero CPU."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from audio_io import BITRATE_OPTIONS, EXPORT_FORMATS, AudioPlayer
from audiobook import (
    NARRATOR_NAME,
    AudiobookProject,
    BookSegment,
    CharacterVoice,
    auto_assign_voices,
    parse_book_file,
    render_audiobook,
    synthesize_segment,
)
from config import OUTPUT_DIR
from engines.silero_engine import SileroEngine
from file_loader import FILE_DIALOG_FILTER
from gui.workers import TaskWorker


class AudiobookDialog(QDialog):
    def __init__(
        self,
        silero: SileroEngine,
        player: AudioPlayer,
        default_language: str = "ru",
        default_model: str = "v5_6_ru",
        default_sr: int = 48000,
        default_threads: int = 4,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Аудиокнига по ролям — Silero (CPU)")
        self.resize(1260, 780)
        self.setMinimumSize(980, 620)

        self.silero = silero
        self.player = player
        self.project = AudiobookProject()
        self.available_speakers: list[str] = ["aidar", "baya", "kseniya", "eugene", "xenia"]
        self._worker: TaskWorker | None = None
        self._preview_worker: TaskWorker | None = None
        self._populating_table = False

        self._default_language = default_language
        self._default_model = default_model
        self._default_sr = default_sr
        self._default_threads = default_threads

        self._build_ui()
        self._populate_silero_models()
        self._refresh_speakers_from_model()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # --- Top toolbar ---
        top_card = QFrame()
        top_card.setObjectName("card")
        top = QHBoxLayout(top_card)
        top.setContentsMargins(10, 8, 10, 8)
        top.setSpacing(8)

        btn_open = QPushButton("Открыть книгу...")
        btn_open.setObjectName("primaryBtn")
        btn_open.clicked.connect(self._open_book_file)
        top.addWidget(btn_open)

        top.addWidget(QLabel("Разбор:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("Авто (диалоги + имена)", "auto")
        self.combo_mode.addItem("По тегам «Имя: текст»", "tags")
        self.combo_mode.addItem("Один голос (автор)", "single")
        top.addWidget(self.combo_mode)

        btn_reparse = QPushButton("Переразобрать")
        btn_reparse.clicked.connect(self._reparse_current_book)
        top.addWidget(btn_reparse)

        btn_load_proj = QPushButton("Открыть проект")
        btn_load_proj.clicked.connect(self._load_project)
        btn_save_proj = QPushButton("Сохранить проект")
        btn_save_proj.clicked.connect(self._save_project)
        btn_dict = QPushButton("Словарь ударений")
        btn_dict.setToolTip("Постоянный словарь ударений (+) и замен произношения для всех книг")
        btn_dict.clicked.connect(self._open_dictionary)
        btn_audit = QPushButton("Проверить ударения")
        btn_audit.setToolTip("Проверить всю книгу на омографы, пропущенную «ё», редкие имена и сохранить исправления со склонениями")
        btn_audit.clicked.connect(self._open_stress_audit)
        top.addWidget(btn_load_proj)
        top.addWidget(btn_save_proj)
        top.addWidget(btn_dict)
        top.addWidget(btn_audit)

        top.addStretch(1)
        self.lbl_stats = QLabel("Книга не загружена")
        self.lbl_stats.setObjectName("muted")
        top.addWidget(self.lbl_stats)
        root.addWidget(top_card)

        # --- Model & Voice controls strip ---
        model_card = QFrame()
        model_card.setObjectName("card")
        ml = QHBoxLayout(model_card)
        ml.setContentsMargins(10, 7, 10, 7)
        ml.setSpacing(8)

        ml.addWidget(QLabel("Модель Silero:"))
        self.combo_model = QComboBox()
        self.combo_model.setMinimumWidth(190)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        ml.addWidget(self.combo_model)

        ml.addWidget(QLabel("Частота:"))
        self.combo_sr = QComboBox()
        for sr in (8000, 24000, 48000):
            self.combo_sr.addItem(f"{sr} Гц", sr)
        self.combo_sr.setCurrentIndex(max(0, self.combo_sr.findData(self._default_sr)))
        ml.addWidget(self.combo_sr)

        ml.addWidget(QLabel("Потоки CPU:"))
        self.spin_threads = QSpinBox()
        self.spin_threads.setRange(1, max(1, os.cpu_count() or 4))
        self.spin_threads.setValue(self._default_threads)
        ml.addWidget(self.spin_threads)

        self.chk_accent = QCheckBox("Ударения")
        self.chk_accent.setChecked(True)
        self.chk_yo = QCheckBox("Ё")
        self.chk_yo.setChecked(True)
        self.chk_homo = QCheckBox("Омографы (v5)")
        self.chk_homo.setChecked(True)
        ml.addWidget(self.chk_accent)
        ml.addWidget(self.chk_yo)
        ml.addWidget(self.chk_homo)
        ml.addStretch(1)
        root.addWidget(model_card)

        # --- Main splitter: Characters | Segments ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(6)

        # Left: Characters & voices
        left_card = QFrame()
        left_card.setObjectName("card")
        lv = QVBoxLayout(left_card)
        lv.setContentsMargins(10, 8, 10, 8)
        lv.setSpacing(6)

        lh = QHBoxLayout()
        lt = QLabel("Персонажи и назначенные голоса")
        lt.setObjectName("sectionTitle")
        lh.addWidget(lt)
        lh.addStretch(1)
        btn_add_char = QPushButton("+ Персонаж")
        btn_add_char.clicked.connect(self._add_character)
        btn_auto = QPushButton("Авто-голоса")
        btn_auto.setToolTip("Автоматически распределить голоса Silero с учётом пола персонажа")
        btn_auto.clicked.connect(self._auto_assign_clicked)
        lh.addWidget(btn_add_char)
        lh.addWidget(btn_auto)
        lv.addLayout(lh)

        self.tbl_chars = QTableWidget(0, 7)
        self.tbl_chars.setHorizontalHeaderLabels(
            ["Персонаж", "Шт.", "Голос Silero", "Сила", "Темп", "Тон (±)", "Тест"]
        )
        self.tbl_chars.verticalHeader().setVisible(False)
        self.tbl_chars.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        hdr = self.tbl_chars.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, w in [(1, 40), (2, 110), (3, 52), (4, 62), (5, 62), (6, 46)]:
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.tbl_chars.setColumnWidth(col, w)
        lv.addWidget(self.tbl_chars, 1)

        c_hint = QLabel(
            "Совет: изменяя «Тон (±полутонов)» и «Темп», из 5 голосов Silero можно получить 15+ разных персонажей."
        )
        c_hint.setObjectName("muted")
        c_hint.setWordWrap(True)
        lv.addWidget(c_hint)

        # Right: Book segments
        right_card = QFrame()
        right_card.setObjectName("card")
        rv = QVBoxLayout(right_card)
        rv.setContentsMargins(10, 8, 10, 8)
        rv.setSpacing(6)

        rh = QHBoxLayout()
        rt = QLabel("Сценарий / реплики книги")
        rt.setObjectName("sectionTitle")
        rh.addWidget(rt)
        rh.addStretch(1)
        btn_bulk = QPushButton("Назначить выбранным...")
        btn_bulk.clicked.connect(self._bulk_assign_character)
        btn_merge = QPushButton("Объединить")
        btn_merge.setToolTip("Объединить выделенные подряд строки в одну реплику")
        btn_merge.clicked.connect(self._merge_selected_segments)
        btn_del = QPushButton("Удалить")
        btn_del.clicked.connect(self._delete_selected_segments)
        for b in (btn_bulk, btn_merge, btn_del):
            rh.addWidget(b)
        rv.addLayout(rh)

        self.tbl_segs = QTableWidget(0, 4)
        self.tbl_segs.setHorizontalHeaderLabels(["#", "Персонаж", "Текст реплики", "▶"])
        self.tbl_segs.verticalHeader().setVisible(False)
        self.tbl_segs.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        sh = self.tbl_segs.horizontalHeader()
        sh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl_segs.setColumnWidth(0, 44)
        sh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.tbl_segs.setColumnWidth(1, 165)
        sh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        sh.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tbl_segs.setColumnWidth(3, 40)
        self.tbl_segs.itemChanged.connect(self._on_segment_text_edited)
        rv.addWidget(self.tbl_segs, 1)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, 1)

        # --- Bottom export bar ---
        out_card = QFrame()
        out_card.setObjectName("card")
        ov = QVBoxLayout(out_card)
        ov.setContentsMargins(10, 8, 10, 8)
        ov.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(QLabel("Формат:"))
        self.combo_fmt = QComboBox()
        for ext, label in EXPORT_FORMATS:
            self.combo_fmt.addItem(ext.upper(), ext)
        self.combo_fmt.setCurrentIndex(max(0, self.combo_fmt.findData("mp3")))
        row1.addWidget(self.combo_fmt)

        row1.addWidget(QLabel("Битрейт:"))
        self.combo_bitrate = QComboBox()
        for br in BITRATE_OPTIONS:
            self.combo_bitrate.addItem(br, br)
        self.combo_bitrate.setCurrentIndex(max(0, self.combo_bitrate.findData("192k")))
        row1.addWidget(self.combo_bitrate)

        self.chk_norm = QCheckBox("Нормализация (-16 LUFS)")
        self.chk_norm.setChecked(True)
        row1.addWidget(self.chk_norm)

        self.chk_save_parts = QCheckBox("Также сохранять реплики по отдельности")
        row1.addWidget(self.chk_save_parts)

        row1.addWidget(QLabel("Папка:"))
        self.edit_out_dir = QLineEdit(str(OUTPUT_DIR / "audiobooks"))
        row1.addWidget(self.edit_out_dir, 1)
        btn_dir = QPushButton("Обзор...")
        btn_dir.clicked.connect(self._choose_out_dir)
        row1.addWidget(btn_dir)
        ov.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(250)
        row2.addWidget(self.progress)

        self.lbl_status = QLabel("Откройте файл книги (.fb2, .epub, .docx, .pdf, .txt, .rtf) для старта.")
        self.lbl_status.setObjectName("muted")
        row2.addWidget(self.lbl_status, 1)

        self.btn_stop = QPushButton("Стоп")
        self.btn_stop.clicked.connect(self._stop_all)
        self.btn_open_folder = QPushButton("Открыть папку")
        self.btn_open_folder.clicked.connect(self._open_out_dir)
        self.btn_render = QPushButton("Собрать аудиокнигу")
        self.btn_render.setObjectName("successBtn")
        self.btn_render.clicked.connect(self._render_clicked)
        row2.addWidget(self.btn_stop)
        row2.addWidget(self.btn_open_folder)
        row2.addWidget(self.btn_render)
        ov.addLayout(row2)
        root.addWidget(out_card)

    # ------------------------------------------------------------------
    # Silero models & speakers
    # ------------------------------------------------------------------
    def _populate_silero_models(self) -> None:
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        locals_list = [e for e in self.silero.entries.values() if e.is_local]
        locals_list.sort(key=lambda e: (0 if e.language == "ru" else 1, e.language, e.model_name))
        target_idx = 0
        for i, e in enumerate(locals_list):
            self.combo_model.addItem(f"[{e.language}] {e.model_name}", (e.language, e.model_name))
            if e.language == self._default_language and e.model_name == self._default_model:
                target_idx = i
        if self.combo_model.count() > 0:
            self.combo_model.setCurrentIndex(target_idx)
        self.combo_model.blockSignals(False)

    def _selected_model(self) -> tuple[str, str]:
        data = self.combo_model.currentData()
        if data:
            return data[0], data[1]
        return self._default_language, self._default_model

    def _on_model_changed(self) -> None:
        self._refresh_speakers_from_model()

    def _refresh_speakers_from_model(self) -> None:
        lang, mname = self._selected_model()
        self.lbl_status.setText(f"Загрузка модели Silero {mname}...")
        w = TaskWorker(self.silero.load, lang, mname, cpu_threads=int(self.spin_threads.value()))

        def done(info: dict[str, Any]) -> None:
            sps = info.get("speakers", []) or ["xenia"]
            self.available_speakers = sps
            srs = info.get("sample_rates", [48000])
            cur_sr = int(self.combo_sr.currentData() or self._default_sr)
            self.combo_sr.blockSignals(True)
            self.combo_sr.clear()
            for sr in srs:
                self.combo_sr.addItem(f"{sr} Гц", sr)
            pos = self.combo_sr.findData(cur_sr)
            self.combo_sr.setCurrentIndex(pos if pos >= 0 else self.combo_sr.count() - 1)
            self.combo_sr.blockSignals(False)
            self._populate_chars_table()
            self.lbl_status.setText(f"Silero готов: {mname} (голосов: {len(sps)})")

        w.finished_ok.connect(done)
        w.failed.connect(lambda err: self.lbl_status.setText(f"Ошибка модели: {err}"))
        self._preview_worker = w
        w.start()

    # ------------------------------------------------------------------
    # Book loading & project management
    # ------------------------------------------------------------------
    def _open_book_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите файл книги", "", FILE_DIALOG_FILTER
        )
        if not path:
            return
        self._load_book(Path(path))

    def _reparse_current_book(self) -> None:
        if not self.project.source_path:
            QMessageBox.information(self, "Нет книги", "Сначала откройте файл книги.")
            return
        self._load_book(Path(self.project.source_path))

    def _load_book(self, path: Path) -> None:
        mode = self.combo_mode.currentData() or "auto"
        self.lbl_status.setText(f"Разбор книги {path.name}...")
        w = TaskWorker(parse_book_file, path, mode=mode, available_speakers=self.available_speakers)

        def done(proj: AudiobookProject) -> None:
            self.project = proj
            self._refresh_all_tables()
            self.lbl_status.setText(
                f"Загружена «{path.name}»: {len(proj.segments)} реплик, {len(proj.characters)} персонажей."
            )

        def fail(err: str) -> None:
            QMessageBox.warning(self, "Ошибка разбора книги", err)
            self.lbl_status.setText(f"Ошибка: {err}")

        w.finished_ok.connect(done)
        w.failed.connect(fail)
        self._preview_worker = w
        w.start()

    def _save_project(self) -> None:
        if not self.project.segments:
            return
        default_p = str((OUTPUT_DIR / "audiobooks" / f"{self.project.title}_project.json"))
        Path(default_p).parent.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить проект аудиокниги", default_p, "Проект аудиокниги (*.json)"
        )
        if path:
            self.project.save(path)
            self.lbl_status.setText(f"Проект сохранён: {Path(path).name}")

    def _load_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть проект аудиокниги", "", "Проект аудиокниги (*.json)"
        )
        if not path:
            return
        try:
            self.project = AudiobookProject.load(path)
            self._refresh_all_tables()
            self.lbl_status.setText(f"Проект загружен: {Path(path).name}")
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка загрузки проекта", str(exc))

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------
    def _refresh_all_tables(self) -> None:
        self._populate_chars_table()
        self._populate_segs_table()
        self._update_stats()

    def _update_stats(self) -> None:
        total_chars = sum(len(s.text) for s in self.project.segments)
        est_min = max(1, round(total_chars / 900)) if total_chars else 0
        self.lbl_stats.setText(
            f"Реплик: {len(self.project.segments)} • Персонажей: {len(self.project.characters)} "
            f"• Симв.: {total_chars} • ~{est_min} мин"
        )

    def _populate_chars_table(self) -> None:
        counts = self.project.count_by_character()
        chars = list(self.project.characters.values())
        self.tbl_chars.setRowCount(len(chars))
        for row, cv in enumerate(chars):
            name_item = QTableWidgetItem(cv.name)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_chars.setItem(row, 0, name_item)

            cnt_item = QTableWidgetItem(str(counts.get(cv.name, 0)))
            cnt_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            cnt_item.setFlags(cnt_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_chars.setItem(row, 1, cnt_item)

            cb_sp = QComboBox()
            for sp in self.available_speakers:
                cb_sp.addItem(sp, sp)
            pos = cb_sp.findData(cv.speaker)
            if pos >= 0:
                cb_sp.setCurrentIndex(pos)
            cb_sp.currentIndexChanged.connect(
                lambda _=0, c=cv, box=cb_sp: setattr(c, "speaker", box.currentData() or c.speaker)
            )
            self.tbl_chars.setCellWidget(row, 2, cb_sp)

            sp_int = QSpinBox()
            sp_int.setRange(1, 5)
            sp_int.setValue(int(cv.intensity))
            sp_int.valueChanged.connect(lambda v, c=cv: setattr(c, "intensity", int(v)))
            self.tbl_chars.setCellWidget(row, 3, sp_int)

            sp_spd = QDoubleSpinBox()
            sp_spd.setRange(0.6, 1.8)
            sp_spd.setSingleStep(0.05)
            sp_spd.setValue(float(cv.speed))
            sp_spd.valueChanged.connect(lambda v, c=cv: setattr(c, "speed", float(v)))
            self.tbl_chars.setCellWidget(row, 4, sp_spd)

            sp_pit = QDoubleSpinBox()
            sp_pit.setRange(-8.0, 8.0)
            sp_pit.setSingleStep(0.5)
            sp_pit.setValue(float(cv.pitch_semitones))
            sp_pit.valueChanged.connect(lambda v, c=cv: setattr(c, "pitch_semitones", float(v)))
            self.tbl_chars.setCellWidget(row, 5, sp_pit)

            btn_play = QPushButton("▶")
            btn_play.clicked.connect(lambda _=False, cname=cv.name: self._preview_character(cname))
            self.tbl_chars.setCellWidget(row, 6, btn_play)

            self.tbl_chars.setRowHeight(row, 32)

    def _populate_segs_table(self) -> None:
        self._populating_table = True
        try:
            char_names = list(self.project.characters.keys())
            self.tbl_segs.setRowCount(len(self.project.segments))
            for row, seg in enumerate(self.project.segments):
                num_item = QTableWidgetItem(str(row + 1))
                num_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                num_item.setFlags(num_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.tbl_segs.setItem(row, 0, num_item)

                cb = QComboBox()
                for cn in char_names:
                    cb.addItem(cn, cn)
                pos = cb.findData(seg.character)
                if pos >= 0:
                    cb.setCurrentIndex(pos)
                cb.currentIndexChanged.connect(
                    lambda _=0, r=row, box=cb: self._on_segment_char_changed(r, box.currentData())
                )
                self.tbl_segs.setCellWidget(row, 1, cb)

                txt_item = QTableWidgetItem(seg.text)
                self.tbl_segs.setItem(row, 2, txt_item)

                btn_p = QPushButton("▶")
                btn_p.clicked.connect(lambda _=False, r=row: self._preview_segment(r))
                self.tbl_segs.setCellWidget(row, 3, btn_p)
                self.tbl_segs.setRowHeight(row, 30)
        finally:
            self._populating_table = False

    def _on_segment_char_changed(self, row: int, new_char: str | None) -> None:
        if self._populating_table or not new_char:
            return
        if 0 <= row < len(self.project.segments):
            self.project.segments[row].character = new_char
            self._populate_chars_table()

    def _on_segment_text_edited(self, item: QTableWidgetItem) -> None:
        if self._populating_table or item.column() != 2:
            return
        row = item.row()
        if 0 <= row < len(self.project.segments):
            self.project.segments[row].text = item.text()
            self._update_stats()

    def _add_character(self) -> None:
        name, ok = QInputDialog.getText(self, "Новый персонаж", "Имя персонажа:")
        name = name.strip()
        if ok and name and name not in self.project.characters:
            sp = self.available_speakers[0] if self.available_speakers else "xenia"
            self.project.characters[name] = CharacterVoice(name=name, speaker=sp)
            self._refresh_all_tables()

    def _auto_assign_clicked(self) -> None:
        auto_assign_voices(self.project.characters, self.available_speakers)
        self._populate_chars_table()
        self.lbl_status.setText("Голоса автоматически распределены между персонажами.")

    def _bulk_assign_character(self) -> None:
        rows = sorted({idx.row() for idx in self.tbl_segs.selectedIndexes()})
        if not rows:
            QMessageBox.information(self, "Выбор строк", "Выделите одну или несколько реплик.")
            return
        names = list(self.project.characters.keys())
        if not names:
            return
        chosen, ok = QInputDialog.getItem(
            self, "Назначить персонажа", f"Для {len(rows)} выбранных строк:", names, 0, False
        )
        if not ok or not chosen:
            return
        for r in rows:
            if 0 <= r < len(self.project.segments):
                self.project.segments[r].character = chosen
        self._refresh_all_tables()

    def _merge_selected_segments(self) -> None:
        rows = sorted({idx.row() for idx in self.tbl_segs.selectedIndexes()})
        if len(rows) < 2:
            return
        first = rows[0]
        merged_text = " ".join(self.project.segments[r].text.strip() for r in rows)
        self.project.segments[first].text = merged_text
        for r in reversed(rows[1:]):
            del self.project.segments[r]
        self._refresh_all_tables()

    def _delete_selected_segments(self) -> None:
        rows = sorted({idx.row() for idx in self.tbl_segs.selectedIndexes()}, reverse=True)
        if not rows:
            return
        for r in rows:
            if 0 <= r < len(self.project.segments):
                del self.project.segments[r]
        self._refresh_all_tables()

    # ------------------------------------------------------------------
    # Preview & Render
    # ------------------------------------------------------------------
    def _preview_character(self, char_name: str) -> None:
        cv = self.project.characters.get(char_name)
        if not cv:
            return
        sample_txt = f"Привет! Я говорю голосом персонажа {char_name}."
        for s in self.project.segments:
            if s.character == char_name and s.text.strip():
                sample_txt = s.text.strip()[:200]
                break
        self._play_seg_async(BookSegment(character=char_name, text=sample_txt), cv)

    def _preview_segment(self, row: int) -> None:
        if not (0 <= row < len(self.project.segments)):
            return
        seg = self.project.segments[row]
        cv = self.project.characters.get(seg.character) or CharacterVoice(name=seg.character)
        self._play_seg_async(seg, cv)

    def _play_seg_async(self, seg: BookSegment, cv: CharacterVoice) -> None:
        lang, mname = self._selected_model()
        sr = int(self.combo_sr.currentData() or 48000)
        threads = int(self.spin_threads.value())
        self.player.stop()
        self.lbl_status.setText(f"Озвучка пробы: {cv.name} ({cv.speaker})...")

        w = TaskWorker(
            synthesize_segment,
            engine=self.silero,
            segment=seg,
            char_voice=cv,
            language=lang,
            model_name=mname,
            sample_rate=sr,
            put_accent=self.chk_accent.isChecked(),
            put_yo=self.chk_yo.isChecked(),
            put_stress_homo=self.chk_homo.isChecked(),
            put_yo_homo=self.chk_homo.isChecked(),
            stress_single_vowel=True,
            cpu_threads=threads,
        )

        def done(res: tuple[Any, int]) -> None:
            audio, out_sr = res
            self.player.play(audio, out_sr)
            self.lbl_status.setText(f"Воспроизведение: {cv.name} ({cv.speaker})")

        w.finished_ok.connect(done)
        w.failed.connect(lambda err: self.lbl_status.setText(f"Ошибка пробы: {err}"))
        self._preview_worker = w
        w.start()

    def _render_clicked(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        if not self.project.segments:
            QMessageBox.information(self, "Пустая книга", "Сначала откройте файл книги.")
            return

        lang, mname = self._selected_model()
        sr = int(self.combo_sr.currentData() or 48000)
        fmt = self.combo_fmt.currentData() or "mp3"
        br = self.combo_bitrate.currentData() or "192k"
        out_dir = Path(self.edit_out_dir.text().strip() or (OUTPUT_DIR / "audiobooks"))
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = "".join("_" if c in '<>:"/\\|?*' else c for c in (self.project.title or "audiobook"))
        out_path = out_dir / f"{safe_title}_{ts}.{fmt}"
        parts_dir = (out_dir / f"{safe_title}_{ts}_parts") if self.chk_save_parts.isChecked() else None

        self.btn_render.setEnabled(False)
        self.progress.setValue(0)
        self.lbl_status.setText("Запуск сборки многоголосой аудиокниги...")

        def task() -> Path:
            return render_audiobook(
                project=self.project,
                engine=self.silero,
                output_path=out_path,
                language=lang,
                model_name=mname,
                sample_rate=sr,
                put_accent=self.chk_accent.isChecked(),
                put_yo=self.chk_yo.isChecked(),
                put_stress_homo=self.chk_homo.isChecked(),
                put_yo_homo=self.chk_homo.isChecked(),
                stress_single_vowel=True,
                cpu_threads=int(self.spin_threads.value()),
                fmt=fmt,
                bitrate=br,
                normalize=self.chk_norm.isChecked(),
                save_parts_dir=parts_dir,
                progress_cb=worker.emit_progress,
                cancel_check=worker.is_cancelled,
            )

        worker = TaskWorker(task)
        worker.progress.connect(lambda p, m: (self.progress.setValue(p), self.lbl_status.setText(m)))

        def done(saved: Path) -> None:
            self.btn_render.setEnabled(True)
            self.progress.setValue(100)
            self.lbl_status.setText(f"Готово: {saved}")
            QMessageBox.information(self, "Аудиокнига готова", f"Сохранено:\n{saved}")

        def fail(err: str) -> None:
            self.btn_render.setEnabled(True)
            self.lbl_status.setText(f"Ошибка: {err}")
            if "отмен" not in err.lower():
                QMessageBox.warning(self, "Ошибка сборки", err)

        worker.finished_ok.connect(done)
        worker.failed.connect(fail)
        self._worker = worker
        worker.start()

    def _stop_all(self) -> None:
        self.player.stop()
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self.lbl_status.setText("Отмена сборки...")

    def _choose_out_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Папка для аудиокниг", self.edit_out_dir.text())
        if d:
            self.edit_out_dir.setText(d)

    def _open_out_dir(self) -> None:
        d = Path(self.edit_out_dir.text().strip() or (OUTPUT_DIR / "audiobooks"))
        d.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(d))
        else:
            subprocess.Popen(["xdg-open", str(d)])

    def _open_dictionary(self) -> None:
        from gui.dictionary_dialog import DictionaryDialog

        lang, mname = self._selected_model()
        sp = self.available_speakers[0] if self.available_speakers else "xenia"
        dlg = DictionaryDialog(
            silero=self.silero,
            player=self.player,
            silero_language=lang,
            silero_model=mname,
            silero_speaker=sp,
            silero_sr=int(self.combo_sr.currentData() or 48000),
            parent=self,
        )
        dlg.exec()

    def _open_stress_audit(self) -> None:
        from gui.stress_audit_dialog import StressAuditDialog
        from pronunciation import apply_pronunciation

        if not self.project.segments:
            QMessageBox.information(self, "Пустая книга", "Сначала откройте файл книги.")
            return
        full_text = "\n".join(s.text for s in self.project.segments)
        lang, mname = self._selected_model()
        sp = self.available_speakers[0] if self.available_speakers else "xenia"
        dlg = StressAuditDialog(
            source_text=full_text,
            silero=self.silero,
            player=self.player,
            silero_language=lang,
            silero_model=mname,
            silero_speaker=sp,
            silero_sr=int(self.combo_sr.currentData() or 48000),
            parent=self,
        )
        if dlg.exec() and dlg.result_text is not None:
            # Re-apply updated dictionary to every segment cleanly
            for seg in self.project.segments:
                seg.text = apply_pronunciation(seg.text, engine="silero")
            self._populate_segs_table()
            self.lbl_status.setText(
                f"Аудит книги завершён: сохранено правил — {dlg.added_rules_count}, реплики обновлены."
            )
        elif dlg.added_rules_count > 0:
            self.lbl_status.setText(f"Сохранено правил в словарь: {dlg.added_rules_count}.")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.player.stop()
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
        super().closeEvent(event)
