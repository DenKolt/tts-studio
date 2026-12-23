"""Окно «Живая читалка»: потоковый синтез прямо в ОЗУ (0 аудиофайлов) + караоке-анимация слов."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QColor, QFont, QMouseEvent, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from engines.piper_engine import PiperEngine
from engines.silero_engine import SileroEngine
from file_loader import FILE_DIALOG_FILTER, load_text_file
from live_reader import (
    LiveReaderEngine,
    ReaderConfig,
    ReaderSentence,
    get_bookmark,
    sentences_from_project_dict,
    split_text_to_sentences,
)


class _ClickableReaderEdit(QTextEdit):
    """QTextEdit с кликом по любому слову/предложению для мгновенного перехода чтения."""

    clicked_pos = pyqtSignal(int)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            cursor = self.cursorForPosition(event.pos())
            self.clicked_pos.emit(cursor.position())


class LiveReaderDialog(QDialog):
    sig_sentence = pyqtSignal(int, str)
    sig_word = pyqtSignal(int, int)
    sig_buffer = pyqtSignal(int)
    sig_status = pyqtSignal(str)
    sig_finished = pyqtSignal()
    sig_error = pyqtSignal(str)

    def __init__(
        self,
        silero: SileroEngine,
        piper: PiperEngine,
        initial_text: str = "",
        initial_engine: str = "silero",
        silero_language: str = "ru",
        silero_model: str = "v5_6_ru",
        silero_speaker: str = "xenia",
        silero_sr: int = 24000,
        silero_threads: int = 4,
        piper_model: str = "ru_RU-irina-medium",
        output_device: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Живая читалка — потоковая озвучка без аудиофайлов")
        self.resize(1180, 760)
        self.setMinimumSize(860, 560)

        self.silero = silero
        self.piper = piper
        self._init_text = initial_text
        self._init_engine = initial_engine
        self._s_lang = silero_language
        self._s_model = silero_model
        self._s_speaker = silero_speaker
        self._s_sr = silero_sr
        self._s_threads = silero_threads
        self._p_model = piper_model
        self._out_device = output_device

        self._font_size = 17
        self._sentences: list[ReaderSentence] = []
        # Character span of each sentence inside QTextEdit document: (start, end)
        self._sent_spans: list[tuple[int, int]] = []
        # Offset where sentence body starts (after optional "[Имя] " prefix)
        self._sent_body_offsets: list[int] = []
        self._active_sent_idx = -1
        self._active_word_idx = -1
        self._source_key = ""
        self._use_project_cast = False
        self._project_cast: dict[str, dict[str, Any]] = {}
        self._updating_slider = False

        self.reader = LiveReaderEngine(
            silero=silero,
            piper=piper,
            on_sentence=lambda i, ch: self.sig_sentence.emit(i, ch),
            on_word=lambda s, w: self.sig_word.emit(s, w),
            on_buffer=lambda q: self.sig_buffer.emit(q),
            on_status=lambda m: self.sig_status.emit(m),
            on_finished=lambda: self.sig_finished.emit(),
            on_error=lambda e: self.sig_error.emit(e),
        )

        self.sig_sentence.connect(self._on_sentence_active)
        self.sig_word.connect(self._on_word_active)
        self.sig_buffer.connect(self._on_buffer_update)
        self.sig_status.connect(lambda m: self.lbl_status.setText(m))
        self.sig_finished.connect(self._on_playback_finished)
        self.sig_error.connect(self._on_error)

        self._build_ui()
        self._populate_models()
        self._push_config()

        if initial_text.strip():
            self._load_plain_text(initial_text, source_key="editor_buffer", label="Текст из редактора")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # --- Top bar ---
        top_card = QFrame()
        top_card.setObjectName("card")
        top = QHBoxLayout(top_card)
        top.setContentsMargins(10, 8, 10, 8)
        top.setSpacing(7)

        btn_book = QPushButton("Открыть книгу...")
        btn_book.setObjectName("primaryBtn")
        btn_book.clicked.connect(self._open_book)

        btn_proj = QPushButton("Проект ролей (.json)")
        btn_proj.setToolTip("Открыть размеченную книгу: персонажи будут меняться голосами в реальном времени!")
        btn_proj.clicked.connect(self._open_project_json)

        btn_from_ed = QPushButton("Из редактора")
        btn_from_ed.clicked.connect(self._take_from_editor)

        btn_dict = QPushButton("Словарь ударений")
        btn_dict.setToolTip("Выделите слово в тексте и сохраните правильное ударение (+) со склонениями")
        btn_dict.clicked.connect(self._open_dictionary)

        for b in (btn_book, btn_proj, btn_from_ed, btn_dict):
            top.addWidget(b)

        top.addStretch(1)

        btn_fm = QPushButton("A−")
        btn_fm.setFixedWidth(36)
        btn_fm.clicked.connect(lambda: self._change_font(-2))
        btn_fp = QPushButton("A+")
        btn_fp.setFixedWidth(36)
        btn_fp.clicked.connect(lambda: self._change_font(2))
        self.chk_autoscroll = QCheckBox("Автоскролл")
        self.chk_autoscroll.setChecked(True)
        top.addWidget(btn_fm)
        top.addWidget(btn_fp)
        top.addWidget(self.chk_autoscroll)

        self.lbl_ram_badge = QLabel("ОЗУ: 0 предл. • 0 МБ на диске")
        self.lbl_ram_badge.setObjectName("badgeOk")
        top.addWidget(self.lbl_ram_badge)
        root.addWidget(top_card)

        # --- Reader text surface ---
        self.viewer = _ClickableReaderEdit()
        self.viewer.setReadOnly(True)
        self.viewer.setStyleSheet(
            "QTextEdit { background-color: #10141c; color: #dce3ee; "
            "border: 1px solid #263042; border-radius: 10px; padding: 20px 28px; }"
        )
        self.viewer.setFont(QFont("Georgia", self._font_size))
        self.viewer.setPlaceholderText(
            "Откройте книгу (.fb2, .epub, .docx, .pdf, .txt), проект ролей (.json) или нажмите «Из редактора».\n"
            "Кликните по любому предложению, чтобы мгновенно начать чтение с этого места."
        )
        self.viewer.clicked_pos.connect(self._on_viewer_clicked)
        root.addWidget(self.viewer, 1)

        # --- Live engine & playback bar ---
        bot_card = QFrame()
        bot_card.setObjectName("card")
        bv = QVBoxLayout(bot_card)
        bv.setContentsMargins(10, 8, 10, 8)
        bv.setSpacing(6)

        # Row 1: live voice controls
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(QLabel("Движок:"))
        self.combo_engine = QComboBox()
        self.combo_engine.addItem("Silero (CPU)", "silero")
        self.combo_engine.addItem("Piper (CPU)", "piper")
        self.combo_engine.setCurrentIndex(0 if self._init_engine == "silero" else 1)
        self.combo_engine.currentIndexChanged.connect(self._on_engine_changed)
        r1.addWidget(self.combo_engine)

        r1.addWidget(QLabel("Модель:"))
        self.combo_model = QComboBox()
        self.combo_model.setMinimumWidth(190)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        r1.addWidget(self.combo_model)

        r1.addWidget(QLabel("Голос:"))
        self.combo_voice = QComboBox()
        self.combo_voice.setMinimumWidth(115)
        self.combo_voice.currentIndexChanged.connect(self._push_config)
        r1.addWidget(self.combo_voice)

        r1.addWidget(QLabel("Тон (Silero):"))
        self.combo_pitch = QComboBox()
        for val, lbl in [
            ("x-low", "Оч. низкий"),
            ("low", "Низкий"),
            ("medium", "Обычный"),
            ("high", "Высокий"),
            ("x-high", "Оч. высокий"),
        ]:
            self.combo_pitch.addItem(lbl, val)
        self.combo_pitch.setCurrentIndex(2)
        self.combo_pitch.currentIndexChanged.connect(self._push_config)
        r1.addWidget(self.combo_pitch)

        r1.addWidget(QLabel("Сила:"))
        self.spin_intensity = QSpinBox()
        self.spin_intensity.setRange(1, 5)
        self.spin_intensity.setValue(3)
        self.spin_intensity.valueChanged.connect(self._push_config)
        r1.addWidget(self.spin_intensity)

        r1.addWidget(QLabel("Скорость (Piper):"))
        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(0.4, 2.0)
        self.spin_speed.setSingleStep(0.05)
        self.spin_speed.setValue(1.0)
        self.spin_speed.setSuffix("×")
        self.spin_speed.setToolTip("length_scale для Piper (<1.0 быстрее, >1.0 медленнее)")
        self.spin_speed.valueChanged.connect(self._push_config)
        r1.addWidget(self.spin_speed)

        r1.addWidget(QLabel("Пауза:"))
        self.spin_pause = QSpinBox()
        self.spin_pause.setRange(0, 1500)
        self.spin_pause.setSingleStep(50)
        self.spin_pause.setValue(220)
        self.spin_pause.setSuffix(" мс")
        self.spin_pause.valueChanged.connect(self._push_config)
        r1.addWidget(self.spin_pause)

        r1.addWidget(QLabel("Громк.:"))
        self.spin_vol = QDoubleSpinBox()
        self.spin_vol.setRange(0.1, 2.0)
        self.spin_vol.setSingleStep(0.1)
        self.spin_vol.setValue(1.0)
        self.spin_vol.setSuffix("×")
        self.spin_vol.valueChanged.connect(self._push_config)
        r1.addWidget(self.spin_vol)

        self.chk_use_cast = QCheckBox("Роли персонажей")
        self.chk_use_cast.setEnabled(False)
        self.chk_use_cast.toggled.connect(self._push_config)
        r1.addWidget(self.chk_use_cast)
        r1.addStretch(1)
        bv.addLayout(r1)

        # Row 2: transport + progress slider
        r2 = QHBoxLayout()
        r2.setSpacing(8)
        self.btn_prev = QPushButton("⏮ Пред.")
        self.btn_prev.clicked.connect(self._prev_sent)
        self.btn_play = QPushButton("▶ Читать")
        self.btn_play.setObjectName("successBtn")
        self.btn_play.setMinimumWidth(120)
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_next = QPushButton("⏭ След.")
        self.btn_next.clicked.connect(self._next_sent)
        self.btn_stop = QPushButton("■ Стоп")
        self.btn_stop.clicked.connect(self._stop)

        r2.addWidget(self.btn_prev)
        r2.addWidget(self.btn_play)
        r2.addWidget(self.btn_next)
        r2.addWidget(self.btn_stop)

        self.slider_pos = QSlider(Qt.Orientation.Horizontal)
        self.slider_pos.setRange(0, 0)
        self.slider_pos.sliderReleased.connect(self._on_slider_seek)
        r2.addWidget(self.slider_pos, 1)

        self.lbl_pos = QLabel("0 / 0")
        self.lbl_pos.setObjectName("muted")
        self.lbl_pos.setMinimumWidth(86)
        r2.addWidget(self.lbl_pos)
        bv.addLayout(r2)

        # Row 3: role + status
        r3 = QHBoxLayout()
        self.lbl_role = QLabel("")
        self.lbl_role.setObjectName("badgeCpu")
        self.lbl_role.setVisible(False)
        r3.addWidget(self.lbl_role)
        self.lbl_status = QLabel("Готово. Аудио генерируется только в ОЗУ — файлы на диске не создаются.")
        self.lbl_status.setObjectName("muted")
        r3.addWidget(self.lbl_status, 1)
        bv.addLayout(r3)
        root.addWidget(bot_card)

    # ------------------------------------------------------------------
    # Engine / model selection
    # ------------------------------------------------------------------
    def _populate_models(self) -> None:
        eng = self.combo_engine.currentData()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        if eng == "silero":
            self.spin_speed.setEnabled(False)
            locals_s = sorted(
                [e for e in self.silero.entries.values() if e.is_local],
                key=lambda e: (0 if e.language == "ru" else 1, e.language, e.model_name),
            )
            sel = 0
            for i, e in enumerate(locals_s):
                self.combo_model.addItem(f"[{e.language}] {e.model_name}", (e.language, e.model_name))
                if e.language == self._s_lang and e.model_name == self._s_model:
                    sel = i
            if locals_s:
                self.combo_model.setCurrentIndex(sel)
        else:
            self.spin_speed.setEnabled(True)
            locals_p = sorted(
                [e for e in self.piper.entries.values() if e.is_local],
                key=lambda e: (0 if e.language_code == "ru_RU" else 1, e.language_code, e.name),
            )
            sel = 0
            for i, e in enumerate(locals_p):
                self.combo_model.addItem(f"[{e.language_code}] {e.name}", e.key)
                if e.key == self._p_model:
                    sel = i
            if locals_p:
                self.combo_model.setCurrentIndex(sel)
        self.combo_model.blockSignals(False)
        self._populate_voices()

    def _populate_voices(self) -> None:
        eng = self.combo_engine.currentData()
        self.combo_voice.blockSignals(True)
        self.combo_voice.clear()
        if eng == "silero":
            data = self.combo_model.currentData()
            if data:
                try:
                    info = self.silero.load(data[0], data[1], cpu_threads=self._s_threads)
                    sps = info.get("speakers", []) or ["xenia"]
                    for sp in sps:
                        self.combo_voice.addItem(sp, sp)
                    pos = self.combo_voice.findData(self._s_speaker)
                    self.combo_voice.setCurrentIndex(max(0, pos))
                except Exception as exc:
                    self.lbl_status.setText(f"Ошибка загрузки Silero: {exc}")
        else:
            key = self.combo_model.currentData()
            if key:
                try:
                    info = self.piper.load(key)
                    sp_map = info.get("speaker_id_map", {}) or {"По умолчанию": 0}
                    for name, sid in sp_map.items():
                        self.combo_voice.addItem(f"{name}", sid)
                except Exception as exc:
                    self.lbl_status.setText(f"Ошибка загрузки Piper: {exc}")
        self.combo_voice.blockSignals(False)
        self._push_config()

    def _on_engine_changed(self) -> None:
        self._populate_models()

    def _on_model_changed(self) -> None:
        self._populate_voices()

    def _push_config(self) -> None:
        eng = self.combo_engine.currentData() or "silero"
        s_data = self.combo_model.currentData() if eng == "silero" else None
        p_key = self.combo_model.currentData() if eng == "piper" else self._p_model
        cfg = ReaderConfig(
            engine=eng,
            silero_language=s_data[0] if s_data else self._s_lang,
            silero_model=s_data[1] if s_data else self._s_model,
            silero_speaker=str(self.combo_voice.currentData() or self._s_speaker) if eng == "silero" else self._s_speaker,
            silero_sr=int(self._s_sr),
            silero_intensity=int(self.spin_intensity.value()),
            silero_pitch=str(self.combo_pitch.currentData() or "medium"),
            silero_threads=int(self._s_threads),
            piper_model=str(p_key or self._p_model),
            piper_speaker_id=self.combo_voice.currentData() if eng == "piper" else None,
            piper_length_scale=float(self.spin_speed.value()),
            volume=float(self.spin_vol.value()),
            pause_ms=int(self.spin_pause.value()),
            output_device=self._out_device,
            use_project_cast=(self._use_project_cast and self.chk_use_cast.isChecked()),
            project_cast=self._project_cast,
        )
        self.reader.update_config(cfg)

    # ------------------------------------------------------------------
    # Document loading
    # ------------------------------------------------------------------
    def _open_book(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть книгу", "", FILE_DIALOG_FILTER)
        if not path:
            return
        try:
            text = load_text_file(path)
            self._load_plain_text(text, source_key=path, label=Path(path).name)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка чтения книги", str(exc))

    def _open_project_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть проект ролей", "", "Проект аудиокниги (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            sents, cast = sentences_from_project_dict(data)
            if not sents:
                raise ValueError("В проекте нет реплик.")
            self._use_project_cast = True
            self._project_cast = cast
            self.chk_use_cast.setEnabled(True)
            self.chk_use_cast.setChecked(True)
            # Switch to Silero if project has Silero cast
            if self.combo_engine.currentData() != "silero":
                self.combo_engine.setCurrentIndex(0)
            self._set_sentences(sents, source_key=path, label=f"{Path(path).name} (по ролям: {len(cast)})")
            self._push_config()
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка проекта", str(exc))

    def _take_from_editor(self) -> None:
        if self._init_text.strip():
            self._load_plain_text(self._init_text, source_key="editor_buffer", label="Текст из редактора")

    def _load_plain_text(self, text: str, source_key: str, label: str) -> None:
        sents = split_text_to_sentences(text)
        self._use_project_cast = False
        self._project_cast = {}
        self.chk_use_cast.setChecked(False)
        self.chk_use_cast.setEnabled(False)
        self._set_sentences(sents, source_key=source_key, label=label)

    def _set_sentences(self, sents: list[ReaderSentence], source_key: str, label: str) -> None:
        self.reader.set_document(sents, source_key=source_key)
        self._sentences = sents
        self._source_key = source_key
        self._sent_spans = []
        self._sent_body_offsets = []
        self._active_sent_idx = -1
        self._active_word_idx = -1

        # Build plain document text + exact char span index for ultra-fast ExtraSelection karaoke
        chunks: list[str] = []
        cursor_pos = 0
        for i, s in enumerate(sents):
            if i > 0:
                sep = "\n\n" if s.paragraph_break else " "
                chunks.append(sep)
                cursor_pos += len(sep)
            prefix = f"[{s.character}] " if (self._use_project_cast and s.character) else ""
            start_all = cursor_pos
            body_start = start_all + len(prefix)
            line = prefix + s.text
            chunks.append(line)
            cursor_pos += len(line)
            self._sent_spans.append((start_all, cursor_pos))
            self._sent_body_offsets.append(body_start)

        self.viewer.setPlainText("".join(chunks))
        self.slider_pos.setRange(0, max(0, len(sents) - 1))

        # Restore bookmark if exists!
        bm = get_bookmark(source_key)
        if 0 < bm < len(sents):
            self._updating_slider = True
            self.slider_pos.setValue(bm)
            self._updating_slider = False
            self.lbl_pos.setText(f"{bm + 1} / {len(sents)}")
            self._apply_highlight(bm, -1, scroll=True)
            self.lbl_status.setText(f"Открыто: {label} ({len(sents)} предл.) • закладка на {bm + 1}")
        else:
            self.slider_pos.setValue(0)
            self.lbl_pos.setText(f"0 / {len(sents)}")
            self.lbl_status.setText(f"Открыто: {label} ({len(sents)} предл.). Нажмите «▶ Читать».")

    # ------------------------------------------------------------------
    # Karaoke highlight (zero flicker via ExtraSelection!)
    # ------------------------------------------------------------------
    def _apply_highlight(self, sent_idx: int, word_idx: int, scroll: bool = False) -> None:
        if not (0 <= sent_idx < len(self._sent_spans)):
            self.viewer.setExtraSelections([])
            return

        doc = self.viewer.document()
        s_start, s_end = self._sent_spans[sent_idx]
        selections: list[QTextEdit.ExtraSelection] = []

        # Active sentence soft highlight
        sent_sel = QTextEdit.ExtraSelection()
        sc = QTextCursor(doc)
        sc.setPosition(s_start)
        sc.setPosition(s_end, QTextCursor.MoveMode.KeepAnchor)
        sent_fmt = QTextCharFormat()
        sent_fmt.setBackground(QColor("#1c3252"))
        sent_fmt.setForeground(QColor("#f1f5f9"))
        sent_sel.cursor = sc
        sent_sel.format = sent_fmt
        selections.append(sent_sel)

        # Active word bright karaoke highlight
        sent = self._sentences[sent_idx]
        if 0 <= word_idx < len(sent.words):
            ws, we, _ = sent.words[word_idx]
            body_off = self._sent_body_offsets[sent_idx]
            word_sel = QTextEdit.ExtraSelection()
            wc = QTextCursor(doc)
            wc.setPosition(body_off + ws)
            wc.setPosition(body_off + we, QTextCursor.MoveMode.KeepAnchor)
            w_fmt = QTextCharFormat()
            w_fmt.setBackground(QColor("#2563eb"))
            w_fmt.setForeground(QColor("#ffffff"))
            w_fmt.setFontWeight(QFont.Weight.Bold)
            word_sel.cursor = wc
            word_sel.format = w_fmt
            selections.append(word_sel)

        self.viewer.setExtraSelections(selections)

        if scroll and self.chk_autoscroll.isChecked():
            anchor = QTextCursor(doc)
            anchor.setPosition(s_start)
            self.viewer.setTextCursor(anchor)
            self.viewer.ensureCursorVisible()

    def _on_sentence_active(self, sent_idx: int, character: str) -> None:
        self._active_sent_idx = sent_idx
        self._active_word_idx = -1
        self._updating_slider = True
        self.slider_pos.setValue(sent_idx)
        self._updating_slider = False
        self.lbl_pos.setText(f"{sent_idx + 1} / {len(self._sentences)}")
        if character and self._use_project_cast and self.chk_use_cast.isChecked():
            self.lbl_role.setText(character)
            self.lbl_role.setVisible(True)
        else:
            self.lbl_role.setVisible(False)
        self._apply_highlight(sent_idx, -1, scroll=True)

    def _on_word_active(self, sent_idx: int, word_idx: int) -> None:
        if sent_idx != self._active_sent_idx:
            self._active_sent_idx = sent_idx
        self._active_word_idx = word_idx
        self._apply_highlight(sent_idx, word_idx, scroll=False)

    def _on_buffer_update(self, qsize: int) -> None:
        self.lbl_ram_badge.setText(f"ОЗУ: {qsize} предл. • 0 МБ на диске")

    def _on_playback_finished(self) -> None:
        self.btn_play.setText("▶ Читать")
        self.lbl_status.setText("Чтение завершено.")

    def _on_error(self, err: str) -> None:
        self.btn_play.setText("▶ Читать")
        self.lbl_status.setText(err)

    # ------------------------------------------------------------------
    # Transport actions
    # ------------------------------------------------------------------
    def _toggle_play(self) -> None:
        if not self._sentences:
            QMessageBox.information(self, "Нет текста", "Сначала откройте книгу или вставьте текст.")
            return
        if self.reader.is_running:
            paused = self.reader.toggle_pause()
            self.btn_play.setText("▶ Продолжить" if paused else "⏸ Пауза")
        else:
            self._push_config()
            start = max(0, self.slider_pos.value())
            self.btn_play.setText("⏸ Пауза")
            self.lbl_status.setText("Буферизация первого предложения в ОЗУ...")
            self.reader.start(start)

    def _stop(self) -> None:
        self.reader.stop()
        self.btn_play.setText("▶ Читать")
        self.lbl_status.setText("Остановлено. Позиция сохранена в закладке.")

    def _prev_sent(self) -> None:
        if not self._sentences:
            return
        target = max(0, (self._active_sent_idx if self._active_sent_idx >= 0 else self.slider_pos.value()) - 1)
        self.btn_play.setText("⏸ Пауза")
        self.reader.seek(target)

    def _next_sent(self) -> None:
        if not self._sentences:
            return
        cur = self._active_sent_idx if self._active_sent_idx >= 0 else self.slider_pos.value()
        target = min(len(self._sentences) - 1, cur + 1)
        self.btn_play.setText("⏸ Пауза")
        self.reader.seek(target)

    def _on_slider_seek(self) -> None:
        if self._updating_slider or not self._sentences:
            return
        target = self.slider_pos.value()
        self._apply_highlight(target, -1, scroll=True)
        self.lbl_pos.setText(f"{target + 1} / {len(self._sentences)}")
        if self.reader.is_running:
            self.reader.seek(target)

    def _on_viewer_clicked(self, pos: int) -> None:
        if not self._sent_spans:
            return
        for idx, (st, en) in enumerate(self._sent_spans):
            if st <= pos <= en:
                self._apply_highlight(idx, -1, scroll=False)
                self.lbl_pos.setText(f"{idx + 1} / {len(self._sentences)}")
                self._updating_slider = True
                self.slider_pos.setValue(idx)
                self._updating_slider = False
                if self.reader.is_running:
                    self.reader.seek(idx)
                else:
                    self._push_config()
                    self.btn_play.setText("⏸ Пауза")
                    self.reader.start(idx)
                return

    def _change_font(self, delta: int) -> None:
        self._font_size = max(11, min(32, self._font_size + delta))
        self.viewer.setFont(QFont("Georgia", self._font_size))

    def _open_dictionary(self) -> None:
        from gui.dictionary_dialog import DictionaryDialog

        sel = self.viewer.textCursor().selectedText().strip()
        s_data = self.combo_model.currentData() if self.combo_engine.currentData() == "silero" else None
        dlg = DictionaryDialog(
            silero=self.silero,
            player=None,
            initial_word=sel,
            silero_language=s_data[0] if s_data else self._s_lang,
            silero_model=s_data[1] if s_data else self._s_model,
            silero_speaker=self._s_speaker,
            silero_sr=self._s_sr,
            parent=self,
        )
        dlg.exec()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.reader.stop()
        super().closeEvent(event)
