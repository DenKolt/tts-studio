"""Окно проверки всего текста на ошибки ударений, омографы, пропущенную «ё» и редкие имена."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from audio_io import AudioPlayer
from engines.silero_engine import SileroEngine
from gui.workers import TaskWorker
from stress_auditor import StressIssue, apply_audit_fixes, audit_text_stresses


class StressAuditDialog(QDialog):
    def __init__(
        self,
        source_text: str,
        silero: SileroEngine | None = None,
        player: AudioPlayer | None = None,
        silero_language: str = "ru",
        silero_model: str = "v5_6_ru",
        silero_speaker: str = "xenia",
        silero_sr: int = 48000,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Проверка ударений и омографов во всём тексте")
        self.resize(1120, 680)
        self.setMinimumSize(860, 500)

        self.source_text = source_text
        self.silero = silero
        self.player = player
        self._s_lang = silero_language
        self._s_model = silero_model
        self._s_speaker = silero_speaker
        self._s_sr = silero_sr
        self._worker: TaskWorker | None = None

        self.issues: list[StressIssue] = []
        self.result_text: str | None = None
        self.added_rules_count: int = 0

        self._build_ui()
        self._run_scan()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Filter toolbar
        top_card = QFrame()
        top_card.setObjectName("card")
        th = QHBoxLayout(top_card)
        th.setContentsMargins(10, 8, 10, 8)
        th.setSpacing(10)

        self.chk_yo = QCheckBox("Пропущенная «ё»")
        self.chk_yo.setChecked(True)
        self.chk_homo = QCheckBox("Омографы / нормы")
        self.chk_homo.setChecked(True)
        self.chk_latin = QCheckBox("Латиница / аббрев.")
        self.chk_latin.setChecked(True)
        self.chk_unknown = QCheckBox("Редкие слова / имена")
        self.chk_unknown.setChecked(True)

        btn_rescan = QPushButton("Перепроверить")
        btn_rescan.clicked.connect(self._run_scan)

        for w in (self.chk_yo, self.chk_homo, self.chk_latin, self.chk_unknown, btn_rescan):
            th.addWidget(w)
        th.addStretch(1)
        self.lbl_summary = QLabel("Анализ...")
        self.lbl_summary.setObjectName("muted")
        th.addWidget(self.lbl_summary)
        root.addWidget(top_card)

        hint = QLabel(
            "Поставьте галочки у нужных исправлений, отредактируйте вариант (знак «+» перед ударной гласной для Silero) "
            "и нажмите «Применить и сохранить в словарь»."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        root.addWidget(hint)

        # Issues table
        self.tbl = QTableWidget(0, 7)
        self.tbl.setHorizontalHeaderLabels(
            ["✓", "Слово", "Категория", "Раз", "Исправление (+ / ё / замена)", "Контекст в тексте", "▶"]
        )
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        hdr = self.tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl.setColumnWidth(0, 36)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.tbl.setColumnWidth(1, 140)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tbl.setColumnWidth(2, 120)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tbl.setColumnWidth(3, 46)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.tbl.setColumnWidth(4, 190)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        self.tbl.setColumnWidth(6, 42)
        root.addWidget(self.tbl, 1)

        # Bottom options & actions
        bot = QHBoxLayout()
        bot.setSpacing(8)
        self.chk_auto_inflect = QCheckBox("Авто-склонения в словарь (pymorphy3)")
        self.chk_auto_inflect.setChecked(True)
        bot.addWidget(self.chk_auto_inflect)

        btn_sel_all = QPushButton("Отметить все")
        btn_sel_all.clicked.connect(lambda: self._set_all_checked(True))
        btn_sel_none = QPushButton("Снять все")
        btn_sel_none.clicked.connect(lambda: self._set_all_checked(False))
        bot.addWidget(btn_sel_all)
        bot.addWidget(btn_sel_none)
        bot.addStretch(1)

        self.btn_dict_only = QPushButton("Только в словарь")
        self.btn_dict_only.clicked.connect(lambda: self._apply(update_text=False))
        self.btn_apply_all = QPushButton("Исправить текст и сохранить в словарь")
        self.btn_apply_all.setObjectName("successBtn")
        self.btn_apply_all.clicked.connect(lambda: self._apply(update_text=True))
        btn_cancel = QPushButton("Закрыть")
        btn_cancel.clicked.connect(self.reject)
        for b in (self.btn_dict_only, self.btn_apply_all, btn_cancel):
            bot.addWidget(b)
        root.addLayout(bot)

    def _run_scan(self) -> None:
        self.issues = audit_text_stresses(
            self.source_text,
            include_unknown=self.chk_unknown.isChecked(),
            include_homographs=self.chk_homo.isChecked(),
            include_yo=self.chk_yo.isChecked(),
            include_latin_abbr=self.chk_latin.isChecked(),
        )
        self._populate_table()
        self.lbl_summary.setText(f"Найдено потенциальных мест: {len(self.issues)}")

    def _populate_table(self) -> None:
        self.tbl.setRowCount(len(self.issues))
        for row, iss in enumerate(self.issues):
            chk_item = QTableWidgetItem()
            chk_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            chk_item.setCheckState(Qt.CheckState.Checked if iss.selected else Qt.CheckState.Unchecked)
            self.tbl.setItem(row, 0, chk_item)

            w_item = QTableWidgetItem(iss.word)
            w_item.setFlags(w_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            w_item.setToolTip(iss.note)
            self.tbl.setItem(row, 1, w_item)

            k_item = QTableWidgetItem(iss.kind_label)
            k_item.setFlags(k_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            k_item.setToolTip(iss.note)
            self.tbl.setItem(row, 2, k_item)

            c_item = QTableWidgetItem(str(iss.count))
            c_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            c_item.setFlags(c_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(row, 3, c_item)

            if len(iss.candidates) > 1:
                cb = QComboBox()
                cb.setEditable(True)
                for cand in iss.candidates:
                    cb.addItem(cand)
                cb.setCurrentText(iss.suggestion)
                self.tbl.setCellWidget(row, 4, cb)
            else:
                s_item = QTableWidgetItem(iss.suggestion)
                s_item.setToolTip("Поставьте «+» перед ударной гласной или замените слово")
                self.tbl.setItem(row, 4, s_item)

            ctx_item = QTableWidgetItem(iss.context)
            ctx_item.setFlags(ctx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            ctx_item.setToolTip(iss.context)
            self.tbl.setItem(row, 5, ctx_item)

            btn_play = QPushButton("▶")
            btn_play.setToolTip("Прослушать вариант через Silero")
            btn_play.clicked.connect(lambda _=False, r=row: self._preview_row(r))
            self.tbl.setCellWidget(row, 6, btn_play)

            self.tbl.setRowHeight(row, 31)

    def _row_replacement(self, row: int) -> str:
        widget = self.tbl.cellWidget(row, 4)
        if isinstance(widget, QComboBox):
            return widget.currentText().strip()
        item = self.tbl.item(row, 4)
        return item.text().strip() if item else ""

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 0)
            if it:
                it.setCheckState(state)

    def _preview_row(self, row: int) -> None:
        if self.silero is None or self.player is None:
            return
        rep = self._row_replacement(row)
        if not rep:
            return
        self.lbl_summary.setText(f"Проба: «{rep}»...")

        def run() -> tuple[Any, int]:
            return self.silero.synthesize(
                text=rep,
                language=self._s_lang,
                model_name=self._s_model,
                speaker=self._s_speaker,
                sample_rate=self._s_sr,
                use_dictionary=False,
            )

        w = TaskWorker(run)
        w.finished_ok.connect(
            lambda res: (
                self.player.play(res[0], res[1]),
                self.lbl_summary.setText(f"Проигрываю: «{rep}»"),
            )
        )
        w.failed.connect(lambda err: self.lbl_summary.setText(f"Ошибка пробы: {err}"))
        self._worker = w
        w.start()

    def _apply(self, update_text: bool) -> None:
        fixes: list[tuple[str, str]] = []
        for r in range(self.tbl.rowCount()):
            chk = self.tbl.item(r, 0)
            if not chk or chk.checkState() != Qt.CheckState.Checked:
                continue
            orig = self.issues[r].word
            rep = self._row_replacement(r)
            if orig and rep and orig != rep:
                fixes.append((orig, rep))

        if not fixes:
            QMessageBox.information(
                self,
                "Нет исправлений",
                "Отметьте галочками слова и измените их вариант (например, добавьте «+» перед ударной гласной).",
            )
            return

        updated_text, added_rules = apply_audit_fixes(
            self.source_text,
            fixes,
            auto_inflect=self.chk_auto_inflect.isChecked(),
            save_to_dict=True,
        )
        self.added_rules_count = len(added_rules)
        self.result_text = updated_text if update_text else None
        QMessageBox.information(
            self,
            "Готово",
            f"Сохранено правил в dictionary.json (включая склонения): {len(added_rules)}.\n"
            + ("Текст обновлён." if update_text else "Исходный текст не изменён."),
        )
        self.accept()
