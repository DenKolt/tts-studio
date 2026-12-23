"""Диалог управления постоянным словарём ударений и замен (dictionary.json)."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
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
from pronunciation import (
    DICTIONARY_PATH,
    generate_inflections,
    load_dictionary,
    save_dictionary,
)


class DictionaryDialog(QDialog):
    def __init__(
        self,
        silero: SileroEngine | None = None,
        player: AudioPlayer | None = None,
        initial_word: str = "",
        silero_language: str = "ru",
        silero_model: str = "v5_6_ru",
        silero_speaker: str = "xenia",
        silero_sr: int = 48000,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Словарь ударений и произношения")
        self.resize(760, 520)
        self.setMinimumSize(620, 420)

        self.silero = silero
        self.player = player
        self._s_lang = silero_language
        self._s_model = silero_model
        self._s_speaker = silero_speaker
        self._s_sr = silero_sr
        self._worker: TaskWorker | None = None
        self.entries: dict[str, str] = load_dictionary()

        self._build_ui(initial_word)
        self._populate_table()

    def _build_ui(self, initial_word: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        info = QLabel(
            "Все правила сохраняются автоматически и применяются в будущих генерациях (Silero и Audiobook). "
            "Для Silero ставьте знак «+» прямо перед ударной гласной (например: з+амок, зам+ок, Аэл+ита). "
            "Для Piper знак «+» убирается, а текстовые замены (например: NASA → НАСА) сохраняются."
        )
        info.setObjectName("muted")
        info.setWordWrap(True)
        root.addWidget(info)

        # Quick add bar
        add_card = QFrame()
        add_card.setObjectName("card")
        av = QVBoxLayout(add_card)
        av.setContentsMargins(10, 8, 10, 8)
        av.setSpacing(6)
        ah = QHBoxLayout()
        ah.setSpacing(6)

        self.edit_src = QLineEdit(initial_word.strip())
        self.edit_src.setPlaceholderText("Исходное слово / фраза")
        self.edit_dst = QLineEdit(initial_word.strip())
        self.edit_dst.setPlaceholderText("Произношение (напр. Аэл+ита)")

        btn_add = QPushButton("Добавить / обновить")
        btn_add.setObjectName("primaryBtn")
        btn_add.clicked.connect(self._add_rule)

        btn_test = QPushButton("▶ Прослушать")
        btn_test.clicked.connect(self._test_rule)

        ah.addWidget(QLabel("Слово:"))
        ah.addWidget(self.edit_src, 1)
        ah.addWidget(QLabel("→"))
        ah.addWidget(self.edit_dst, 1)
        ah.addWidget(btn_add)
        ah.addWidget(btn_test)
        av.addLayout(ah)

        opt_h = QHBoxLayout()
        self.chk_auto_inflect = QCheckBox("Автоматически добавлять склонения (падежи / число через pymorphy3)")
        self.chk_auto_inflect.setChecked(True)
        opt_h.addWidget(self.chk_auto_inflect)
        opt_h.addStretch(1)
        btn_inflect_sel = QPushButton("Просклонять выбранное")
        btn_inflect_sel.setToolTip("Создать все падежные и числовые формы для выделенной строки в таблице")
        btn_inflect_sel.clicked.connect(self._inflect_selected)
        opt_h.addWidget(btn_inflect_sel)
        av.addLayout(opt_h)
        root.addWidget(add_card)

        # Filter bar
        filt_row = QHBoxLayout()
        filt_row.addWidget(QLabel("Поиск:"))
        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("Фильтр по слову или замене...")
        self.edit_search.textChanged.connect(self._populate_table)
        filt_row.addWidget(self.edit_search, 1)
        self.lbl_count = QLabel("")
        self.lbl_count.setObjectName("muted")
        filt_row.addWidget(self.lbl_count)
        root.addLayout(filt_row)

        # Rules table
        self.tbl = QTableWidget(0, 3)
        self.tbl.setHorizontalHeaderLabels(["Исходное слово / фраза", "Произношение (замена / +ударение)", "Удалить"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        hdr = self.tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tbl.setColumnWidth(2, 82)
        self.tbl.itemChanged.connect(self._on_item_edited)
        root.addWidget(self.tbl, 1)

        # Bottom bar
        bot = QHBoxLayout()
        lbl_path = QLabel(f"Файл: {DICTIONARY_PATH}")
        lbl_path.setObjectName("muted")
        bot.addWidget(lbl_path, 1)
        self.lbl_status = QLabel("Готово.")
        self.lbl_status.setObjectName("muted")
        bot.addWidget(self.lbl_status)
        btn_close = QPushButton("Закрыть")
        btn_close.clicked.connect(self.accept)
        bot.addWidget(btn_close)
        root.addLayout(bot)

    def _populate_table(self) -> None:
        q = self.edit_search.text().strip().lower()
        items = [
            (k, v)
            for k, v in sorted(self.entries.items(), key=lambda kv: kv[0].lower())
            if not q or q in k.lower() or q in v.lower()
        ]
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(items))
        for row, (src, dst) in enumerate(items):
            s_item = QTableWidgetItem(src)
            s_item.setFlags(s_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            d_item = QTableWidgetItem(dst)
            self.tbl.setItem(row, 0, s_item)
            self.tbl.setItem(row, 1, d_item)

            btn_del = QPushButton("Удалить")
            btn_del.clicked.connect(lambda _=False, key=src: self._delete_rule(key))
            self.tbl.setCellWidget(row, 2, btn_del)
            self.tbl.setRowHeight(row, 30)
        self.tbl.blockSignals(False)
        self.lbl_count.setText(f"Правил: {len(self.entries)}")

    def _on_item_edited(self, item: QTableWidgetItem) -> None:
        if item.column() != 1:
            return
        src_item = self.tbl.item(item.row(), 0)
        if not src_item:
            return
        key = src_item.text().strip()
        val = item.text().strip()
        if key and val:
            self.entries[key] = val
            save_dictionary(self.entries)
            self.lbl_status.setText(f"Сохранено: {key} → {val}")

    def _merge_rules(self, new_rules: dict[str, str]) -> int:
        for k, v in new_rules.items():
            for existing in list(self.entries.keys()):
                if existing.lower() == k.lower():
                    del self.entries[existing]
            self.entries[k] = v
        save_dictionary(self.entries)
        self._populate_table()
        return len(new_rules)

    def _add_rule(self) -> None:
        src = self.edit_src.text().strip()
        dst = self.edit_dst.text().strip()
        if not src or not dst:
            QMessageBox.information(self, "Пустое правило", "Заполните оба поля: исходное слово и произношение.")
            return
        if self.chk_auto_inflect.isChecked():
            new_rules = generate_inflections(src, dst)
        else:
            new_rules = {src: dst}
        count = self._merge_rules(new_rules)
        self.edit_src.clear()
        self.edit_dst.clear()
        if count > 1:
            preview = ", ".join(list(new_rules.values())[:5])
            suffix = "…" if count > 5 else ""
            self.lbl_status.setText(f"Добавлено форм: {count} ({preview}{suffix})")
        else:
            self.lbl_status.setText(f"Добавлено: {src} → {dst}")

    def _inflect_selected(self) -> None:
        rows = sorted({idx.row() for idx in self.tbl.selectedIndexes()})
        if not rows:
            QMessageBox.information(self, "Выбор строки", "Выделите слово в таблице.")
            return
        total_added = 0
        for r in rows:
            s_it = self.tbl.item(r, 0)
            d_it = self.tbl.item(r, 1)
            if not s_it or not d_it:
                continue
            new_rules = generate_inflections(s_it.text().strip(), d_it.text().strip())
            total_added += self._merge_rules(new_rules)
        self.lbl_status.setText(f"Создано/обновлено форм: {total_added}")

    def _delete_rule(self, key: str) -> None:
        if key in self.entries:
            del self.entries[key]
            save_dictionary(self.entries)
            self._populate_table()
            self.lbl_status.setText(f"Удалено: {key}")

    def _test_rule(self) -> None:
        txt = self.edit_dst.text().strip() or self.edit_src.text().strip()
        if not txt or self.silero is None or self.player is None:
            return
        self.lbl_status.setText(f"Проба: «{txt}»...")

        def run() -> tuple[Any, int]:
            return self.silero.synthesize(
                text=txt,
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
                self.lbl_status.setText(f"Проигрываю: «{txt}»"),
            )
        )
        w.failed.connect(lambda err: self.lbl_status.setText(f"Ошибка пробы: {err}"))
        self._worker = w
        w.start()
