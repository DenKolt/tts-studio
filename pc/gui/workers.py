"""Фоновые рабочие потоки QThread для синтеза, загрузки моделей, чтения файлов и STT."""

from __future__ import annotations

from typing import Any, Callable

from PyQt6.QtCore import QThread, pyqtSignal


class TaskWorker(QThread):
    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def emit_progress(self, pct: int, msg: str) -> None:
        self.progress.emit(int(pct), str(msg))

    def run(self) -> None:
        try:
            res = self._fn(*self._args, **self._kwargs)
            if self._cancelled:
                self.failed.emit("Операция отменена пользователем.")
            else:
                self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))
