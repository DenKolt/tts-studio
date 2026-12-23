"""Современная тёмная тема оформления PyQt6 для TTS Studio."""

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #11151d;
    color: #e6ebf5;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QScrollArea {
    border: none;
    background: transparent;
}

QFrame#card {
    background-color: #181e29;
    border: 1px solid #263042;
    border-radius: 10px;
}

QLabel#appTitle {
    font-size: 18px;
    font-weight: 700;
    color: #f4f7fc;
}

QLabel#appSubtitle {
    font-size: 12px;
    color: #8b99b0;
}

QLabel#sectionTitle {
    font-size: 13px;
    font-weight: 700;
    color: #cfd9ea;
    padding-bottom: 2px;
}

QLabel#muted {
    color: #8896ad;
    font-size: 12px;
}

QLabel#badgeCpu {
    background-color: #1e2a3a;
    color: #60a5fa;
    border: 1px solid #2f435e;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#badgeOk {
    background-color: #132c22;
    color: #4ade80;
    border: 1px solid #1f5c3f;
    border-radius: 8px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#badgeWarn {
    background-color: #312611;
    color: #fbbf24;
    border: 1px solid #5f4719;
    border-radius: 8px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}

QPlainTextEdit, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0f131a;
    color: #eef2fa;
    border: 1px solid #2c3648;
    border-radius: 7px;
    padding: 6px 9px;
    selection-background-color: #2563eb;
}

QPlainTextEdit:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #3b82f6;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox QAbstractItemView {
    background-color: #181e29;
    color: #e6ebf5;
    border: 1px solid #334155;
    selection-background-color: #2563eb;
    outline: none;
}

QPushButton {
    background-color: #222a38;
    color: #e6ebf5;
    border: 1px solid #323e54;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #2b3648;
    border-color: #43536e;
}

QPushButton:pressed {
    background-color: #1c2432;
}

QPushButton:disabled {
    background-color: #181d26;
    color: #5c687d;
    border-color: #232a37;
}

QPushButton#primaryBtn {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
    font-weight: 600;
    padding: 8px 16px;
}

QPushButton#primaryBtn:hover {
    background-color: #1d4ed8;
}

QPushButton#primaryBtn:disabled {
    background-color: #1e2d4a;
    color: #6b7f9f;
    border-color: #293a59;
}

QPushButton#successBtn {
    background-color: #16a34a;
    color: #ffffff;
    border: 1px solid #22c55e;
    font-weight: 600;
    padding: 8px 16px;
}

QPushButton#successBtn:hover {
    background-color: #15803d;
}

QPushButton#successBtn:disabled {
    background-color: #173022;
    color: #5c8a6d;
    border-color: #234733;
}

QPushButton#dangerBtn {
    background-color: #b91c1c;
    color: #ffffff;
    border: 1px solid #dc2626;
    font-weight: 600;
}

QPushButton#dangerBtn:hover {
    background-color: #991b1b;
}

QPushButton#engineBtn {
    background-color: #181e29;
    color: #9fb0c9;
    border: 1px solid #2b364a;
    border-radius: 8px;
    padding: 7px 18px;
    font-weight: 600;
    font-size: 13px;
}

QPushButton#engineBtn:checked {
    background-color: #2563eb;
    color: #ffffff;
    border-color: #3b82f6;
}

QPushButton#engineBtn:hover:!checked {
    background-color: #222a38;
    color: #e6ebf5;
}

QPushButton#chipBtn {
    background-color: #1f2735;
    color: #93c5fd;
    border: 1px solid #303f59;
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 11px;
}

QPushButton#chipBtn:hover {
    background-color: #283347;
    color: #bfdbfe;
}

QCheckBox {
    spacing: 7px;
    color: #dbe3f0;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #3c4a63;
    border-radius: 4px;
    background-color: #0f131a;
}

QCheckBox::indicator:checked {
    background-color: #2563eb;
    border-color: #3b82f6;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #273142;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #eef2fa;
    border: 2px solid #3b82f6;
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}

QProgressBar {
    background-color: #0f131a;
    border: 1px solid #263042;
    border-radius: 6px;
    text-align: center;
    color: #e6ebf5;
    height: 16px;
    font-size: 11px;
}

QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 5px;
}

QProgressBar#vuMeter {
    height: 12px;
    border-radius: 5px;
}

QProgressBar#vuMeter::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #22c55e, stop:0.75 #eab308, stop:1 #ef4444);
    border-radius: 4px;
}

QSplitter::handle {
    background-color: #1f2633;
    width: 2px;
}

QScrollBar:vertical {
    background: transparent;
    width: 8px;
}

QScrollBar::handle:vertical {
    background: #313c50;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QToolTip {
    background-color: #1e2533;
    color: #f1f5f9;
    border: 1px solid #3b82f6;
    padding: 5px;
    border-radius: 5px;
}
"""
