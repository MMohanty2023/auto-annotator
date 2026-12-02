"""Small UX building blocks: step cards, metric cards, verdict banner, collapsible section."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

CSS = """
QFrame#step { background: white; border: 1px solid #e2e8f0; border-radius: 10px; }
QLabel#stepNumber { background: #4f46e5; color: white; border-radius: 13px; font-weight: 700;
                    min-width: 26px; max-width: 26px; min-height: 26px; max-height: 26px; }
QLabel#stepTitle { font-size: 11pt; font-weight: 600; color: #0f172a; }
QLabel#stepHint { color: #64748b; font-size: 9pt; }
QFrame#card { background: white; border: 1px solid #e2e8f0; border-radius: 10px; }
QFrame#card[tone="good"] { border-left: 5px solid #16a34a; }
QFrame#card[tone="ok"] { border-left: 5px solid #f59e0b; }
QFrame#card[tone="bad"] { border-left: 5px solid #dc2626; }
QFrame#card[tone="none"] { border-left: 5px solid #cbd5e1; }
QLabel#cardValue { font-size: 20pt; font-weight: 700; color: #0f172a; }
QLabel#cardTitle { font-size: 9.5pt; font-weight: 600; color: #334155; }
QLabel#cardHelp { font-size: 8.5pt; color: #64748b; }
QLabel#verdict { border-radius: 10px; padding: 12px 14px; font-size: 10.5pt; }
QLabel#verdict[tone="good"] { background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; }
QLabel#verdict[tone="ok"] { background: #fffbeb; border: 1px solid #fde68a; color: #92400e; }
QLabel#verdict[tone="bad"] { background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; }
QLabel#verdict[tone="info"] { background: #eef2ff; border: 1px solid #c7d2fe; color: #3730a3; }
QPushButton#bigButton { background: #4f46e5; color: white; border-radius: 8px; font-size: 11pt;
                        font-weight: 700; padding: 10px 18px; }
QPushButton#bigButton:hover { background: #4338ca; }
QPushButton#bigButton:disabled { background: #a5b4fc; }
QLabel#dropZone { background: #f8fafc; border: 2px dashed #94a3b8; border-radius: 12px; color: #64748b;
                  font-size: 12pt; }
"""


def tone_for(value, good=0.9, ok=0.7, higher_is_better=True) -> str:
    if value is None:
        return "none"
    if not higher_is_better:
        value, good, ok = -value, -good, -ok
    return "good" if value >= good else "ok" if value >= ok else "bad"


def _repolish(widget):
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class StepCard(QFrame):
    """Numbered step with title, hint and any content widgets."""

    def __init__(self, number: int, title: str, hint: str = ""):
        super().__init__()
        self.setObjectName("step")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        head = QHBoxLayout()
        badge = QLabel(str(number))
        badge.setObjectName("stepNumber")
        badge.setAlignment(Qt.AlignCenter)
        t = QLabel(title)
        t.setObjectName("stepTitle")
        head.addWidget(badge)
        head.addWidget(t)
        head.addStretch()
        lay.addLayout(head)
        self.hint = QLabel(hint)
        self.hint.setObjectName("stepHint")
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)
        self.body = QVBoxLayout()
        lay.addLayout(self.body)

    def add(self, widget):
        self.body.addWidget(widget)
        return widget

    def set_hint(self, text: str):
        self.hint.setText(text)


class MetricCard(QFrame):
    """Big number + title + one-line plain-language explanation, colour-coded."""

    def __init__(self, title: str, help_text: str):
        super().__init__()
        self.setObjectName("card")
        self.setProperty("tone", "none")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(104)   # equal, compact cards
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        self.value = QLabel("–")
        self.value.setObjectName("cardValue")
        self.title = QLabel(title)
        self.title.setObjectName("cardTitle")
        self.help = QLabel(help_text)
        self.help.setObjectName("cardHelp")
        self.help.setWordWrap(True)
        lay.addWidget(self.value)
        lay.addWidget(self.title)
        lay.addWidget(self.help)
        self.setToolTip(help_text)

    def set(self, text: str, tone: str = "none", help_text: str | None = None):
        self.value.setText(text)
        if help_text is not None:
            self.help.setText(help_text)
        self.setProperty("tone", tone)
        _repolish(self)


def card_grid(cards: list[MetricCard], columns: int = 4) -> QWidget:
    box = QWidget()
    grid = QGridLayout(box)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setSpacing(8)
    for i, c in enumerate(cards):
        grid.addWidget(c, i // columns, i % columns)
    return box


class Verdict(QLabel):
    """Coloured plain-language summary banner."""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self.setObjectName("verdict")
        self.setWordWrap(True)
        self.setTextFormat(Qt.RichText)
        self.setProperty("tone", "info")

    def show_text(self, html: str, tone: str = "info"):
        self.setText(html)
        self.setProperty("tone", tone)
        _repolish(self)


class Collapsible(QWidget):
    """'Advanced settings ▸' toggle that shows/hides its content."""

    def __init__(self, title: str = "Advanced settings"):
        super().__init__()
        self._title = title
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.toggle = QPushButton(f"▸ {title}")
        self.toggle.setFlat(True)
        self.toggle.setStyleSheet("text-align:left; color:#4f46e5; border:none; padding:2px;")
        self.toggle.clicked.connect(self._flip)
        self.content = QWidget()
        self.inner = QVBoxLayout(self.content)
        self.inner.setContentsMargins(4, 0, 0, 0)
        self.content.setVisible(False)
        lay.addWidget(self.toggle)
        lay.addWidget(self.content)

    def add(self, widget):
        self.inner.addWidget(widget)
        return widget

    def _flip(self):
        visible = not self.content.isVisible()
        self.content.setVisible(visible)
        self.toggle.setText(("▾ " if visible else "▸ ") + self._title)


def big_button(text: str, slot) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName("bigButton")
    b.clicked.connect(slot)
    return b
