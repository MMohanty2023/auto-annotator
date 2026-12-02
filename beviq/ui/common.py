"""Shared UI helpers: style, thread bridge, small widgets."""

from __future__ import annotations

import threading
import traceback
from typing import Callable

from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                             QTableWidget, QTableWidgetItem, QHeaderView, QVBoxLayout, QWidget)

STYLE = """
QWidget { font-family: 'Segoe UI'; font-size: 10pt; color: #1e293b; }
QMainWindow, QDialog { background: #f8fafc; }
QListWidget#nav { background: #0f172a; color: #e2e8f0; border: none; font-size: 10.5pt; padding-top: 6px; }
QListWidget#nav::item { padding: 9px 14px; }
QListWidget#nav::item:selected { background: #4f46e5; color: white; }
QListWidget#nav::item:hover { background: #1e293b; }
QLabel#title { font-size: 15pt; font-weight: 600; color: #0f172a; }
QLabel#muted { color: #64748b; }
QLabel#tileValue { font-size: 18pt; font-weight: 600; color: #4338ca; }
QLabel#tileLabel { color: #64748b; }
QFrame#tile { background: white; border: 1px solid #e2e8f0; border-radius: 8px; }
QPushButton { background: white; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px 12px; min-height: 26px; }
QPushButton:hover { background: #eef2ff; border-color: #6366f1; }
QPushButton:disabled { color: #94a3b8; background: #f1f5f9; }
QPushButton[role="primary"] { background: #4f46e5; color: white; border-color: #4f46e5; font-weight: 600; }
QPushButton[role="success"] { background: #059669; color: white; border-color: #059669; font-weight: 600; }
QPushButton[role="danger"] { background: #dc2626; color: white; border-color: #dc2626; }
QPushButton[role="primary"]:hover, QPushButton[role="success"]:hover { background: #4338ca; }
QGroupBox { border: 1px solid #e2e8f0; border-radius: 8px; margin-top: 14px; padding: 10px 8px 8px; background: white; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #4338ca; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit { background: white; border: 1px solid #cbd5e1; border-radius: 5px; padding: 4px 6px; }
QTableWidget { background: white; gridline-color: #e2e8f0; selection-background-color: #c7d2fe; selection-color: #0f172a; }
QHeaderView::section { background: #f1f5f9; border: none; border-bottom: 1px solid #e2e8f0; padding: 5px; font-weight: 600; }
QProgressBar { border: 1px solid #cbd5e1; border-radius: 5px; text-align: center; background: white; }
QProgressBar::chunk { background: #4f46e5; border-radius: 4px; }
"""


class Bridge(QObject):
    """Carries callbacks from worker threads to the Qt main thread."""
    progress = pyqtSignal(int, int, str)
    log = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)


def run_in_thread(fn: Callable, on_done: Callable[[object], None], on_error: Callable[[str], None] | None = None,
                  bridge: Bridge | None = None) -> Bridge:
    """Run fn() in a daemon thread; on_done/on_error are called on the Qt thread."""
    bridge = bridge or Bridge()
    bridge.done.connect(on_done)
    bridge.failed.connect(on_error or (lambda msg: QMessageBox.critical(None, "Error", msg)))

    def work():
        try:
            bridge.done.emit(fn())
        except Exception as exc:
            bridge.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=3)}")
    threading.Thread(target=work, daemon=True).start()
    return bridge


def button(text: str, slot=None, role: str | None = None, tooltip: str = "") -> QPushButton:
    b = QPushButton(text)
    if role:
        b.setProperty("role", role)
    if slot:
        b.clicked.connect(slot)
    if tooltip:
        b.setToolTip(tooltip)
    return b


def title(text: str, subtitle: str = "") -> QWidget:
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 6)
    t = QLabel(text)
    t.setObjectName("title")
    lay.addWidget(t)
    if subtitle:
        s = QLabel(subtitle)
        s.setObjectName("muted")
        s.setWordWrap(True)
        lay.addWidget(s)
    return box


def tile(label: str) -> tuple[QFrame, QLabel]:
    frame = QFrame()
    frame.setObjectName("tile")
    lay = QVBoxLayout(frame)
    value = QLabel("–")
    value.setObjectName("tileValue")
    name = QLabel(label)
    name.setObjectName("tileLabel")
    lay.addWidget(value)
    lay.addWidget(name)
    return frame, value


def make_table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setSelectionBehavior(QTableWidget.SelectRows)
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def fill_table(table: QTableWidget, rows: list[list], keys: list | None = None) -> None:
    table.setSortingEnabled(False)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem("" if value is None else str(value))
            if c == 0 and keys is not None:
                item.setData(Qt.UserRole, keys[r])
            table.setItem(r, c, item)
    table.resizeColumnsToContents()
    table.setSortingEnabled(True)


def selected_keys(table: QTableWidget) -> list:
    rows = sorted({i.row() for i in table.selectedIndexes()})
    return [table.item(r, 0).data(Qt.UserRole) for r in rows if table.item(r, 0)]


def dataset_combo(store, include_all: bool = False) -> QComboBox:
    combo = QComboBox()
    refresh_dataset_combo(combo, store, include_all)
    return combo


def refresh_dataset_combo(combo: QComboBox, store, include_all: bool = False) -> None:
    current = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    if include_all:
        combo.addItem("All datasets", None)
    for d in store.datasets():
        combo.addItem(f"{d['name']}  ({d['root']})", d["id"])
    index = combo.findData(current)
    combo.setCurrentIndex(index if index >= 0 else 0)
    combo.blockSignals(False)


def row(*widgets, stretch_last: bool = False) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for item in widgets:
        if isinstance(item, str):
            lay.addWidget(QLabel(item))
        elif item is None:
            lay.addStretch()
        else:
            lay.addWidget(item)
    if stretch_last:
        lay.addStretch()
    return w
