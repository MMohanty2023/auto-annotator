"""BevIQ main window: sidebar navigation over all pages."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow, QStackedWidget,
                             QStatusBar, QVBoxLayout, QWidget)

from .editor import EditorPage
from .pages_main import AutoAnnotationPage, BrandsPage, DashboardPage, DatasetPage
from .pages_more import ExportPage, HistoryPage, ModelsPage, ReviewPage, SettingsPage


class MainWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.setWindowTitle("BevIQ Brand Annotator — Beverage Intelligence, Simplified.")
        self.resize(1600, 960)
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        sidebar = QWidget()
        sidebar.setStyleSheet("background:#0f172a;")
        side_lay = QVBoxLayout(sidebar)
        side_lay.setContentsMargins(0, 12, 0, 0)
        brand = QLabel("  BevIQ")
        brand.setStyleSheet("color:white; font-size:17pt; font-weight:700; padding:4px 10px;")
        tagline = QLabel("   Beverage Intelligence, Simplified.")
        tagline.setStyleSheet("color:#94a3b8; font-size:8.5pt; padding:0 10px 10px;")
        side_lay.addWidget(brand)
        side_lay.addWidget(tagline)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setFixedWidth(230)
        side_lay.addWidget(self.nav, 1)
        lay.addWidget(sidebar)

        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())

        self.dashboard = DashboardPage(store)
        self.auto = AutoAnnotationPage(store)
        self.manual = EditorPage(store, "brand_symbol", "name_symbol", "Manual Annotation")
        self.name_editor = EditorPage(store, "brand_name", "name", "Name Annotation")
        self.symbol_editor = EditorPage(store, "brand_symbol", "symbol", "Symbol Annotation")
        self.name_symbol_editor = EditorPage(store, "brand_name", "name_symbol", "Name + Symbol Annotation")
        self.packaging_editor = EditorPage(store, "packaging", "packaging", "Packaging Annotation")
        self.grid = self._grid_tool()
        self.datasets = DatasetPage(store)
        self.brands = BrandsPage(store)
        self.models = ModelsPage(store)
        self.review = ReviewPage(store)
        self.export = ExportPage(store)
        self.history = HistoryPage(store)
        self.settings = SettingsPage(store)

        pages = [("📊  Dashboard", self.dashboard), ("🤖  Auto Annotation", self.auto),
                 ("✏️  Manual Annotation", self.manual), ("🔤  Name Annotation", self.name_editor),
                 ("🎯  Symbol Annotation", self.symbol_editor), ("🔤🎯  Name + Symbol", self.name_symbol_editor),
                 ("🥫  Packaging Annotation", self.packaging_editor),
                 ("🧩  Grid Tool (Annotate for All)", self.grid),
                 ("🗂  Dataset Management", self.datasets), ("🏷  Master Brands", self.brands),
                 ("🧠  Model Configuration", self.models), ("✅  Review Annotations", self.review),
                 ("📦  Export", self.export), ("🕘  Processing History", self.history),
                 ("⚙️  Settings", self.settings)]
        for label, page in pages:
            QListWidgetItem(label, self.nav)
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self._show_page)

        for editor in (self.manual, self.name_editor, self.symbol_editor, self.name_symbol_editor,
                       self.packaging_editor):
            editor.status_message.connect(self.statusBar().showMessage)
        self.review.open_image.connect(self.open_in_editor)
        self.datasets.open_image.connect(self.open_in_editor)
        self.history.review_dataset.connect(self._review_dataset)
        self.auto.finished.connect(lambda: self.statusBar().showMessage("Auto annotation finished: see Review."))
        self.nav.setCurrentRow(0 if store.datasets() else 8)
        if not store.datasets():
            self.statusBar().showMessage("Start by importing a dataset folder in Dataset Management.")

    def _grid_tool(self):
        """The original grid tool (Annotate for All, pipeline) embedded as a page."""
        from annotation_core import AnnotationTool
        tool = AnnotationTool()
        tool.setWindowFlags(Qt.Widget)
        return tool

    def _show_page(self, index):
        page = self.stack.widget(index)
        previous = self.stack.currentWidget()
        if isinstance(previous, EditorPage) and previous.dirty:
            previous.save()
        self.stack.setCurrentIndex(index)
        if hasattr(page, "refresh_lists"):
            page.refresh_lists()
        elif hasattr(page, "refresh"):
            page.refresh()

    def open_in_editor(self, image_id: int):
        self.nav.setCurrentRow(2)
        self.manual.open_image(image_id)

    def _review_dataset(self, dataset_id):
        self.nav.setCurrentRow(11)
        idx = self.review.dataset.findData(dataset_id)
        if idx >= 0:
            self.review.dataset.setCurrentIndex(idx)
        self.review.status.setCurrentText("all")

    def closeEvent(self, event):
        for i in range(self.stack.count()):
            page = self.stack.widget(i)
            if isinstance(page, EditorPage) and page.dirty:
                page.save()
        self.grid.closeEvent(event)
