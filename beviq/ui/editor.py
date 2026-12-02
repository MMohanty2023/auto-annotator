"""Manual annotation editor (Step 4).

Bounding boxes and polygons, move / resize / edit points, zoom, undo / redo,
category + brand + packaging + volume, approve / reject, run AI on one image,
save, previous / next. Edits of AI predictions are stored as new manual
annotations while the original prediction is kept as 'rejected', so model
evaluation stays honest. Human work is locked: later AI runs never replace it.
"""

from __future__ import annotations

import copy
import os

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QImageReader, QKeySequence, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QCompleter, QDoubleSpinBox,
                             QGraphicsEllipseItem, QGraphicsItem, QGraphicsPixmapItem, QGraphicsPolygonItem,
                             QGraphicsRectItem, QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout,
                             QInputDialog, QLabel, QListWidget, QListWidgetItem, QMessageBox, QShortcut,
                             QSplitter, QVBoxLayout, QWidget, QFormLayout)

from beviq.ai.pipeline import MODES, PipelineOptions, annotate_image
from beviq.data.brands import format_brand_id
from beviq.data.store import CATEGORIES, CATEGORY_LABELS, PACKAGING_TYPES
from .common import button, dataset_combo, refresh_dataset_combo, row, run_in_thread

COLORS = {"brand_name": QColor("#2563eb"), "brand_symbol": QColor("#dc2626"),
          "packaging": QColor("#16a34a"), "unspecified": QColor("#9333ea")}


def _pen(entry, selected=False) -> QPen:
    color = QColor(COLORS.get(entry["category"], QColor("#9333ea")))
    if entry["status"] == "rejected":
        color = QColor("#94a3b8")
    pen = QPen(color, 3 if selected else 2)
    pen.setCosmetic(True)
    if entry["status"] == "pending":
        pen.setStyle(Qt.DashLine)
    elif entry["status"] == "rejected":
        pen.setStyle(Qt.DotLine)
    return pen


class Handle(QGraphicsEllipseItem):
    """Draggable polygon vertex (constant size on screen)."""

    def __init__(self, parent, index):
        super().__init__(-5, -5, 10, 10, parent)
        self.index = index
        self.setBrush(QBrush(QColor("white")))
        self.setPen(QPen(QColor("#0f172a"), 1))
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemSendsGeometryChanges
                      | QGraphicsItem.ItemIgnoresTransformations)
        self.setCursor(Qt.SizeAllCursor)
        self.setZValue(10)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged and self.parentItem():
            self.parentItem().move_vertex(self.index, self.pos())
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.parentItem().editor.commit_item(self.parentItem())

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            self.parentItem().editor.delete_vertex(self.parentItem(), self.index)
            return
        super().mousePressEvent(event)


class PolyItem(QGraphicsPolygonItem):
    def __init__(self, editor, index, points):
        super().__init__(QPolygonF([QPointF(x, y) for x, y in points]))
        self.editor, self.index = editor, index
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable)
        self.handles = []

    def show_handles(self, on: bool):
        for h in self.handles:
            self.scene().removeItem(h) if h.scene() else None
        self.handles = []
        if on:
            for i, p in enumerate(self.polygon()):
                h = Handle(self, i)
                h.setPos(p)
                self.handles.append(h)

    def move_vertex(self, i, pos):
        poly = self.polygon()
        if 0 <= i < poly.count():
            poly[i] = pos
            self.setPolygon(poly)

    def scene_points(self):
        return [(self.mapToScene(p).x(), self.mapToScene(p).y()) for p in self.polygon()]

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.editor.commit_item(self)

    def mouseDoubleClickEvent(self, event):
        self.editor.insert_vertex(self, event.pos())


class BoxItem(QGraphicsRectItem):
    def __init__(self, editor, index, rect: QRectF):
        super().__init__(rect)
        self.editor, self.index = editor, index
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable)
        self.setAcceptHoverEvents(True)
        self._corner = None

    def _corner_at(self, pos):
        tol = 9 / max(0.01, self.editor.view.transform().m11())
        r = self.rect()
        for name, pt in (("tl", r.topLeft()), ("tr", r.topRight()), ("bl", r.bottomLeft()), ("br", r.bottomRight())):
            if abs(pos.x() - pt.x()) <= tol and abs(pos.y() - pt.y()) <= tol:
                return name
        return None

    def hoverMoveEvent(self, event):
        corner = self._corner_at(event.pos())
        self.setCursor(Qt.SizeFDiagCursor if corner in ("tl", "br") else
                       Qt.SizeBDiagCursor if corner else Qt.OpenHandCursor)

    def mousePressEvent(self, event):
        self._corner = self._corner_at(event.pos()) if self.isSelected() else None
        if self._corner:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._corner:
            r = QRectF(self.rect())
            p = event.pos()
            if "l" in self._corner:
                r.setLeft(p.x())
            if "r" in self._corner:
                r.setRight(p.x())
            if "t" in self._corner:
                r.setTop(p.y())
            if "b" in self._corner:
                r.setBottom(p.y())
            self.setRect(r.normalized())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._corner = None
        super().mouseReleaseEvent(event)
        self.editor.commit_item(self)

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        if self.isSelected():
            s = 6 / max(0.01, self.editor.view.transform().m11())
            painter.setBrush(QBrush(QColor("white")))
            painter.setPen(QPen(QColor("#0f172a"), 0))
            r = self.rect()
            for pt in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()):
                painter.drawRect(QRectF(pt.x() - s / 2, pt.y() - s / 2, s, s))


class Canvas(QGraphicsView):
    """Zoomable view with box / polygon drawing tools."""

    def __init__(self, editor):
        super().__init__()
        self.editor = editor
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setBackgroundBrush(QColor("#e2e8f0"))
        self.tool = "select"
        self._start = None
        self._temp = None
        self._poly_points = []

    def set_tool(self, tool):
        self.cancel_drawing()
        self.tool = tool
        self.setDragMode(QGraphicsView.RubberBandDrag if tool == "select" else QGraphicsView.NoDrag)
        self.viewport().setCursor(Qt.ArrowCursor if tool == "select" else Qt.CrossCursor)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def fit(self):
        if self.editor.pixmap_item:
            self.fitInView(self.editor.pixmap_item, Qt.KeepAspectRatio)

    def _clamp(self, p: QPointF) -> QPointF:
        w, h = self.editor.img_w, self.editor.img_h
        return QPointF(min(max(p.x(), 0), w), min(max(p.y(), 0), h))

    def mousePressEvent(self, event):
        if self.tool == "box" and event.button() == Qt.LeftButton:
            self._start = self._clamp(self.mapToScene(event.pos()))
            self._temp = self.scene().addRect(QRectF(self._start, self._start), QPen(QColor("#f59e0b"), 0, Qt.DashLine))
            return
        if self.tool == "polygon" and event.button() == Qt.LeftButton:
            self._poly_points.append(self._clamp(self.mapToScene(event.pos())))
            self._draw_temp_poly()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.tool == "box" and self._temp is not None:
            self._temp.setRect(QRectF(self._start, self._clamp(self.mapToScene(event.pos()))).normalized())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.tool == "box" and self._temp is not None:
            rect = self._temp.rect()
            self.scene().removeItem(self._temp)
            self._temp = None
            if rect.width() >= 4 and rect.height() >= 4:
                self.editor.add_shape("bbox", [rect.left(), rect.top(), rect.right(), rect.bottom()])
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.tool == "polygon":
            self.finish_polygon()
            return
        super().mouseDoubleClickEvent(event)

    def _draw_temp_poly(self):
        if self._temp is not None:
            self.scene().removeItem(self._temp)
        pen = QPen(QColor("#f59e0b"), 0, Qt.DashLine)
        self._temp = self.scene().addPolygon(QPolygonF(self._poly_points), pen)

    def finish_polygon(self):
        points = [(p.x(), p.y()) for p in self._poly_points]
        # A double click adds the same point twice: drop near-duplicates.
        clean = []
        for p in points:
            if not clean or abs(p[0] - clean[-1][0]) + abs(p[1] - clean[-1][1]) > 1:
                clean.append(p)
        self.cancel_drawing()
        if len(clean) >= 3:
            self.editor.add_shape("polygon", clean)

    def cancel_drawing(self):
        if self._temp is not None and self._temp.scene():
            self.scene().removeItem(self._temp)
        self._temp, self._start, self._poly_points = None, None, []

    def keyPressEvent(self, event):
        if self.tool == "polygon":
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.finish_polygon()
                return
            if event.key() == Qt.Key_Escape:
                self.cancel_drawing()
                return
            if event.key() == Qt.Key_Backspace and self._poly_points:
                self._poly_points.pop()
                self._draw_temp_poly()
                return
        super().keyPressEvent(event)


class EditorPage(QWidget):
    """Full manual editor with dataset navigator and property panel."""

    status_message = pyqtSignal(str)

    def __init__(self, store, default_category="brand_symbol", preset_mode="name_symbol", title_text="Manual Annotation"):
        super().__init__()
        self.store = store
        self.image_ids: list[int] = []
        self.position = -1
        self.image = None
        self.anns: list[dict] = []
        self.loaded_ids: set[int] = set()
        self.undo_stack, self.redo_stack = [], []
        self.dirty = False
        self.pixmap_item = None
        self.img_w = self.img_h = 1
        self._syncing = False
        self._build(default_category, preset_mode, title_text)

    # ================================================================== UI
    def _build(self, default_category, preset_mode, title_text):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        heading = QLabel(title_text)
        heading.setObjectName("title")
        self.dataset = dataset_combo(self.store)
        self.dataset.currentIndexChanged.connect(self.reload_images)
        self.filter = QComboBox()
        self.filter.addItems(["All images", "Unannotated", "Annotated (needs review)", "Reviewed", "Failed"])
        self.filter.currentIndexChanged.connect(self.reload_images)
        self.folder = QComboBox()
        self.folder.currentIndexChanged.connect(self.reload_images)
        self.position_label = QLabel("0 / 0")
        root.addWidget(row(heading, None, "Dataset:", self.dataset, "Folder:", self.folder, "Show:", self.filter))
        root.addWidget(row(button("◀ Prev (A)", self.prev_image), button("Next (D) ▶", self.next_image),
                           self.position_label, None,
                           button("Select (V)", lambda: self.set_tool("select")),
                           button("▭ Box (B)", lambda: self.set_tool("box")),
                           button("⬠ Polygon (P)", lambda: self.set_tool("polygon"),
                                  tooltip="Click points; double-click or Enter to finish; Backspace removes "
                                          "the last point; Esc cancels. Double-click an edge to add a "
                                          "point, right-click a point to delete it."),
                           button("↶ Undo", self.undo), button("↷ Redo", self.redo),
                           button("Fit (F)", lambda: self.view.fit()), button("100%", self._zoom_100),
                           button("💾 Save (Ctrl+S)", self.save, "success")))

        splitter = QSplitter()
        self.view = Canvas(self)
        self.view.scene().selectionChanged.connect(self._on_selection)
        splitter.addWidget(self.view)

        side = QWidget()
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(6, 0, 0, 0)
        self.info = QLabel("No image")
        self.info.setWordWrap(True)
        self.info.setObjectName("muted")
        side_lay.addWidget(self.info)

        new_box = QGroupBox("New shapes")
        new_lay = QFormLayout(new_box)
        self.new_category = QComboBox()
        for c in CATEGORIES:
            self.new_category.addItem(CATEGORY_LABELS[c], c)
        self.new_category.setCurrentIndex(max(0, self.new_category.findData(default_category)))
        new_lay.addRow("Category:", self.new_category)
        self.new_brand = self._brand_combo()
        new_lay.addRow("Brand:", self.new_brand)
        side_lay.addWidget(new_box)

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self._on_list_selection)
        side_lay.addWidget(QLabel("Annotations on this image:"))
        side_lay.addWidget(self.list, 1)

        props = QGroupBox("Selected annotation")
        form = QFormLayout(props)
        self.p_category = QComboBox()
        for c in CATEGORIES + ["unspecified"]:
            self.p_category.addItem(CATEGORY_LABELS[c], c)
        self.p_brand = self._brand_combo()
        self.p_packaging = QComboBox()
        self.p_packaging.addItem("—", "")
        for p in PACKAGING_TYPES:
            self.p_packaging.addItem(p.replace("_", " "), p)
        self.p_volume = QDoubleSpinBox()
        self.p_volume.setRange(0, 5000)
        self.p_volume.setDecimals(0)
        self.p_volume.setSuffix(" ml")
        self.p_volume.setSpecialValueText("—")
        self.p_meta = QLabel("")
        self.p_meta.setWordWrap(True)
        self.p_meta.setObjectName("muted")
        form.addRow("Category:", self.p_category)
        form.addRow("Brand:", row(self.p_brand, button("+ New", self._new_brand)))
        form.addRow("Packaging:", self.p_packaging)
        form.addRow("Volume:", self.p_volume)
        form.addRow(self.p_meta)
        form.addRow(row(button("✔ Approve", lambda: self._set_status("approved"), "success"),
                        button("✖ Reject", lambda: self._set_status("rejected")),
                        button("🗑 Delete", self.delete_selected, "danger")))
        for widget in (self.p_category, self.p_brand, self.p_packaging):
            widget.currentIndexChanged.connect(self._on_props_changed)
        self.p_volume.valueChanged.connect(self._on_props_changed)
        side_lay.addWidget(props)

        ai_box = QGroupBox("Image")
        ai_lay = QVBoxLayout(ai_box)
        self.ai_mode = QComboBox()
        for key, label in MODES.items():
            self.ai_mode.addItem(label, key)
        self.ai_mode.setCurrentIndex(max(0, self.ai_mode.findData(preset_mode)))
        self.show_rejected = QCheckBox("Show rejected")
        self.show_rejected.toggled.connect(lambda: self.load_image(self.position))
        ai_lay.addWidget(row(button("✔ Approve all", self.approve_all, "success"), self.show_rejected))
        ai_lay.addWidget(row(button("🤖 Run AI on this image", self.run_ai, "primary"), self.ai_mode))
        side_lay.addWidget(ai_box)
        side.setMinimumWidth(330)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        for keys, slot in (("Ctrl+S", self.save), ("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo),
                           ("Ctrl+Shift+Z", self.redo)):
            shortcut = QShortcut(QKeySequence(keys), self, slot)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        # Single-letter keys only act while the image canvas has focus, so typing a
        # brand name in a search box never triggers a tool.
        for keys, slot in (("A", self.prev_image), ("D", self.next_image),
                           ("B", lambda: self.set_tool("box")), ("P", lambda: self.set_tool("polygon")),
                           ("V", lambda: self.set_tool("select")), ("F", lambda: self.view.fit()),
                           ("Delete", self.delete_selected)):
            shortcut = QShortcut(QKeySequence(keys), self.view, slot)
            shortcut.setContext(Qt.WidgetShortcut)
        self.refresh_lists()

    def _brand_combo(self) -> QComboBox:
        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.NoInsert)
        combo.completer().setCompletionMode(QCompleter.PopupCompletion)
        combo.completer().setFilterMode(Qt.MatchContains)
        return combo

    def _fill_brand_combo(self, combo, brands):
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("— Unknown brand —", None)
        for b in brands:
            combo.addItem(f"{b['code']} · {b['name']}" + ("" if b["active"] else " (inactive)"), b["id"])
        idx = combo.findData(current)
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def refresh_lists(self):
        brands = self.store.brands.all()
        self._fill_brand_combo(self.new_brand, brands)
        self._fill_brand_combo(self.p_brand, brands)
        refresh_dataset_combo(self.dataset, self.store)
        self.reload_images()

    # ============================================================ images
    def reload_images(self):
        if self.dirty and self.image:
            self.save()
        dataset_id = self.dataset.currentData()
        folders = sorted({i["folder"] for i in self.store.images(dataset_id)}) if dataset_id else []
        current_folder = self.folder.currentData()
        self.folder.blockSignals(True)
        self.folder.clear()
        self.folder.addItem("All folders", None)
        for f in folders:
            self.folder.addItem(f or "(root)", f)
        idx = self.folder.findData(current_folder)
        self.folder.setCurrentIndex(idx if idx >= 0 else 0)
        self.folder.blockSignals(False)
        status = {1: "unannotated", 2: "annotated", 3: "reviewed", 4: "failed"}.get(self.filter.currentIndex())
        self.image_ids = [i["id"] for i in self.store.images(dataset_id, status=status,
                                                              folder=self.folder.currentData())] if dataset_id else []
        self.load_image(0 if self.image_ids else -1)

    def open_image(self, image_id: int):
        """Jump to an image (used by Review / Dataset pages)."""
        image = self.store.image(image_id)
        if not image:
            return
        idx = self.dataset.findData(image["dataset_id"])
        if idx >= 0 and idx != self.dataset.currentIndex():
            self.dataset.setCurrentIndex(idx)
        if image_id not in self.image_ids:
            self.filter.setCurrentIndex(0)
            self.folder.setCurrentIndex(0)
            self.reload_images()
        if image_id in self.image_ids:
            self.load_image(self.image_ids.index(image_id))

    def load_image(self, position: int):
        scene = self.view.scene()
        # Clearing the scene emits selectionChanged for items that are being
        # deleted; ignore it (touching deleted items aborts the app).
        self._syncing = True
        self.items = []
        self.view.cancel_drawing()
        scene.clear()
        self._syncing = False
        self.pixmap_item = None
        self.anns, self.loaded_ids = [], set()
        self.undo_stack, self.redo_stack = [], []
        self.dirty = False
        self.position = position
        if position < 0 or position >= len(self.image_ids):
            self.image = None
            self.position_label.setText(f"0 / {len(self.image_ids)}")
            self.info.setText("No images. Import a dataset in Dataset Management.")
            self.list.clear()
            return
        self.image = self.store.image(self.image_ids[position])
        reader = QImageReader(self.image["path"])
        reader.setAutoTransform(True)
        qimage = reader.read()
        if qimage.isNull():
            self.info.setText(f"Cannot open image:\n{self.image['path']}")
            return
        self.img_w, self.img_h = qimage.width(), qimage.height()
        self.pixmap_item = QGraphicsPixmapItem(QPixmap.fromImage(qimage))
        self.pixmap_item.setZValue(-1)
        scene.addItem(self.pixmap_item)
        scene.setSceneRect(QRectF(0, 0, self.img_w, self.img_h))
        show_rejected = self.show_rejected.isChecked()
        for a in self.store.annotations(self.image["id"]):
            if a["status"] == "rejected" and not show_rejected:
                continue
            self.loaded_ids.add(a["id"])
            self.anns.append(self._to_pixels(a))
        self.position_label.setText(f"{position + 1} / {len(self.image_ids)}")
        self.render()
        self.view.fit()
        self._update_info()

    def _update_info(self):
        if not self.image:
            return
        counts = {s: sum(1 for a in self.anns if a["status"] == s) for s in ("pending", "approved", "rejected")}
        self.info.setText(f"{os.path.basename(self.image['path'])}  ({self.img_w}×{self.img_h})\n"
                          f"Folder: {self.image['folder'] or '-'} · status: {self.image['status']}\n"
                          f"{len(self.anns)} annotation(s): {counts['approved']} approved, "
                          f"{counts['pending']} pending" + (" · unsaved changes" if self.dirty else ""))

    def _to_pixels(self, a: dict) -> dict:
        e = copy.deepcopy(a)
        if a["shape"] == "bbox":
            x1, y1, x2, y2 = a["coords"]
            e["coords"] = [x1 * self.img_w, y1 * self.img_h, x2 * self.img_w, y2 * self.img_h]
        else:
            e["coords"] = [[x * self.img_w, y * self.img_h] for x, y in a["coords"]]
        return e

    def _to_norm(self, e: dict):
        if e["shape"] == "bbox":
            x1, y1, x2, y2 = e["coords"]
            return [max(0.0, min(1.0, x1 / self.img_w)), max(0.0, min(1.0, y1 / self.img_h)),
                    max(0.0, min(1.0, x2 / self.img_w)), max(0.0, min(1.0, y2 / self.img_h))]
        return [[max(0.0, min(1.0, x / self.img_w)), max(0.0, min(1.0, y / self.img_h))] for x, y in e["coords"]]

    def prev_image(self):
        if self.position > 0:
            if self.dirty:
                self.save()
            self.load_image(self.position - 1)

    def next_image(self):
        if self.position < len(self.image_ids) - 1:
            if self.dirty:
                self.save()
            self.load_image(self.position + 1)

    def _zoom_100(self):
        self.view.resetTransform()

    # ============================================================ render
    def render(self, keep_selection: list[int] | None = None):
        scene = self.view.scene()
        self._syncing = True
        for item in list(scene.items()):
            if item is not self.pixmap_item and item.parentItem() is None:
                scene.removeItem(item)
        self.items = []
        brands = {b["id"]: b["name"] for b in self.store.brands.all()}
        self.list.clear()
        for i, e in enumerate(self.anns):
            if e["shape"] == "bbox":
                x1, y1, x2, y2 = e["coords"]
                item = BoxItem(self, i, QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized())
            else:
                item = PolyItem(self, i, e["coords"])
            item.setPen(_pen(e))
            fill = QColor(COLORS.get(e["category"], QColor("#9333ea")))
            fill.setAlpha(28)
            item.setBrush(QBrush(fill))
            scene.addItem(item)
            self.items.append(item)
            label = (f"{CATEGORY_LABELS.get(e['category'], e['category'])} · "
                     f"{brands.get(e['brand_id'], 'Unknown') if e['category'] != 'packaging' else (e['packaging'] or 'packaging')}"
                     f" · {e['status']} · {e['source']}"
                     + (f" · {e['confidence']:.2f}" if e.get("confidence") is not None else ""))
            QListWidgetItem(label, self.list)
        for i in keep_selection or []:
            if i < len(self.items):
                self.items[i].setSelected(True)
        self._syncing = False
        self._on_selection()
        self._update_info()

    # ============================================================ edits
    def _snapshot(self):
        self.undo_stack.append(copy.deepcopy(self.anns))
        self.redo_stack.clear()
        self.dirty = True

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(copy.deepcopy(self.anns))
            self.anns = self.undo_stack.pop()
            self.dirty = True
            self.render()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(copy.deepcopy(self.anns))
            self.anns = self.redo_stack.pop()
            self.dirty = True
            self.render()

    def set_tool(self, tool):
        self.view.set_tool(tool)
        self.status_message.emit({"select": "Select / move / resize",
                                  "box": "Box tool: drag to draw",
                                  "polygon": "Polygon tool: click points, double-click or Enter to finish"}[tool])

    def add_shape(self, shape, coords):
        if not self.image:
            return
        self._snapshot()
        self.anns.append({"id": None, "category": self.new_category.currentData(), "shape": shape,
                          "coords": coords, "brand_id": self.new_brand.currentData(), "packaging": "",
                          "volume_ml": None, "text": "", "confidence": None, "source": "manual",
                          "method": "manual", "status": "approved", "locked": True})
        self.render(keep_selection=[len(self.anns) - 1])

    def commit_item(self, item):
        if item.index >= len(self.anns):
            return
        e = self.anns[item.index]
        if isinstance(item, BoxItem):
            r = item.mapRectToScene(item.rect())
            new = [max(0, r.left()), max(0, r.top()), min(self.img_w, r.right()), min(self.img_h, r.bottom())]
        else:
            new = [[min(max(x, 0), self.img_w), min(max(y, 0), self.img_h)] for x, y in item.scene_points()]
        if _changed(e["coords"], new):
            self._snapshot()
            e["coords"] = new
            self.render(keep_selection=[item.index])

    def insert_vertex(self, item, pos):
        poly = item.polygon()
        best, best_d = 0, float("inf")
        for i in range(poly.count()):
            a, b = poly[i], poly[(i + 1) % poly.count()]
            mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
            d = (mid.x() - pos.x()) ** 2 + (mid.y() - pos.y()) ** 2
            if d < best_d:
                best, best_d = i, d
        self._snapshot()
        scene_pos = item.mapToScene(pos)
        self.anns[item.index]["coords"].insert(best + 1, [scene_pos.x(), scene_pos.y()])
        self.render(keep_selection=[item.index])

    def delete_vertex(self, item, index):
        coords = self.anns[item.index]["coords"]
        if len(coords) <= 3:
            return
        self._snapshot()
        coords.pop(index)
        self.render(keep_selection=[item.index])

    def selected_indexes(self) -> list[int]:
        return [i for i, item in enumerate(getattr(self, "items", [])) if item.isSelected()]

    def delete_selected(self):
        indexes = self.selected_indexes()
        if not indexes:
            return
        self._snapshot()
        self.anns = [e for i, e in enumerate(self.anns) if i not in indexes]
        self.render()

    def _on_selection(self):
        if self._syncing:
            return
        indexes = self.selected_indexes()
        for i, item in enumerate(getattr(self, "items", [])):
            if isinstance(item, PolyItem):
                item.show_handles(i in indexes and len(indexes) == 1)
            item.setPen(_pen(self.anns[i], i in indexes))
        self._syncing = True
        self.list.clearSelection()
        for i in indexes:
            self.list.item(i).setSelected(True)
        self._syncing = False
        self._load_props(indexes)

    def _on_list_selection(self):
        if self._syncing:
            return
        rows = [self.list.row(i) for i in self.list.selectedItems()]
        self._syncing = True
        for i, item in enumerate(self.items):
            item.setSelected(i in rows)
        self._syncing = False
        self._on_selection()

    def _load_props(self, indexes):
        widgets = (self.p_category, self.p_brand, self.p_packaging, self.p_volume)
        for w in widgets:
            w.blockSignals(True)
            w.setEnabled(bool(indexes))
        if indexes:
            e = self.anns[indexes[0]]
            self.p_category.setCurrentIndex(max(0, self.p_category.findData(e["category"])))
            idx = self.p_brand.findData(e["brand_id"])
            self.p_brand.setCurrentIndex(idx if idx >= 0 else 0)
            self.p_packaging.setCurrentIndex(max(0, self.p_packaging.findData(e["packaging"] or "")))
            self.p_volume.setValue(e["volume_ml"] or 0)
            conf = f"{e['confidence']:.2f}" if e.get("confidence") is not None else "–"
            self.p_meta.setText(f"Brand ID: {format_brand_id(e['brand_id'])} · source: {e['source']} · "
                                f"status: {e['status']} · confidence: {conf}\n{e.get('method', '')}"
                                + (f"\nOCR text: {e['text']}" if e.get("text") else "")
                                + (f"\n({len(indexes)} selected: changes apply to all)" if len(indexes) > 1 else ""))
        else:
            self.p_meta.setText("Select an annotation on the image or in the list.")
        for w in widgets:
            w.blockSignals(False)

    def _on_props_changed(self):
        indexes = self.selected_indexes()
        if not indexes:
            return
        self._snapshot()
        for i in indexes:
            e = self.anns[i]
            e["category"] = self.p_category.currentData()
            e["brand_id"] = self.p_brand.currentData()
            e["packaging"] = self.p_packaging.currentData() or ""
            e["volume_ml"] = self.p_volume.value() or None
        self.render(keep_selection=indexes)

    def _new_brand(self):
        name, ok = QInputDialog.getText(self, "New brand", "Brand name (a new permanent Brand ID is created):")
        if not ok or not name.strip():
            return
        try:
            brand = self.store.brands.add(name.strip())
        except ValueError as exc:
            QMessageBox.warning(self, "New brand", str(exc))
            return
        brands = self.store.brands.all()
        self._fill_brand_combo(self.p_brand, brands)
        self._fill_brand_combo(self.new_brand, brands)
        self.p_brand.setCurrentIndex(self.p_brand.findData(brand["id"]))

    def _set_status(self, status):
        indexes = self.selected_indexes()
        if not indexes:
            return
        self._snapshot()
        for i in indexes:
            self.anns[i]["status"] = status
        self.save()

    def approve_all(self):
        if not self.anns:
            return
        self._snapshot()
        for e in self.anns:
            if e["status"] == "pending":
                e["status"] = "approved"
        self.save()

    # ============================================================== save
    def save(self) -> bool:
        if not self.image:
            return False
        image_id = self.image["id"]
        current = {a["id"]: a for a in self.store.annotations(image_id)}
        kept = set()
        try:
            for e in self.anns:
                norm = self._to_norm(e)
                fields = {"category": e["category"], "brand_id": e["brand_id"],
                          "packaging": e["packaging"] or "", "volume_ml": e["volume_ml"]}
                if e["id"] is None or e["id"] not in current:
                    e["id"] = self.store.add_annotation(image_id, e["category"], e["shape"], norm,
                                                        brand_id=e["brand_id"], packaging=fields["packaging"],
                                                        volume_ml=e["volume_ml"], source="manual",
                                                        method="manual", status="approved")
                    kept.add(e["id"])
                    continue
                orig = current[e["id"]]
                kept.add(e["id"])
                geometry = e["shape"] != orig["shape"] or _changed(orig["coords"], norm, 1e-4)
                props = any(orig[k] != v for k, v in fields.items())
                if geometry or props:
                    if orig["source"] == "ai":
                        # Keep the prediction (as rejected) for evaluation; the corrected
                        # annotation becomes manual ground truth.
                        self.store.set_status([orig["id"]], "rejected")
                        e["id"] = self.store.add_annotation(
                            image_id, e["category"], e["shape"], norm, brand_id=e["brand_id"],
                            packaging=fields["packaging"], volume_ml=e["volume_ml"], text=orig["text"],
                            confidence=orig["confidence"], source="manual",
                            method=f"corrected AI ({orig['method']})", status="approved")
                        kept.add(e["id"])
                        continue
                    self.store.update_annotation(e["id"], shape=e["shape"], coords=norm, **fields)
                if e["status"] != orig["status"]:
                    self.store.set_status([e["id"]], e["status"])
            for ann_id in self.loaded_ids - kept:
                if ann_id not in current:
                    continue
                if current[ann_id]["source"] == "ai":
                    self.store.set_status([ann_id], "rejected")   # deleted prediction = false positive
                else:
                    self.store.delete_annotations([ann_id])
        except ValueError as exc:
            QMessageBox.warning(self, "Save", f"Could not save an annotation: {exc}")
            return False
        self.status_message.emit(f"Saved {os.path.basename(self.image['path'])}")
        position = self.position
        undo = self.undo_stack
        self.load_image(position)
        self.undo_stack = undo
        return True

    # ============================================================ AI
    def run_ai(self):
        if not self.image:
            return
        if self.dirty:
            self.save()
        image = self.image
        mode = self.ai_mode.currentData()
        self.status_message.emit(f"Running AI ({MODES[mode]}) on {os.path.basename(image['path'])}…")

        def work():
            anns = annotate_image(image["path"], self.store, PipelineOptions(mode=mode), image["folder"])
            return self.store.replace_ai_annotations(image["id"], anns)

        def done(count):
            self.status_message.emit(f"AI added {count} annotation(s) (pending review). "
                                     "Your manual/approved annotations were kept.")
            self.load_image(self.position)
        run_in_thread(work, done)


def _changed(a, b, tol=0.5) -> bool:
    flat_a = [v for p in a for v in (p if isinstance(p, (list, tuple)) else [p])]
    flat_b = [v for p in b for v in (p if isinstance(p, (list, tuple)) else [p])]
    return len(flat_a) != len(flat_b) or any(abs(x - y) > tol for x, y in zip(flat_a, flat_b))
