# If you publish results that make use of this software or the Birth Annotator
# for Budding Yeast algorithm, please cite:
# Pietsch, J.M.J., Muñoz, A.F., Adjavon, D.-Y.A., Farquhar, I., Clark, I.B.N.,
# and Swain, P.S. (2023). Determining growth rates from bright-field images of
# budding cells through identifying overlaps. eLife. 12:e79812.
# https://doi.org/10.7554/eLife.79812
# 
# 
# The MIT License (MIT)
# 
# Copyright (c) Julian Pietsch, Alán Muñoz and Diane Adjavon 2023
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to
# deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
# sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.
"""Widgets for the strip of trap images and the overview of the position"""
import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import QPointF, QRectF, QSize, Qt, Signal
from qtpy.QtGui import QPainterPath, QPen, QPolygonF
from qtpy.QtWidgets import (QGraphicsPathItem, QGridLayout, QSizePolicy,
                            QSlider, QWidget)

from .render import to_bytes

SLIDER = 20  # width of sliders


class ClickBox(pg.ViewBox):
    """Displays an image without panning or zooming, and reports clicks

    Emits the (x, y) position and whether it was a right click.
    """
    clicked = Signal(object, bool)

    def __init__(self, **kwargs):
        super().__init__(enableMenu=False, enableMouse=False,
                         defaultPadding=0, **kwargs)

    def mouseClickEvent(self, event):
        event.accept()
        if not event.double():
            self._click(event, event.scenePos())

    def mouseDragEvent(self, event, axis=None):
        # If the mouse moves slightly then it is still a click
        event.accept()
        if event.isStart():
            self._click(event, event.buttonDownScenePos())

    def _click(self, event, position):
        left = event.button() == Qt.MouseButton.LeftButton
        right = event.button() == Qt.MouseButton.RightButton
        modifiers = event.modifiers()
        if (not (left or right)
                or modifiers & Qt.KeyboardModifier.ShiftModifier):
            return
        point = self.mapSceneToView(position)
        self.clicked.emit((point.x(), point.y()), bool(
            right or modifiers & Qt.KeyboardModifier.ControlModifier))

    def wheelEvent(self, event, axis=None):
        event.ignore()


def image_view(**kwargs):
    """A view that shows one image, with the first row at the bottom"""
    view, box, image = pg.GraphicsView(), ClickBox(**kwargs), pg.ImageItem()
    view.setCentralItem(box)
    view.scene().setMoveDistance(1)  # otherwise ignores small, quick drags
    view.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
    box.addItem(image)
    return view, box, image


def show_image(box, image, rgb):
    image.setImage(to_bytes(rgb), levels=(0, 255), autoLevels=False)
    box.setRange(QRectF(0, 0, rgb.shape[1], rgb.shape[0]), padding=0)


def path_item(colour, width=1):
    """An item for a line that lets clicks through"""
    item = QGraphicsPathItem()
    pen = QPen(pg.mkColor(colour))
    pen.setWidthF(width)
    pen.setCosmetic(True)
    item.setPen(pen)
    item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
    return item


def arrow_path(start, end):
    start, end = np.array(start, float), np.array(end, float)
    path = QPainterPath(QPointF(*start))
    path.lineTo(QPointF(*end))
    length = np.hypot(*(end - start))
    if length > 0:
        along = (end - start) / length * min(5, 0.4 * length)
        across = 0.6 * along[::-1] * (1, -1)
        for side in (across, -across):
            path.moveTo(QPointF(*end))
            path.lineTo(QPointF(*(end - along + side)))
    return path


class ImageStrip(QWidget):
    """Images of the active trap for successive frames

    If there is not enough space, only part of each image is shown, with sliders
    to choose which part.
    """
    #: Emits the (x, y) position and whether it was a right click
    clicked = Signal(object, bool)
    #: The visible part of images has changed
    panned = Signal()
    resized = Signal()
    #: Emits the index of a knot, or -1 for the centre, its new (x, y) position
    #: and the row of images that it is in
    handle_moved = Signal(int, object, int)
    handle_released = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view, self.box, self.image = image_view()
        self.box.clicked.connect(self.clicked)
        self.x_slider = QSlider(Qt.Orientation.Horizontal)
        self.y_slider = QSlider(Qt.Orientation.Vertical)
        self.x_slider.setFixedHeight(SLIDER)
        self.y_slider.setFixedWidth(SLIDER)
        for slider in (self.x_slider, self.y_slider):
            slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            slider.valueChanged.connect(self.panned)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self.view, 1, 1)
        layout.addWidget(self.y_slider, 1, 2)
        layout.addWidget(self.x_slider, 2, 1)
        for i in (0, 3):
            layout.setRowStretch(i, 1)
            layout.setColumnStretch(i, 1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.wanted = 400, 200
        self._arrows, self._outlines, self._handles = [], [], []
        self._updating = False

    # Size

    def sizeHint(self):
        return QSize(self.wanted[0] + SLIDER + 3, self.wanted[1] + SLIDER + 3)

    def minimumSizeHint(self):
        return QSize(200, 100)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()

    def fit(self, geometry, zoom):
        """Set the shape of the visible part of images to fit the widget"""
        geometry.tile = geometry.source
        self.wanted = tuple(int(round(zoom * n)) for n in geometry.size)
        self.updateGeometry()
        available = (self.width() - SLIDER - 3, self.height() - SLIDER - 3)
        n_columns = 2 * geometry.context + 1
        width, height = (int(((size / zoom) - 3) / n - 3) for size, n in zip(
            available, (n_columns, geometry.n_channels)))
        geometry.tile = (max(min(geometry.source[0], height), 10),
                         max(min(geometry.source[1], width), 10))
        self.view.setFixedSize(*(max(int(round(zoom * n)), 1)
                                 for n in geometry.size))
        for slider, source, tile in zip((self.y_slider, self.x_slider),
                                        geometry.source, geometry.tile):
            slider.blockSignals(True)
            slider.setRange(0, source - tile)
            slider.setEnabled(source > tile)
            slider.blockSignals(False)
        geometry.offset = self.y_slider.value(), self.x_slider.value()

    # Contents

    def show_strip(self, rgb, arrows=()):
        """Display an image and arrows, given as (start, end, colour)"""
        show_image(self.box, self.image, rgb)
        for item in self._arrows:
            self.box.removeItem(item)
        self._arrows = []
        for start, end, colour in arrows:
            item = path_item(tuple(int(255 * c) for c in colour), 2)
            item.setPath(arrow_path(start, end))
            self.box.addItem(item, ignoreBounds=True)
            self._arrows.append(item)

    def show_handles(self, centre=None, points=(), outline=None, shifts=()):
        """Display an outline with handles that can be dragged

        Args:
            centre: (x, y) for the green handle, or None to hide everything.
            points: (x, y) for each blue handle.
            outline: Array of (x, y) along the outline.
            shifts: Offset in y of each row of images, for repeating the above.
        """
        n = 0 if centre is None else len(points) + 1
        shape = len(shifts) if n else 0, n
        if (len(self._handles), len(self._handles[0]) if self._handles
                else 0) != shape:
            self._make_handles(*shape)
        if not n:
            return
        self._updating = True
        polygon = QPolygonF([QPointF(*point) for point in outline])
        for shift, line, handles in zip(shifts, self._outlines,
                                        self._handles):
            path = QPainterPath()
            path.addPolygon(polygon.translated(0, shift))
            path.closeSubpath()
            line.setPath(path)
            for handle, (x, y) in zip(handles, [*points, centre]):
                handle.setPos(x, y + shift)
        self._updating = False

    def _make_handles(self, n_rows, n):
        for item in self._outlines + sum(self._handles, []):
            self.box.removeItem(item)
        self._outlines, self._handles = [], []
        for row in range(n_rows):
            line = path_item('r')
            self.box.addItem(line, ignoreBounds=True)
            self._outlines.append(line)
            handles = []
            for i in range(n):
                colour = 'g' if i == n - 1 else 'b'
                handle = pg.TargetItem(size=7, symbol='o', pen=colour,
                                       brush=colour, hoverBrush='w')
                index = -1 if i == n - 1 else i
                handle.sigPositionChanged.connect(
                    lambda item, index=index, row=row:
                    self._handle_moved(item, index, row))
                handle.sigPositionChangeFinished.connect(
                    self._handle_released)
                self.box.addItem(handle, ignoreBounds=True)
                handles.append(handle)
            self._handles.append(handles)

    def _handle_moved(self, item, index, row):
        if not self._updating:
            self.handle_moved.emit(index, (item.pos().x(), item.pos().y()),
                                   row)

    def _handle_released(self, *_):
        if not self._updating:
            self.handle_released.emit()


class Overview(QWidget):
    """Whole image for the position"""
    #: Emits the (row, column) that was clicked
    clicked = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.view, self.box, self.image = image_view(lockAspect=True)
        self.box.clicked.connect(
            lambda point, _: self.clicked.emit((point[1] - .5, point[0] - .5)))
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.view)
        self.wanted = 370, 370

    def sizeHint(self):
        return QSize(*self.wanted)

    def minimumSizeHint(self):
        return QSize(200, 200)

    def show_image(self, rgb):
        show_image(self.box, self.image, rgb)
