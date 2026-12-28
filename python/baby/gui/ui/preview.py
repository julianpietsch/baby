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
"""Whole images with sliders, as used to create experiments and select traps"""
import numpy as np
from qtpy.QtCore import QRectF, QSize, Qt, Signal
from qtpy.QtGui import QImage, QPainter, QPen
from qtpy.QtWidgets import (QFrame, QGridLayout, QLabel, QScrollArea,
                            QSizePolicy, QSlider, QWidget)

from .images import SLIDER

ZOOMS = (1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4)
ZOOM_NAMES = ('1/4x', '1/3x', '1/2x', '1x', '2x', '3x', '4x')


def brighten(image, centres, shape):
    """Make traps stand out, by multiplying intensities by 1.5"""
    inside = np.zeros(image.shape, dtype=bool)
    half = np.array(shape) // 2
    for centre in np.floor(np.asarray(centres) + .5):
        if np.isfinite(centre).all():
            start = np.maximum(centre - half, 0).astype(int)
            inside[tuple(map(slice, start,
                             (centre + half + 1).astype(int)))] = True
    return np.where(inside, 1.5 * image, image)


class Canvas(QWidget):
    """Shows an image with its first row at the top

    All positions are given as (row, column) in pixels of the image.
    """
    #: Position and whether it was a right click
    clicked = Signal(object, bool)
    #: Start and end of a rectangle, while the mouse is dragged
    dragged = Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image, self.zoom = None, 1
        self.boxes = []  # as (first row, first column, rows, columns), in red
        self.selection = None  # likewise, while drawing
        self._start = None

    def set_image(self, image, zoom, outlines=None):
        """Display an image after scaling from its minimum to maximum

        Args:
            image: The image.
            zoom: Pixels of the screen for each of the image.
            outlines: Rows and columns of pixels to show in green.
        """
        low, high = float(image.min()), float(image.max())
        pixels = np.rint((image - low) * 255 / max(high - low, 1e-9)
                         ).astype('uint8')
        rows, columns = pixels.shape
        if outlines is None:
            self.image = QImage(pixels.tobytes(), columns, rows, columns,
                                QImage.Format.Format_Grayscale8).copy()
        else:
            pixels = np.repeat(pixels[..., None], 3, axis=2)
            pixels[outlines] = 0, 255, 0
            self.image = QImage(pixels.tobytes(), columns, rows, 3 * columns,
                                QImage.Format.Format_RGB888).copy()
        self.zoom = zoom
        self.setFixedSize(self.sizeHint())
        self.update()

    def sizeHint(self):
        if self.image is None:
            return QSize(512, 512)
        return QSize(*(max(int(round(self.zoom * n)), 1) for n in (
            self.image.width(), self.image.height())))

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.image is None:
            painter.fillRect(self.rect(), Qt.GlobalColor.black)
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.rect(), self.image)
        for boxes, colour in ((self.boxes, Qt.GlobalColor.red),
                              ([self.selection], Qt.GlobalColor.yellow)):
            painter.setPen(QPen(colour, 1))
            for box in filter(None, boxes):
                row, column, height, width = (self.zoom * n for n in box)
                painter.drawRect(QRectF(column, row, width - 1, height - 1))

    def _position(self, event):
        # At the middle of a pixel of the screen
        point = event.position()
        return tuple((n + .5) / self.zoom - .5
                     for n in (point.y(), point.x()))

    def mousePressEvent(self, event):
        if self.image is None:
            return
        right = (event.button() == Qt.MouseButton.RightButton
                 or event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        self._start = None if right else self._position(event)
        self.clicked.emit(self._position(event), bool(right))

    def mouseMoveEvent(self, event):
        if self._start is not None:
            self.dragged.emit(self._start, self._position(event))

    def mouseReleaseEvent(self, event):
        self._start = None


class Preview(QWidget):
    """An image with sliders for when there is not enough space

    Args:
        controls: Optional widgets to place below the image, each in a tuple
            with a widget for its label.
    """

    def __init__(self, controls=(), parent=None):
        super().__init__(parent)
        self.canvas = Canvas()
        self.area = QScrollArea()
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.area.setWidget(self.canvas)
        self.area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.area.setSizePolicy(QSizePolicy.Policy.Expanding,
                                QSizePolicy.Policy.Expanding)
        self.area.setMinimumSize(200, 200)
        for name in ('Horizontal', 'Vertical'):
            getattr(self.area, 'set{}ScrollBarPolicy'.format(name))(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.x_slider = QSlider(Qt.Orientation.Horizontal)
        self.y_slider = QSlider(Qt.Orientation.Vertical)
        self.y_slider.setInvertedAppearance(True)
        self.x_slider.setFixedHeight(SLIDER)
        self.y_slider.setFixedWidth(SLIDER)
        for slider, bar in (
                (self.x_slider, self.area.horizontalScrollBar()),
                (self.y_slider, self.area.verticalScrollBar())):
            self._link(slider, bar)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self.y_slider, 0, 0)
        layout.addWidget(self.area, 0, 1)
        layout.addWidget(QLabel('xy'), 1, 0)
        layout.addWidget(self.x_slider, 1, 1)
        for i, (label, widget) in enumerate(controls):
            layout.addWidget(label, i + 2, 0)
            layout.addWidget(widget, i + 2, 1)
        self.extra = QSize(SLIDER + 3, (SLIDER + 3) * (1 + len(controls)))

    @staticmethod
    def _link(slider, bar):
        def set_range(low, high):
            slider.setRange(low, high)
            slider.setEnabled(high > low)
        set_range(0, 0)
        bar.rangeChanged.connect(set_range)
        bar.valueChanged.connect(slider.setValue)
        slider.valueChanged.connect(bar.setValue)

    def sizeHint(self):
        return self.canvas.sizeHint() + self.extra


def largest_zoom(shape, available):
    """Index of the largest zoom, up to 1, for which an image fits

    Args:
        shape: Number of rows and columns.
        available: Width and height.
    """
    limit = min(available[0] / shape[1], available[1] / shape[0], 1)
    return max([i for i, zoom in enumerate(ZOOMS) if zoom <= limit],
               default=0)
