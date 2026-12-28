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
"""Compact controls shared by several windows"""
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QGroupBox,
                            QHBoxLayout, QLabel, QListWidget, QPushButton,
                            QSizePolicy, QWidget)

# Keep controls as compact as in Matlab, whatever the platform
STYLE = '''
QWidget { font-size: 11px; }
QPushButton { padding: 1px 3px; }
QTabWidget::pane { border: 1px solid palette(mid); }
QTabBar::tab { width: 65px; height: 19px; padding: 0px; }
QGroupBox { margin-top: 13px; border: 1px solid palette(mid); }
QGroupBox::title { subcontrol-origin: margin; left: 5px; }
'''


def bold(text):
    label = QLabel(text)
    label.setStyleSheet('font-weight: bold')
    return label


def button(text):
    widget = QPushButton(text)
    widget.setSizePolicy(QSizePolicy.Policy.Ignored,
                         QSizePolicy.Policy.Fixed)
    # A click leaves the focus, and so the space bar, where it was
    widget.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    return widget


def checkbox(text, checked=False):
    widget = QCheckBox(text)
    widget.setChecked(checked)
    widget.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    return widget


def menu(items):
    widget = QComboBox()
    widget.addItems([str(item) for item in items])
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    widget.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    return widget


def item_list():
    widget = QListWidget()
    widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    widget.setUniformItemSizes(True)
    widget.setMinimumHeight(20)
    return widget


def fill(layout, items, height=None):
    """Add widgets, each optionally in a tuple with its stretch"""
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    for item in items:
        widget, stretch = item if isinstance(item, tuple) else (item, 0)
        if height:
            widget.setFixedHeight(height)
        layout.addWidget(widget, stretch)
    return layout


def row(*items, height=23):
    widget = QWidget()
    fill(QHBoxLayout(widget), items, height)
    return widget


def group(title, *items):
    widget = QGroupBox(title)
    fill(QHBoxLayout(widget), [(item, 1) for item in items], 23)
    widget.layout().setContentsMargins(3, 3, 3, 3)
    widget.setFixedHeight(44)
    return widget
