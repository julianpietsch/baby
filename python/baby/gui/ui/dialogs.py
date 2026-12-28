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
"""Small dialogs used for curation"""
from contextlib import contextmanager

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox,
                            QGridLayout, QHBoxLayout, QLabel, QListWidget,
                            QMessageBox, QProgressDialog, QSlider,
                            QVBoxLayout)

from ...errors import BadFile, BadParam


def choose_items(parent, title, items, chosen=(), several=False):
    """Ask the user to choose from a list

    Returns:
        A list of the chosen items, or None if cancelled.
    """
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    widget = QListWidget()
    if several:
        widget.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
    widget.addItems(items)
    for i, item in enumerate(items):
        if item in chosen:
            widget.item(i).setSelected(True)
    widget.itemDoubleClicked.connect(dialog.accept)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                               | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout = QVBoxLayout(dialog)
    layout.addWidget(widget)
    layout.addWidget(buttons)
    dialog.resize(250, 200)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    found = [item for i, item in enumerate(items)
             if widget.item(i).isSelected()]
    dialog.deleteLater()
    return found if accepted and found else None


class NormDialog(QDialog):
    """Sliders for the display limits of each channel

    Args:
        channels: Names of channels.
        limits: Dict of (min, max) by channel, updated as sliders move.
        changed: Function to call after each change.
    """

    def __init__(self, parent, channels, limits, changed):
        super().__init__(parent)
        self.setWindowTitle('Adjust normalisation...')
        self.limits, self.changed = limits, changed
        self.channels = QListWidget()
        self.channels.addItems(channels)
        self.channels.setFixedWidth(200)
        self.sliders = []
        grid = QGridLayout()
        for row, text in enumerate(('Min:', 'Max:')):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 1000)
            slider.valueChanged.connect(self._slide)
            self.sliders.append(slider)
            grid.addWidget(QLabel(text), row, 0)
            grid.addWidget(slider, row, 1)
        layout = QHBoxLayout(self)
        layout.addWidget(self.channels)
        layout.addLayout(grid, 1)
        self.channels.currentTextChanged.connect(self._show)
        self.channels.setCurrentRow(0)
        self.resize(600, 90)

    def _show(self, channel):
        for slider, value in zip(self.sliders,
                                 self.limits.get(channel, (0, 1))):
            slider.blockSignals(True)
            slider.setValue(int(round(1000 * value)))
            slider.blockSignals(False)

    def _slide(self):
        self.limits[self.channels.currentItem().text()] = tuple(
            slider.value() / 1000 for slider in self.sliders)
        self.changed()


@contextmanager
def progress(parent, text, total):
    """Shows progress, giving a function to report the number done

    The function returns False once the user has cancelled.
    """
    dialog = QProgressDialog(text, 'Cancel', 0, total, parent)
    dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setMinimumDuration(500)

    def update(n):
        dialog.setValue(n)
        return not dialog.wasCanceled()

    try:
        yield update
    finally:
        dialog.close()
        dialog.deleteLater()


def run_steps(parent, text, steps, total,
              errors=(OSError, BadFile, BadParam, KeyError, IndexError,
                      ValueError)):
    """Run a generator with a progress bar

    Returns:
        Whether it finished. If not, the user has cancelled, or has been shown
        a message with the error.
    """
    try:
        with progress(parent, text, total) as update:
            for i, _ in enumerate(steps):
                if not update(i + 1):
                    steps.close()
                    return False
    except errors as err:
        QMessageBox.critical(parent, text, str(err))
        return False
    return True
