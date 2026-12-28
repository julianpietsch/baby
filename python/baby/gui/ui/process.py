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
"""Parts shared by the windows for each step of processing"""
import numpy as np
from qtpy.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox,
                            QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                            QListWidget, QMessageBox, QSpinBox)

from ...errors import BadFile, BadParam
from ..images.readers import MissingReader
from .progress import ERRORS


def parse_indices(text, what='numbers'):
    """Convert text such as '1-3, 5' to a sorted list of 0-based indices"""
    found = set()
    try:
        for part in filter(None, text.replace(' ', '').split(',')):
            first, _, last = part.partition('-')
            first, last = int(first), int(last or first)
            if not 1 <= first <= last:
                raise ValueError
            found.update(range(first - 1, last))
    except ValueError:
        raise BadParam('Specify {} like this: 1-3, 5'.format(what)) from None
    return sorted(found)


def parse_number(widget, name, low=-np.inf, high=np.inf, default=None):
    """Value of a text box

    Args:
        widget: The `QLineEdit`.
        name: Description to use for an error.
        low, high: Limits, inclusive.
        default: Value if empty. If None, then it cannot be empty.
    """
    text = widget.text().strip()
    if not text and default is not None:
        return default
    try:
        value = float(text)
    except ValueError:
        value = np.nan
    if not low <= value <= high:
        raise BadParam('Specify a valid {}'.format(name))
    return int(value) if value.is_integer() else value


def number_box(value='', placeholder=''):
    widget = QLineEdit(str(value))
    widget.setPlaceholderText(placeholder)
    widget.setMaximumWidth(80)
    return widget


def side_by_side(*widgets):
    """Layout with text or widgets from the left"""
    layout = QHBoxLayout()
    for widget in widgets:
        layout.addWidget(QLabel(widget) if isinstance(widget, str)
                         else widget)
    layout.addStretch(1)
    return layout


def choice_list(items, chosen=None):
    """List from which to choose any number; by default, all are chosen"""
    widget = QListWidget()
    widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    widget.addItems(list(items))
    for i, item in enumerate(items):
        widget.item(i).setSelected(chosen is None or item in chosen)
    return widget


def chosen_indices(widget):
    return [i for i in range(widget.count()) if widget.item(i).isSelected()]


class ProcessDialog(QDialog):
    """Base class with a list of positions, a form and a button to run

    Subclasses add to `form`, call `finish`, and implement `_run` to return
    whether it finished. This can raise an error to show to the user.
    """
    title = ''
    needs_images = True

    def __init__(self, parent, experiment, reader):
        super().__init__(parent)
        self.setWindowTitle(self.title)
        if self.needs_images and isinstance(reader, MissingReader):
            raise BadFile('The images of this experiment were not found. Use '
                          '"Find images..." in the Settings tab.')
        self.experiment, self.reader = experiment, reader
        self.positions = choice_list(experiment.positions)
        self.form = QFormLayout(self)
        self.form.addRow('Positions:', self.positions)

    def add_frames(self):
        """Add boxes for the first and last time point"""
        experiment = self.experiment
        if isinstance(self.reader, MissingReader):
            n_frames = max(experiment.load_position(name).n_frames
                           for name in experiment.positions)
        else:
            n_frames = max(self.reader.shape(i).frames
                           for i in range(len(experiment.positions)))
        self.first, self.last = QSpinBox(), QSpinBox()
        frames = experiment.to_process
        for widget, value in zip((self.first, self.last), (
                (frames[0], frames[-1]) if len(frames)
                else (0, n_frames - 1))):
            widget.setRange(1, n_frames)
            widget.setValue(int(value) + 1)
        self.form.addRow('Time points:',
                         side_by_side(self.first, 'to', self.last))

    @property
    def frames(self):
        first, last = self.first.value() - 1, self.last.value() - 1
        if first > last:
            raise BadParam('The first time point must not be after the last')
        return list(range(first, last + 1))

    def finish(self, text='Run'):
        """Add buttons to the end of the form"""
        buttons = QDialogButtonBox()
        self.run_button = buttons.addButton(
            text, QDialogButtonBox.ButtonRole.ActionRole)
        self.run_button.clicked.connect(self.run)
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        self.form.addRow(buttons)

    @property
    def indices(self):
        """Indices of the chosen positions"""
        return chosen_indices(self.positions)

    def _load(self, index):
        return self.experiment.load_position(self.experiment.positions[index])

    def ask(self, title, text):
        """Whether the user wants to continue"""
        return QMessageBox.warning(
            self, title, text + '\n\nContinue?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def run(self):
        """Do what has been chosen, returning whether it finished"""
        try:
            if not self.indices:
                raise BadParam('Choose at least one position')
            finished = self._run()
        except ERRORS as err:
            QMessageBox.critical(self, self.windowTitle(), str(err))
            return False
        if finished:
            self.accept()
        return finished

    def _run(self):
        raise NotImplementedError
