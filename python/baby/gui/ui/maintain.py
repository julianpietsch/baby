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
"""Changes to an existing experiment that are only occasionally needed"""
from pathlib import Path

from qtpy.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog,
                            QFormLayout, QHBoxLayout, QLabel, QMessageBox,
                            QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from ...errors import BadFile, BadParam
from ..images.readers import read_image
from ..processing import maintain
from .dialogs import choose_items
from .locate import choose_images
from .progress import run_steps
from .widgets import button, fill

ERRORS = (OSError, BadFile, BadParam, KeyError, ValueError)


def _spin(low, high, value):
    widget = QSpinBox()
    widget.setRange(low, high)
    widget.setValue(int(value))
    return widget


def ask(parent, title, rows):
    """Show a form with OK and Cancel

    Args:
        parent: The parent window.
        title: Title of the window.
        rows: Tuples of the label and widget for each row, or just a widget.

    Returns:
        The parent of the widgets, which must be kept while they are in use,
        or None if cancelled.
    """
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                               | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    contents, area = QWidget(), QScrollArea()
    form = QFormLayout(contents)
    for row in rows:
        form.addRow(*row)
    area.setWidget(contents)
    area.setWidgetResizable(True)
    layout = QVBoxLayout(dialog)
    layout.addWidget(area)
    layout.addWidget(buttons)
    size = contents.sizeHint()
    dialog.resize(min(size.width() + 60, 700), min(size.height() + 80, 600))
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    area.takeWidget()
    dialog.deleteLater()
    return contents if accepted else None


class MaintenanceButtons(QWidget):
    """Buttons for an `ExperimentWindow`"""

    def __init__(self, window):
        super().__init__(window)
        self.window_ = window
        actions = (('Time points...', self.set_frames),
                   ('Channel offsets...', self.set_offsets),
                   ('Flat field...', self.set_flat_field),
                   ('Find images...', self.relocate),
                   ('Clear segmentation...', self.clear),
                   ('Copy experiment...', self.copy))
        self.buttons = {}
        for text, action in actions:
            self.buttons[text] = widget = button(text)
            widget.setFixedHeight(30)
            widget.clicked.connect(lambda _, text=text, action=action:
                                   self._start(text, action))
        fill(QVBoxLayout(self), self.buttons.values())

    @property
    def experiment(self):
        return self.window_.experiment

    def _start(self, title, action):
        if not self.window_.close_curation():
            return
        try:
            if action(title.rstrip('.')):
                self.window_.reload()
        except ERRORS as err:
            QMessageBox.critical(self.window_, title, str(err))

    def _run(self, title, steps):
        run_steps(self.window_, title, steps, len(self.experiment.positions))
        return True

    def _confirm(self, title, text):
        return QMessageBox.warning(
            self.window_, title, text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def set_frames(self, title):
        reader, n = self.window_.reader, len(self.experiment.positions)
        n_frames = max(reader.shape(i).frames for i in range(n))
        frames = self.experiment.to_process
        frames = frames if len(frames) else [0, n_frames - 1]
        first = _spin(1, n_frames, frames[0] + 1)
        last = _spin(1, n_frames, frames[-1] + 1)
        discard = QCheckBox('Permanently remove cells from all others')
        keep = ask(self.window_, title, [
            ('First to process:', first), ('Last to process:', last),
            ('', discard)])
        if keep is None or discard.isChecked() and not self._confirm(
                title, 'Remove cells at all other time points? '
                'This cannot be undone.'):
            return False
        return self._run(title, maintain.set_frames(
            self.experiment, first.value() - 1, last.value() - 1,
            discard.isChecked()))

    def set_offsets(self, title):
        experiment = self.experiment
        present = experiment.transform.offsets
        rows, widgets = [], []
        for i, name in enumerate(experiment.channels):
            offset = present[i] if i < len(present) else (0, 0)
            pair = [_spin(-9999, 9999, n) for n in offset]
            both = QWidget()
            layout = QHBoxLayout(both)
            layout.setContentsMargins(0, 0, 0, 0)
            for text, widget in zip(('up', 'left'), pair):
                layout.addWidget(QLabel(text))
                layout.addWidget(widget)
            rows.append((name, both))
            widgets.append(pair)
        keep = ask(self.window_, title, [
            (QLabel('Number of pixels to move each channel:'),)] + rows)
        if keep is None:
            return False
        return self._run(title, maintain.set_offsets(
            experiment, [[w.value() for w in pair] for pair in widgets]))

    def set_flat_field(self, title):
        experiment = self.experiment
        chosen = choose_items(self.window_, 'Channel to correct',
                              experiment.channels)
        if chosen is None:
            return False
        index, image = experiment.channels.index(chosen[0]), None
        if index in experiment.transform.flat_fields and self._confirm(
                title, 'Remove the present correction for {}? Choose No to '
                'replace it instead.'.format(chosen[0])):
            return self._run(title, maintain.set_flat_field(
                experiment, chosen[0], None))
        path, _ = QFileDialog.getOpenFileName(
            self.window_, 'Image by which to multiply this channel',
            str(Path.home()), 'Images (*.tif *.tiff *.png)')
        if not path:
            return False
        image = read_image(path)
        shape = tuple(self.window_.reader.shape(0)[-2:])
        if image.shape != shape:
            raise BadParam('The image must have {} rows and {} columns, as '
                           'for images before flipping and rotation'.format(
                               *shape))
        return self._run(title, maintain.set_flat_field(
            experiment, chosen[0], image))

    def relocate(self, title):
        reader = choose_images(self.window_, self.experiment)
        if reader is None:
            return False
        self.window_.reader.close()
        self.window_.reader = reader
        self.window_.show_files()
        return True

    def clear(self, title):
        experiment = self.experiment
        chosen = choose_items(self.window_, 'Positions to clear',
                              experiment.positions, experiment.positions,
                              several=True)
        if chosen is None or not self._confirm(
                title, 'Remove all cells from {}? This cannot be '
                'undone.'.format(', '.join(chosen))):
            return False
        return self._run(title, maintain.clear_segmentation(
            experiment, [experiment.positions.index(name)
                         for name in chosen]))

    def copy(self, title):
        folder = QFileDialog.getExistingDirectory(
            self.window_, 'Folder for the copy',
            str(self.experiment.folder.parent))
        if folder:
            maintain.copy_experiment(self.experiment, folder)
            self.window_.statusBar().showMessage(
                'Copied to {}'.format(folder))
        return False
