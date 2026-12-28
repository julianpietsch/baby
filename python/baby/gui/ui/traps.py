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
"""Windows for selecting traps and tracking their drift"""
import numpy as np
from qtpy.QtCore import QSize, Qt
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog,
                            QDialogButtonBox, QFormLayout, QHBoxLayout,
                            QLabel, QListWidget, QMessageBox, QSpinBox,
                            QVBoxLayout)

from ...errors import BadParam
from ..images import ImageCache
from ..processing.log import protocol
from ..processing.maintain import (reset_progress, set_frames,
                                   track_all_traps)
from ..processing.traps import (Margins, correlation, find_traps, has_cells,
                                set_traps, snap_to_trap, total_drift,
                                track_traps)
from .dialogs import run_steps
from .preview import ZOOMS, Preview, brighten, largest_zoom

HELP = '''Traps are shown by brighter squares. They were found from their \
similarity to the template.

Left click: add a trap, at the most likely location nearby
Right click (or Ctrl + click): remove the nearest trap

Traps are not found automatically within the red boxes, as these are too \
close to the edge of the image, or will drift out of it. You can still add \
them.'''


class TrapSelector(QDialog):
    """Shows the traps found in an image for the user to correct

    Args:
        parent: The parent window.
        title: Title for the window.
        image: The image, after transformation.
        templates: Images of traps.
        negative: Images that are not traps.
        trap_shape: Number of rows and columns in the image of a trap.
        centres: Centres of any traps already selected. If there are none,
            then traps are detected.
        margins: The `Margins` in which to not detect traps, or None.
    """

    def __init__(self, parent, title, image, templates, negative, trap_shape,
                 centres=(), margins=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.image, self.trap_shape = image, trap_shape
        self.margins = margins
        self.match = correlation(image, templates, negative)
        self.preview = Preview()
        self.canvas = self.preview.canvas
        self.canvas.clicked.connect(self.click)
        self.count = QLabel()
        self.buttons = QDialogButtonBox()
        roles = QDialogButtonBox.ButtonRole
        self.detect_button = self.buttons.addButton(
            'Detect again', roles.ResetRole)
        help_button = self.buttons.addButton('Help (h)', roles.HelpRole)
        self.accept_button = self.buttons.addButton(
            'Accept', roles.AcceptRole)
        self.cancel_button = self.buttons.addButton(
            'Cancel', roles.RejectRole)
        self.detect_button.clicked.connect(self.detect)
        help_button.clicked.connect(self.show_help)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        for widget in self.buttons.buttons():
            widget.setAutoDefault(False)
        bottom = QHBoxLayout()
        bottom.addWidget(self.count)
        bottom.addWidget(self.buttons, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(self.preview, 1)
        layout.addLayout(bottom)

        size = self.screen().availableGeometry().size()
        self.zoom = ZOOMS[largest_zoom(image.shape, (
            size.width() - 80, size.height() - 140))]
        rows, columns = image.shape
        if margins is not None:
            self.canvas.boxes = [
                (0, 0, margins.top + 1, columns),
                (rows - margins.bottom - 1, 0, margins.bottom + 1, columns),
                (0, 0, rows, margins.left + 1),
                (0, columns - margins.right - 1, rows, margins.right + 1)]
        self.centres = np.array(centres, dtype=float).reshape(-1, 2)
        if len(self.centres):
            self.refresh()
        else:
            self.detect()
        # Otherwise, Qt limits the size to two thirds of the screen
        self.resize(self.sizeHint().boundedTo(size - QSize(40, 60)))

    def detect(self):
        """Replace all traps by those most like the template"""
        self.centres = find_traps(self.match, self.trap_shape)
        if self.margins is not None:
            self.centres = self.centres[~self.margins.exclude(
                self.centres, self.image.shape)]
        self.refresh()

    def refresh(self):
        self.canvas.set_image(brighten(self.image, self.centres,
                                       self.trap_shape), self.zoom)
        self.count.setText('{} traps'.format(len(self.centres)))
        self.accept_button.setEnabled(len(self.centres) > 0)

    def click(self, point, right):
        if not right:
            self.centres = np.vstack([self.centres, snap_to_trap(
                self.match, point, self.trap_shape)])
        elif len(self.centres):
            distances = np.hypot(*(self.centres - point).T)
            self.centres = np.delete(self.centres, distances.argmin(), axis=0)
        self.refresh()

    def show_help(self):
        QMessageBox.information(self, 'Select traps', HELP)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_H:
            self.show_help()
        elif event.key() not in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            super().keyPressEvent(event)


class TrapsDialog(QDialog):
    """Options for selecting traps, tracking drift and the time range

    Args:
        parent: The parent window.
        experiment: The `Experiment`.
        reader: From :py:func:`open_images`.
    """

    def __init__(self, parent, experiment, reader):
        super().__init__(parent)
        self.setWindowTitle('Select and track traps')
        self.experiment, self.reader = experiment, reader
        self.positions = QListWidget()
        self.positions.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        self.positions.addItems(experiment.positions)
        self.positions.selectAll()
        self.channel = QComboBox()
        self.channel.addItems(experiment.channels)
        self.channel.setCurrentIndex(
            -1 if experiment.trap_channel is None
            else experiment.trap_channel)
        n_frames = max(reader.shape(i).frames
                       for i in range(len(experiment.positions)))
        self.first, self.last = QSpinBox(), QSpinBox()
        frames = experiment.to_process
        for widget, value in zip((self.first, self.last), (
                (frames[0], frames[-1]) if len(frames)
                else (0, n_frames - 1))):
            widget.setRange(1, n_frames)
            widget.setValue(int(value) + 1)
        times = QHBoxLayout()
        times.addWidget(self.first)
        times.addWidget(QLabel('to'))
        times.addWidget(self.last)
        times.addStretch(1)

        self.select = QCheckBox('Select traps at the first time point')
        self.edges = QCheckBox('Do not detect traps near the edges')
        self.lost = QCheckBox('Nor those that will drift out of the image, '
                              'as judged\nfrom the first of these positions')
        self.track = QCheckBox('Track drift')
        self.keep = QCheckBox('Only time points not yet tracked')
        self.select.setChecked(experiment.has_traps)
        self.edges.setChecked(True)
        self.track.setChecked(True)
        self.select.toggled.connect(self._update)
        self.track.toggled.connect(self._update)
        self.edges.toggled.connect(self._update)
        buttons = QDialogButtonBox()
        self.run_button = buttons.addButton(
            'Run', QDialogButtonBox.ButtonRole.ActionRole)
        self.run_button.clicked.connect(self.run)
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        form = QFormLayout(self)
        form.addRow('Positions:', self.positions)
        form.addRow('Channel:', self.channel)
        form.addRow('Time points:', times)
        form.addRow(self.select)
        form.addRow('', self.edges)
        form.addRow('', self.lost)
        form.addRow(self.track)
        form.addRow('', self.keep)
        form.addRow(buttons)
        self._update()
        self.resize(420, 480)

    def _update(self):
        traps = self.experiment.has_traps
        self.select.setEnabled(traps)
        self.track.setEnabled(traps)
        self.edges.setEnabled(self.select.isChecked())
        self.lost.setEnabled(self.select.isChecked()
                             and self.edges.isChecked())
        # Those of any other frames are lost when selecting traps
        self.keep.setEnabled(self.track.isChecked()
                             and not self.select.isChecked())

    @property
    def indices(self):
        """Indices of the chosen positions"""
        return [i for i in range(self.positions.count())
                if self.positions.item(i).isSelected()]

    def _load(self, index):
        return self.experiment.load_position(self.experiment.positions[index])

    def _confirm(self, names):
        """Check before any cells are lost"""
        return QMessageBox.warning(
            self, 'Remove cells?',
            'This will permanently remove all cells from: {}.\n\n'
            'Continue?'.format(', '.join(names)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def run(self):
        """Do everything that is ticked, returning whether it finished"""
        try:
            finished = self._run()
        except (OSError, BadParam, KeyError, ValueError) as err:
            QMessageBox.critical(self, self.windowTitle(), str(err))
            return False
        if finished:
            self.accept()
        return finished

    def _run(self):
        experiment, indices = self.experiment, self.indices
        if not indices:
            raise BadParam('Choose at least one position')
        first, last = self.first.value() - 1, self.last.value() - 1
        if first > last:
            raise BadParam('The first time point must not be after the last')
        if (not np.array_equal(experiment.to_process,
                               np.arange(first, last + 1))
                and not run_steps(self, 'Setting time points...',
                                  set_frames(experiment, first, last),
                                  len(experiment.positions))):
            return False
        if not experiment.has_traps:
            return True

        if self.channel.currentIndex() < 0:
            raise BadParam('Choose the channel in which to find traps')
        if self.channel.currentIndex() != experiment.trap_channel:
            experiment.trap_channel = self.channel.currentIndex()
            experiment.save()
        if self.select.isChecked() and not self.select_traps(indices):
            return False
        if not self.track.isChecked():
            return True
        keep = self.keep.isEnabled() and self.keep.isChecked()
        segmented = [] if keep else [
            position.name for position in map(self._load, indices)
            if has_cells(position)]
        if segmented and not self._confirm(segmented):
            return False
        n_steps = sum(len(self._load(i).to_process) for i in indices)
        return run_steps(self, 'Tracking traps...', track_all_traps(
            experiment, self.reader, indices, keep), n_steps)

    def select_traps(self, indices):
        """Show each position, returning False if cancelled"""
        experiment = self.experiment
        if not experiment.trap_templates:
            raise BadParam('This experiment has no template for traps')
        cache = ImageCache(experiment, self.reader)
        channel = experiment.channels[experiment.trap_channel]
        steps = self._selection(indices, cache, channel)
        try:
            for finished in steps:
                if not finished:
                    return False
        finally:
            steps.close()  # so that this is logged if cancelled
        return True

    def _selection(self, indices, cache, channel):
        experiment, margins = self.experiment, None
        with protocol(experiment, 'selecting traps') as log:
            for n, index in enumerate(indices):
                position = self._load(index)
                if not len(position.to_process):
                    continue
                log.position(index, position.name)
                if margins is None and self.edges.isChecked():
                    margins = Margins.around(position.trap_shape)
                frame = int(position.to_process[0])
                before = position.centres[frame]
                before = before[np.isfinite(before).all(axis=1)]
                selector = TrapSelector(
                    self, '{} ({} of {})'.format(
                        position.name, n + 1, len(indices)),
                    cache.image(position, channel, frame),
                    experiment.trap_templates,
                    experiment.negative_trap_templates, position.trap_shape,
                    before, margins)
                accepted = selector.exec() == QDialog.DialogCode.Accepted
                centres = selector.centres
                selector.deleteLater()
                if not accepted:
                    yield False
                changed = not np.array_equal(
                    position.centres[frame], centres)
                if changed:
                    if has_cells(position) and not self._confirm(
                            [position.name]):
                        yield False
                    set_traps(position, frame, centres)
                log.message('Selected {} traps'.format(len(centres)))
                if (n == 0 and margins is not None
                        and self.lost.isChecked()):
                    margins = self._exclude_lost(position, cache, channel,
                                                 frame, before)
                    if margins is None:
                        yield False
                    changed = changed or len(position.traps) < len(centres)
                if changed:
                    experiment.save_position(position)
                    experiment.traps_tracked[index] = False
                    reset_progress(experiment, index)
                    experiment.save()
                yield True

    def _exclude_lost(self, position, cache, channel, frame, before):
        """Remove any traps that drift out of the image

        Returns:
            The `Margins` to use for other positions, or None if cancelled.
        """
        copy = self._load(self.experiment.positions.index(position.name))
        set_traps(copy, frame, position.centres[frame])
        if not run_steps(
                self, 'Tracking the first position...', track_traps(
                    copy, lambda frame: cache.image(copy, channel, frame)),
                len(copy.to_process)):
            return None
        margins = Margins.around(position.trap_shape, total_drift(copy))
        centres = copy.centres[frame]
        # Those that were selected on an earlier occasion are kept
        old = {tuple(centre) for centre in before.tolist()}
        lost = margins.exclude(centres, position.image_shape) & [
            tuple(centre) not in old for centre in centres.tolist()]
        if lost.all():
            QMessageBox.warning(self, 'Select traps', 'All traps would drift '
                                'out of the image, so none were removed.')
        elif lost.any():
            set_traps(position, frame, centres[~lost])
        return margins
