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
"""Window to create an experiment, then to process it"""
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
from qtpy.QtCore import QSignalBlocker, QSize, Qt
from qtpy.QtWidgets import (QAbstractItemView, QApplication, QComboBox,
                            QDialog, QDialogButtonBox, QFileDialog,
                            QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                            QLineEdit, QMainWindow, QMessageBox,
                            QSizePolicy, QSlider, QTableWidget,
                            QTableWidgetItem, QTabWidget, QVBoxLayout,
                            QWidget)

from ...errors import BadFile, BadParam, MissingDependency
from ..images import ImageCache, transform_image
from ..images.readers import TEMPLATES
from ..model import Transform
from ..processing.create import (create_experiment, find_date, open_files,
                                 open_folder)
from .curation import CurationWindow
from .extract import CompileDialog, ExportDialog, ExtractDialog, SelectDialog
from .images import SLIDER
from .locate import find_images
from .maintain import MaintenanceButtons
from .preview import ZOOM_NAMES, ZOOMS, Canvas, Preview, brighten, largest_zoom
from .segment import RetrackDialog, SegmentDialog
from .traps import TrapsDialog
from .widgets import STYLE, bold, button, checkbox, fill, item_list, menu, row

WIDTH = 300  # of the controls
ERRORS = (OSError, BadFile, BadParam, KeyError, IndexError, ValueError,
          MissingDependency)
ROTATIONS = (0, 90, 180, 270)
TEMPLATE_HELP = '''Describes the path to each image relative to the folder, \
without its extension:

<pos>, <channel>    name of the position or channel
<p>, <c>, <t>, <z>    number of the position, channel, time point or z section
*    anything'''


class FolderDialog(QDialog):
    """Asks how to interpret the names of images within a folder"""

    def __init__(self, parent, folder):
        super().__init__(parent)
        self.setWindowTitle('Add folder...')
        self.folder = folder
        self.template = QComboBox()
        self.template.setEditable(True)
        self.template.addItems(TEMPLATES.values())
        self.ext = QLineEdit('png, tif, tiff, jpg')
        self.opened = None
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form = QFormLayout(self)
        form.addRow('Folder:', QLabel(folder))
        form.addRow('File names:', self.template)
        form.addRow('', QLabel(TEMPLATE_HELP))
        form.addRow('Extensions:', self.ext)
        form.addRow(buttons)

    def accept(self):
        try:
            # The named templates are not customised, so * is not replaced
            names = {text: name for name, text in TEMPLATES.items()}
            template = self.template.currentText().strip()
            self.opened = open_folder(
                self.folder, template=names.get(template, template),
                ext=self.ext.text().replace(',', ' ').split())
        except ERRORS as err:
            QMessageBox.critical(self, self.windowTitle(), str(err))
            return
        super().accept()


def _table(*columns):
    """A table for which titles ending with * are of columns to edit"""
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels([name.rstrip('*') for name in columns])
    table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.Stretch)
    table.horizontalHeader().setFixedHeight(18)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(18)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setMinimumHeight(60)
    return table


def _set_rows(table, rows, editable=()):
    """Fill a table, only allowing changes to the given columns"""
    with QSignalBlocker(table):
        table.setRowCount(len(rows))
        for i, values in enumerate(rows):
            for j, value in enumerate(values):
                item = QTableWidgetItem(value)
                if j not in editable:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                table.setItem(i, j, item)


def _labels(table, column):
    """Text entered in a column, by row"""
    found = {i: table.item(i, column).text().strip()
             for i in range(table.rowCount())}
    return {i: text for i, text in found.items() if text}


def _set_items(widget, items, index=0):
    with QSignalBlocker(widget):
        widget.clear()
        widget.addItems(items or ['None'])
        widget.setCurrentIndex(index)
        widget.setEnabled(bool(items))


class ExperimentWindow(QMainWindow):
    """Creates an experiment or, if given one, processes it

    Once an experiment has been created, the window is then for that
    experiment. Its images are shown after transformation, with any traps.

    Args:
        experiment: An existing `Experiment`.
        reader: As from :py:func:`open_images` for this experiment.
    """

    def __init__(self, experiment=None, reader=None, parent=None):
        super().__init__(parent)
        self.experiment = None
        self.curation = None
        self.files, self.source, self.reader = [], None, None
        self.n_series = 0  # positions before any stacking
        self.folder = None  # in which to save
        self.position = self.raw = None
        self.template = self.trap_channel = self._drawn = None
        self.groups = {}  # position indices by name

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(STYLE.replace('65px', '55px'))
        self.tabs.setFixedWidth(WIDTH)
        for name, items in (('Files', self._files_tab()),
                            ('Traps', self._traps_tab()),
                            ('Metadata', self._metadata_tab()),
                            ('Settings', self._settings_tab()),
                            ('Process', self._process_tab())):
            page = QWidget()
            fill(QVBoxLayout(page), items)
            page.layout().setContentsMargins(3, 3, 3, 3)
            if name in ('Settings', 'Process'):
                page.layout().addStretch(1)
            self.tabs.addTab(page, name)
        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setFixedHeight(SLIDER)
        self.time_slider.setEnabled(False)
        self.preview = Preview([(QLabel('t'), self.time_slider)])
        self.canvas = self.preview.canvas
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(3)
        layout.addWidget(self.tabs)
        layout.addWidget(self.preview, 1)
        self.setCentralWidget(central)
        self._connect()
        if experiment is None:
            self.setWindowTitle('Create new experiment...')
            self._update_position()
            self._enable()
        else:
            self._use_experiment(experiment, reader)

    # Controls

    def _files_tab(self):
        self.folder_label = QLabel('<none>')
        self.folder_label.setWordWrap(True)
        self.folder_label.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        QSizePolicy.Policy.Preferred)
        self.change_folder = button('Change...')
        self.change_folder.setFixedWidth(60)
        folder = row((self.folder_label, 1), self.change_folder, height=None)
        folder.setFixedHeight(30)
        self.add_file = button('Add file...')
        self.add_folder = button('Add folder...')
        self.remove_file = button('Remove')
        self.file_list = item_list()
        self.stacking = checkbox('Stacking axis:')
        self.axis = menu('TZC')
        self.per_stack = menu(['Position-wise'])
        self.flip = checkbox('Flip image?')
        self.flip.setFixedHeight(20)
        self.rotation = menu(['None', '90', '180', '270'])
        self.position_menu = menu(())
        self.channel = menu(())
        self.section = menu(())
        self.time = menu(())
        self.zoom = menu(ZOOM_NAMES)
        self.zoom.setCurrentIndex(ZOOMS.index(1))
        items = [bold('Folder to save results to:'), folder,
                 row((self.add_file, 1), (self.add_folder, 1),
                     (self.remove_file, 1), height=30),
                 (self.file_list, 1),
                 row((self.stacking, 3), (self.axis, 1), (self.per_stack, 3),
                     height=22),
                 self.flip]
        for text, widget in (
                ('Rotation:', self.rotation),
                ('Position:', self.position_menu), ('Channel:', self.channel),
                ('Z section:', self.section), ('Time point:', self.time),
                ('Zoom:', self.zoom)):
            label = bold(text)
            label.setFixedHeight(15)
            widget.setFixedHeight(20)
            items += [label, widget]
        return items

    def _traps_tab(self):
        self.use_traps = checkbox('Use traps?')
        self.draw_trap = button('Draw trap...')
        self.draw_done = button('...done')
        self.template_view = Canvas()
        self.template_view.setFixedSize(1, 1)
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.addWidget(self.template_view, 0, Qt.AlignmentFlag.AlignCenter)
        return [self.use_traps,
                row((self.draw_trap, 1), (self.draw_done, 1), height=30),
                (holder, 1)]

    def _metadata_tab(self):
        self.date, self.interval = QLineEdit(), QLineEdit()
        self.pixel_size = QLineEdit()
        self.date.setPlaceholderText('yyyy-MM-dd')
        self.interval.setPlaceholderText('minutes')
        self.pixel_size.setPlaceholderText('micrometres')
        self.channel_table = _table('Channel ID', 'Label*')
        self.position_table = _table('Position', 'ID', 'Label*')
        self.group_table = _table('Group*', 'Positions')
        self.add_group = button('Add')
        self.remove_group = button('Remove')
        return [*(row((bold(text), 1), (widget, 2), height=20)
                  for text, widget in (
                      ('Date', self.date), ('Time interval', self.interval),
                      ('Pixel size', self.pixel_size))),
                (self.channel_table, 1), (self.position_table, 1),
                (self.group_table, 1),
                row((self.add_group, 1), (self.remove_group, 1), height=30)]

    def _settings_tab(self):
        self.maintenance = MaintenanceButtons(self)
        return [self.maintenance]

    def _process_tab(self):
        self.create_button = button('Create...')
        self.traps_button = button('Traps...')
        self.segment_button = button('Segment...')
        self.retrack_button = button('Retrack...')
        self.curate_button = button('Curate...')
        self.select_button = button('Select...')
        self.extract_button = button('Extract...')
        self.compile_button = button('Compile...')
        self.export_button = button('Export...')
        buttons = [self.create_button, self.traps_button,
                   self.segment_button, self.retrack_button,
                   self.curate_button, self.select_button,
                   self.extract_button, self.compile_button,
                   self.export_button]
        for widget in buttons:
            widget.setFixedHeight(45)
        return buttons

    def _connect(self):
        self.change_folder.clicked.connect(self.choose_folder)
        self.add_file.clicked.connect(self.choose_files)
        self.add_folder.clicked.connect(self.choose_image_folder)
        self.remove_file.clicked.connect(self.remove)
        self.stacking.toggled.connect(self._stack)
        self.axis.currentIndexChanged.connect(self._stack)
        self.per_stack.currentIndexChanged.connect(self._stack)
        self.flip.toggled.connect(self._reorient)
        self.rotation.currentIndexChanged.connect(self._reorient)
        self.position_menu.currentIndexChanged.connect(self._update_position)
        self.channel.currentIndexChanged.connect(self._load_image)
        self.section.currentIndexChanged.connect(self._load_image)
        self.time.currentIndexChanged.connect(self.time_slider.setValue)
        self.time_slider.valueChanged.connect(self._change_time)
        self.zoom.currentIndexChanged.connect(self._change_zoom)

        self.use_traps.toggled.connect(self._toggle_traps)
        self.draw_trap.clicked.connect(self.start_drawing)
        self.draw_done.clicked.connect(self.finish_drawing)
        self.canvas.dragged.connect(self._draw)
        self.date.editingFinished.connect(self._check_date)
        self.add_group.clicked.connect(self._add_group)
        self.remove_group.clicked.connect(self._remove_group)
        self.group_table.itemChanged.connect(self._rename_group)

        self.create_button.clicked.connect(self.create)
        for widget, kind in ((self.traps_button, TrapsDialog),
                             (self.segment_button, SegmentDialog),
                             (self.retrack_button, RetrackDialog),
                             (self.select_button, SelectDialog),
                             (self.extract_button, ExtractDialog),
                             (self.compile_button, CompileDialog),
                             (self.export_button, ExportDialog)):
            widget.clicked.connect(partial(self.process, kind))
        self.curate_button.clicked.connect(self.curate)

    def _enable(self):
        """Update which controls can be used"""
        new, has_images = self.experiment is None, self.reader is not None
        for widget in (self.change_folder, self.add_file, self.add_folder,
                       self.create_button, self.date, self.interval,
                       self.pixel_size):
            widget.setEnabled(new)
        is_folder = has_images and self.source.get('type') == 'fileseries'
        self.remove_file.setEnabled(new and has_images)
        self.stacking.setEnabled(new and has_images and not is_folder)
        for widget in (self.axis, self.per_stack):
            widget.setEnabled(new and self.stacking.isChecked())
        for widget in (self.flip, self.rotation, self.use_traps):
            widget.setEnabled(new and has_images)
        drawing = self.canvas.cursor().shape() == Qt.CursorShape.CrossCursor
        self.draw_trap.setEnabled(new and has_images and not drawing
                                  and self.use_traps.isChecked())
        self.draw_done.setEnabled(drawing)
        for widget in (self.traps_button, self.segment_button,
                       self.retrack_button, self.curate_button,
                       self.select_button, self.extract_button,
                       self.compile_button, self.export_button,
                       self.maintenance):
            widget.setEnabled(not new)

    def _error(self, title, err):
        QMessageBox.critical(self, title, str(err))

    # Files

    def set_folder(self, folder):
        self.folder = Path(folder)
        self.folder_label.setText(str(folder))
        self.folder_label.setToolTip(str(folder))

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, 'Folder to save results to',
            str(self.folder or Path.cwd()))
        if folder:
            self.set_folder(folder)

    def _start_folder(self):
        return str(Path(self.files[-1]).parent if self.files else Path.cwd())

    def choose_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, 'Select image file(s)...', self._start_folder())
        if files:
            self.add_files(files)

    def add_files(self, files):
        """Add to the list, unless they cannot be opened"""
        if self.source and self.source['type'] == 'fileseries':
            self._error('Add file...',
                        'Remove the folder before adding any files')
            return
        self._open(self.files + [str(path) for path in files])

    def choose_image_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, 'Select a folder with a file for each image...',
            self._start_folder())
        if not folder:
            return
        if self.files:
            self._error('Add folder...',
                        'Remove the present images before adding a folder')
            return
        dialog = FolderDialog(self, folder)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._set_images([folder], *dialog.opened)
        dialog.deleteLater()

    def remove(self):
        index = max(self.file_list.currentRow(), 0)
        files = self.files[:index] + self.files[index + 1:]
        if files:
            self._open(files)
            self.file_list.setCurrentRow(max(index - 1, 0))
        else:
            self._set_images([], None, None)

    def _open(self, files):
        """Open files using the present options for stacking"""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        reader = None
        try:
            reader, source = open_files(files)
            n_series = len(reader.positions)
            stacking = self.stacking.isChecked()
            if stacking:
                reader.close()
                options = [n for n in range(2, n_series + 1)
                           if n_series % n == 0] if len(files) == 1 else []
                chosen = self.per_stack.currentText().split()[0]
                per_stack = int(chosen) if chosen.isdigit() else None
                if per_stack not in options:
                    per_stack = None
                reader, source = open_files(files, self.axis.currentText(),
                                            per_stack)
                _set_items(self.per_stack, ['Position-wise'] + [
                    '{} in stack'.format(n) for n in options],
                    options.index(per_stack) + 1 if per_stack else 0)
            self._set_images(files, reader, source)
        except ERRORS as err:
            QApplication.restoreOverrideCursor()
            self._error('Open images', err)
            return False
        QApplication.restoreOverrideCursor()
        return True

    def _stack(self):
        if self.files and not self._open(self.files):
            with QSignalBlocker(self.stacking):
                self.stacking.setChecked(False)
            self._open(self.files)
        self._enable()

    def _set_images(self, files, reader, source):
        """Change to a different source of images"""
        if self.reader is not None:
            self.reader.close()
        if self.stacking.isChecked() and (
                source is None or source['type'] == 'fileseries'):
            with QSignalBlocker(self.stacking):
                self.stacking.setChecked(False)
        first = self.reader is None
        self.files, self.reader, self.source = list(files), reader, source
        self.file_list.clear()
        self.file_list.addItems(self.files)
        self.file_list.setCurrentRow(len(files) - 1)
        positions = list(reader.positions) if reader else []
        index = self.position_menu.currentIndex()
        _set_items(self.position_menu, positions,
                   index if 0 <= index < len(positions) else 0)
        self._set_metadata(first)
        self._update_position()
        self._enable()

    def _set_metadata(self, first):
        reader = self.reader
        positions = reader.positions if reader else []
        channels = sorted({name for i in range(len(positions))
                           for name in reader.channels(i)})
        # Keep labels that still apply
        labels = {(table, table.item(i, column - 1).text(), i
                   if table is self.position_table else None): text
                  for table, column in ((self.channel_table, 1),
                                        (self.position_table, 2))
                  for i, text in _labels(table, column).items()}
        _set_rows(self.channel_table, [
            (name, labels.get((self.channel_table, name, None), ''))
            for name in channels], [1])
        _set_rows(self.position_table, [
            (name if self.source['type'] == 'fileseries'
             else 'pos{:03d}'.format(i + 1), name,
             labels.get((self.position_table, name, i), ''))
            for i, name in enumerate(positions)], [2])
        if any(i >= len(positions) for group in self.groups.values()
               for i in group):
            self.groups.clear()
        self._show_groups()
        if reader is None:
            return
        if reader.pixel_size or first:
            self.pixel_size.setText(
                '{:.6g}'.format(reader.pixel_size) if reader.pixel_size
                else '')
        times = reader.times(0)
        interval = np.nanmean(np.diff(times)) if (
            np.isfinite(times).sum() > 1) else np.nan
        self.interval.setPlaceholderText(
            '{:.4g} minutes, from images'.format(interval)
            if np.isfinite(interval) else 'minutes')
        if not self.date.text().strip():
            self.date.setText(find_date(self.files[0]) or '')

    # Display

    @property
    def orientation(self):
        return Transform(flipud=self.flip.isChecked(),
                         rotation=ROTATIONS[self.rotation.currentIndex()])

    def _update_position(self):
        """Update the choices available for the current position"""
        if self.reader is None:
            for widget in (self.channel, self.section, self.time):
                _set_items(widget, [])
            self.time_slider.setEnabled(False)
            self.raw = None
            self._show()
            return
        index = max(self.position_menu.currentIndex(), 0)
        shape = self.reader.shape(index)
        if self.experiment is None:
            channels, n_z = self.reader.channels(index), shape.z
        else:
            channels, n_z = self.experiment.channels, 0
            self.position = self.experiment.load_position(
                self.experiment.positions[index])
        # Use the same channel as before or the most likely to show traps
        choices = [i for i, name in enumerate(channels)
                   if name == self.channel.currentText()]
        choices = choices if len(choices) == 1 else [
            i for i, name in enumerate(channels) if any(
                word in name.lower() for word in ('field', 'phase', 'dic',
                                                  'tl'))]
        _set_items(self.channel, channels, choices[0] if choices else 0)
        section = self.section.currentIndex()
        _set_items(self.section, [str(i + 1) for i in range(n_z)],
                   section if section < n_z else 0)
        with QSignalBlocker(self.time_slider):
            self.time_slider.setRange(0, shape.frames - 1)
            self.time_slider.setValue(0)
            self.time_slider.setEnabled(shape.frames > 1)
        _set_items(self.time, [str(i + 1) for i in range(shape.frames)])
        self._load_image(fit=True)

    def _change_time(self, value):
        with QSignalBlocker(self.time):
            self.time.setCurrentIndex(value)
        self._load_image()

    def _load_image(self, *_, fit=False):
        """Read the image for the current options"""
        index, frame = (max(widget.currentIndex(), 0) for widget
                        in (self.position_menu, self.time))
        try:
            if self.experiment is None:
                raw = self.reader.plane(
                    index, max(self.channel.currentIndex(), 0), frame,
                    max(self.section.currentIndex(), 0))
                if raw is None:
                    raw = np.zeros(self.reader.shape(index)[-2:], 'uint16')
                if raw.ndim != 2:
                    raise BadFile('colour images are not supported')
            else:
                raw = self.cache.whole(self.position,
                                       self.channel.currentText(), frame)
        except ERRORS as err:
            self.statusBar().showMessage(
                'Cannot load image: {}'.format(err))
            raw = np.zeros((512, 512))
        else:
            self.statusBar().clearMessage()
        self.raw = raw
        self._show(fit)

    def _reorient(self):
        self._stop_drawing()
        if self.template is not None:
            # This no longer matches the orientation of images
            self._set_template(None)
            self.statusBar().showMessage(
                'The orientation has changed, so draw the trap again')
        self._show(fit=True)

    @property
    def image(self):
        """The displayed image, before scaling"""
        if self.experiment is not None or self.raw is None:
            return self.raw
        return transform_image(self.raw[..., None], self.orientation)[..., 0]

    def _available(self):
        """Width and height available for the image"""
        size = self.screen().availableGeometry().size()
        return size.width() - WIDTH - 32, size.height() - 99

    def _show(self, fit=False):
        image = self.image
        if image is None:
            self.canvas.image = None
            self.canvas.setFixedSize(self.canvas.sizeHint())
            self.canvas.update()
            self._resize()
            return
        if self.experiment is not None and self.position.has_traps:
            image = brighten(image, self.position.centres[
                max(self.time.currentIndex(), 0)], self.position.trap_shape)
        if fit:
            best = largest_zoom(image.shape, self._available())
            if best < self.zoom.currentIndex():
                with QSignalBlocker(self.zoom):
                    self.zoom.setCurrentIndex(best)
        size = self.canvas.size()
        self.canvas.set_image(image, ZOOMS[self.zoom.currentIndex()])
        if self.canvas.size() != size:
            self._resize()

    def _change_zoom(self):
        self._show()

    def _resize(self):
        """Fit the window to the image if there is space on the screen"""
        if self.isMaximized() or self.isFullScreen():
            return
        wanted, (width, height) = self.preview.sizeHint(), self._available()
        self.resize(QSize(
            min(wanted.width(), width + 23) + WIDTH + 9,
            max(min(wanted.height(), height + 46), 500) + 6
            + self.statusBar().sizeHint().height()))

    # Traps

    def _toggle_traps(self, checked):
        if not checked:
            self._stop_drawing()
            self._set_template(None)
        self._enable()

    def _set_template(self, template):
        self.template = template
        if template is None:
            self.trap_channel = None
            self.template_view.image = None
            self.template_view.setFixedSize(1, 1)
        else:
            zoom = min((WIDTH - 40) / n for n in template.shape)
            self.template_view.set_image(template, zoom)

    def start_drawing(self):
        """Allow a rectangle to be drawn on the image"""
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        self.statusBar().showMessage(
            'Drag a rectangle around a trap, repeating if necessary')
        self._enable()

    def _draw(self, start, end):
        if self.canvas.cursor().shape() != Qt.CursorShape.CrossCursor:
            return
        image = self.image
        box = []
        for a, b, size in zip(start, end, image.shape):
            low, high = np.clip(sorted((a + .5, b + .5)), 0, size)
            # Always odd, so that there is a central pixel
            length = min(2 * int((high - low) // 2) + 1, size - 1 + size % 2)
            box += [min(int(low), size - length), length]
        row, height, column, width = box
        self.canvas.selection = row, column, height, width
        self.canvas.update()
        if height < 5 or width < 5:
            return
        self._set_template(image[row:row + height, column:column + width])
        n_z = self.reader.shape(max(self.position_menu.currentIndex(), 0)).z
        self.trap_channel = (self.channel.currentText(),
                             self.section.currentIndex() if n_z > 1 else 0)

    def finish_drawing(self):
        self._stop_drawing()
        if self.template is None:
            self.statusBar().showMessage('No trap has been drawn')

    def _stop_drawing(self):
        self.canvas.unsetCursor()
        self.canvas.selection = None
        self.canvas.update()
        self.statusBar().clearMessage()
        self._enable()

    # Metadata

    def _check_date(self):
        text = self.date.text().strip()
        try:
            if text:
                self.date.setText('{:%Y-%m-%d}'.format(
                    datetime.strptime(text, '%Y-%m-%d')))
        except ValueError:
            self.statusBar().showMessage(
                'Date should be specified as "yyyy-MM-dd"')

    def _show_groups(self):
        names = [self.position_table.item(i, 2).text().strip()
                 or self.position_table.item(i, 0).text()
                 for i in range(self.position_table.rowCount())]
        _set_rows(self.group_table, [
            (group, ', '.join(names[i] for i in indices))
            for group, indices in self.groups.items()], [0])

    def _save_groups(self):
        self._show_groups()
        if self.experiment is not None:
            self.experiment.groups = dict(self.groups)
            try:
                self.experiment.save()
            except OSError as err:
                self._error('Groups', err)

    def _add_group(self):
        """Make a group from the positions selected in the table"""
        rows = sorted({index.row() for index
                       in self.position_table.selectedIndexes()})
        if not rows:
            self.statusBar().showMessage(
                'First select the positions for the group')
            return
        n = len(self.groups) + 1
        while 'group{}'.format(n) in self.groups:
            n += 1
        self.groups['group{}'.format(n)] = rows
        self._save_groups()

    def _remove_group(self):
        index = self.group_table.currentRow()
        if index >= 0:
            del self.groups[list(self.groups)[index]]
            self._save_groups()

    def _rename_group(self, item):
        names = list(self.groups)
        name = item.text().strip()
        if name and name not in names:
            names[item.row()] = name
            self.groups = dict(zip(names, self.groups.values()))
            self._save_groups()
        else:
            self._show_groups()

    # Creation

    def _number(self, widget, message):
        text = widget.text().strip()
        if not text:
            return None
        try:
            value = float(text)
        except ValueError:
            value = np.nan
        if not (np.isfinite(value) and value > 0):
            raise BadParam(message)
        return value

    def create(self):
        """Check all options and then create the experiment"""
        try:
            if self.reader is None:
                raise BadParam('A valid image needs to be specified')
            if self.folder is None or not self.folder.is_dir():
                raise BadParam('A valid save folder needs to be specified')
            if self.use_traps.isChecked() and self.template is None:
                raise BadParam('Draw a trap, or choose not to use traps')
            pixel_size = self._number(
                self.pixel_size, 'An invalid pixel size has been specified')
            if pixel_size is None:
                raise BadParam('The pixel size needs to be specified')
            transform = self.orientation
            channels = _labels(self.channel_table, 1)
            experiment = create_experiment(
                self.folder, self.reader, self.source, self.date.text(),
                pixel_size, self._number(
                    self.interval, 'An invalid time interval has been '
                    'specified'), transform.flipud, transform.rotation,
                [self.template] if self.use_traps.isChecked() else [],
                self.trap_channel, _labels(self.position_table, 2),
                {self.channel_table.item(i, 0).text(): label
                 for i, label in channels.items()}, self.groups)
        except ERRORS as err:
            self._error('Create experiment', err)
            return False
        # Open again, so that this is as for an existing experiment
        reader = find_images(self, experiment)
        self.reader.close()
        self._use_experiment(experiment, reader)
        return True

    # Existing experiments

    def _use_experiment(self, experiment, reader):
        self._stop_drawing()
        self.experiment, self.reader = experiment, reader
        self.cache = ImageCache(experiment, reader)
        self.setWindowTitle(str(experiment.folder))
        self.set_folder(experiment.folder)
        self.show_files()
        source, transform = experiment.source, experiment.transform
        with QSignalBlocker(self.stacking), QSignalBlocker(self.flip), \
                QSignalBlocker(self.use_traps):
            self.stacking.setChecked(bool(source.get('stack_along')))
            self.flip.setChecked(transform.flipud)
            self.use_traps.setChecked(experiment.has_traps)
        rotation = '{:g}'.format(transform.rotation)
        _set_items(self.rotation, ['None' if rotation == '0' else rotation])
        if experiment.trap_templates:
            self._set_template(np.asarray(experiment.trap_templates[0]))
        self.date.setText(str(experiment.metadata.get('date') or ''))
        self.pixel_size.setText('{:.6g}'.format(experiment.pixel_size)
                                if experiment.pixel_size else '')
        self.interval.setText('')
        times = experiment.times
        if times is not None and np.isfinite(times[:1]).sum() > 1:
            self.interval.setText('{:.4g}'.format(
                np.nanmean(np.diff(times[0]))))
        originals = experiment.metadata.get('originalPosNames') or []
        if len(originals) != len(experiment.positions):
            originals = experiment.positions
        _set_rows(self.channel_table, [
            (name, '') for name in experiment.channels])
        _set_rows(self.position_table, [
            (name, str(original), '') for name, original
            in zip(experiment.positions, originals)])
        self.groups = dict(experiment.groups)
        self._show_groups()
        _set_items(self.position_menu, experiment.positions)
        self.tabs.setCurrentIndex(self.tabs.count() - 1)
        self._update_position()
        self._enable()

    def show_files(self):
        """List the images of an existing experiment"""
        self.source = self.experiment.source
        self.files = (list(dict.fromkeys(self.source.get('files') or []))
                      or [str(self.source.get('root', ''))])
        self.file_list.clear()
        self.file_list.addItems(self.files)

    def reload(self):
        """Show any changes to the experiment"""
        frame = self.time.currentIndex()
        self.cache = ImageCache(self.experiment, self.reader)
        self._update_position()
        self.time_slider.setValue(frame)

    def close_curation(self):
        """Ensure that two windows do not change the same position"""
        return (self.curation is None or not self.curation.isVisible()
                or self.curation.close())

    def process(self, kind, *_):
        """Show the dialog for a step of processing"""
        if not self.close_curation():
            return
        try:
            dialog = kind(self, self.experiment, self.reader)
        except ERRORS as err:
            self._error(kind.title, err)
            return
        dialog.exec()
        dialog.deleteLater()
        self.reload()

    def curate(self):
        """Open the curation window at the current position"""
        if not self.close_curation():
            return False
        reader = None
        try:
            reader = find_images(self, self.experiment)
            window = CurationWindow(
                self.experiment, ImageCache(self.experiment, reader),
                max(self.position_menu.currentIndex(), 0))
        except ERRORS as err:
            if reader is not None:
                reader.close()
            self._error('Curate experiment', err)
            return False
        self.curation = window
        window.show()
        return True

    def closeEvent(self, event):
        if not self.close_curation():
            event.ignore()
            return
        if self.reader is not None:
            self.reader.close()
        super().closeEvent(event)
