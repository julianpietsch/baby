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
"""Windows to select cells, extract and compile data, and export images"""
from pathlib import Path

import numpy as np
from qtpy.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout,
                            QLabel, QLineEdit, QPushButton, QWidget)

from ...errors import BadParam
from ..images.readers import MissingReader
from ..processing import growth
from ..processing.compile import compile_groups
from ..processing.export import export_training
from ..processing.extract import PROJECTIONS, extract, z_spacing
from ..processing.lineage import select_cells
from ..processing.measures import METHODS
from .process import (ProcessDialog, choice_list, chosen_indices, number_box,
                      parse_indices, parse_number, side_by_side)
from .progress import run_steps

SELECTIONS = {'Present for long enough': 'presence',
              'With a mother or daughter': 'lineages', 'All': 'all',
              'None': 'none'}
BIRTHS = {'Ignore': 'none', 'Fit each cell cycle separately': 'split',
          'Add the volume of each daughter': 'cumulative'}


def _optional(widget, name, low=-np.inf, high=np.inf):
    """Value of a text box, or None if empty"""
    return (parse_number(widget, name, low, high) if widget.text().strip()
            else None)


def _names(experiment, indices):
    return ', '.join(experiment.positions[i] for i in indices)


def _menu(names):
    """Menu for a dict from names to show, or from values to these"""
    widget = QComboBox()
    widget.addItems(list(names))
    return widget


class SelectDialog(ProcessDialog):
    """Options for choosing cells automatically"""
    title = 'Select cells'
    needs_images = False

    def __init__(self, parent, experiment, reader):
        super().__init__(parent, experiment, reader)
        self.how = _menu(SELECTIONS)
        self.fraction, self.duration = number_box(0.8), number_box(5)
        self.by, self.after = number_box('', 'any'), number_box('', 'any')
        self.max_cells = number_box('', 'no limit')
        self.daughters = QCheckBox('Include their daughters')
        self.options = QWidget()
        form = QFormLayout(self.options)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow('Present for either:', side_by_side(
            'fraction', self.fraction, 'or time points', self.duration))
        form.addRow('First present by time point:', self.by)
        form.addRow('Last present from time point:', self.after)
        form.addRow('Maximum number of cells:', self.max_cells)
        form.addRow(self.daughters)
        self.form.addRow('Cells:', self.how)
        self.form.addRow(self.options)
        self.finish('Select')
        self.how.currentTextChanged.connect(lambda text: (
            self.options.setEnabled(SELECTIONS[text] == 'presence')))

    def _run(self):
        how, options = SELECTIONS[self.how.currentText()], {}
        if how == 'presence':
            options = {
                'fraction': parse_number(self.fraction, 'fraction', 0, 1),
                'duration': parse_number(self.duration,
                                         'number of time points', 1),
                'daughters': self.daughters.isChecked()}
            for name, widget in (('by', self.by), ('after', self.after)):
                value = _optional(widget, 'time point', 1)
                if value is not None:
                    options[name] = value - 1
            limit = _optional(self.max_cells, 'number of cells', 1)
            if limit is not None:
                options['max_cells'] = limit
        if not self.ask('Replace selection?', 'This will replace which cells '
                        'are selected in these positions.'):
            return False
        return run_steps(self, 'Selecting cells...', select_cells(
            self.experiment, self.indices, how, **options),
            len(self.indices))


class ExtractDialog(ProcessDialog):
    """Choice of what to measure, and in which channels"""
    title = 'Extract data'
    needs_images = False  # for shapes

    def __init__(self, parent, experiment, reader):
        super().__init__(parent, experiment, reader)
        self.method = _menu(m.description for m in METHODS.values())
        self.form.addRow('Measure:', self.method)
        self.channel_rows = QWidget()
        form = QFormLayout(self.channel_rows)
        form.setContentsMargins(0, 0, 0, 0)
        self.channels = []
        for name in experiment.channels:
            use, projection = QCheckBox(name), _menu(PROJECTIONS)
            sections = QLineEdit()
            sections.setPlaceholderText('all')
            form.addRow(use, side_by_side('combine z using', projection,
                                          'sections', sections))
            self.channels.append((use, projection, sections))
        self.form.addRow('Channels:', self.channel_rows)

        self.nuclear = QComboBox()
        self.nuclear.addItems(['None', *experiment.channels])
        self.n_pixels, self.n_candidates = number_box(5), number_box(25)
        self.spacing = number_box(z_spacing(experiment) or '', 'unknown')
        self.radius, self.threshold = number_box(3.5), number_box(-35)
        self.erode, self.dilate = number_box(2), number_box(2)
        self.rows = {
            'nuclear marker': (
                ('Channel with nuclear marker:', self.nuclear),
                ('Average brightest pixels:', side_by_side(
                    self.n_pixels, 'chosen from', self.n_candidates))),
            'peaks': (('Radius of spots (pixels):', self.radius),
                      ('Threshold after filtering:', self.threshold)),
            'mother machine': (
                ('Pixels by which to shrink cells:', self.erode),
                ('Pixels around cells to exclude from background:',
                 self.dilate)),
            'nuclear variants': (), 'z': (
                ('Distance between z sections (µm):', self.spacing),)}
        self.options = {}
        for name, rows in self.rows.items():
            widget = QWidget()
            form = QFormLayout(widget)
            form.setContentsMargins(0, 0, 0, 0)
            for text, item in rows:
                form.addRow(text, item)
            self.form.addRow(widget)
            self.options[name] = widget
        self.reassign = QCheckBox('Assign mothers again, replacing any edits')
        self.form.addRow(self.reassign)
        self.finish('Extract')
        self.resize(500, 520)

        # Start from the settings used last
        settings = experiment.extraction
        if settings.get('method') in METHODS:
            self._restore(settings)
        else:
            for use, _, _ in self.channels:
                use.setChecked(use.text().lower() not in (
                    'brightfield', 'dic', 'phase'))
        self.method.currentIndexChanged.connect(self._show_options)
        self._show_options()

    @property
    def chosen(self):
        return list(METHODS)[self.method.currentIndex()]

    def _restore(self, settings):
        self.method.setCurrentIndex(list(METHODS).index(settings['method']))
        used = settings.get('channels') or []
        projections = settings.get('projection', 'max')
        if isinstance(projections, str):
            projections = [projections] * len(used)
        sections = settings.get('sections') or [None] * len(used)
        found = dict(zip(used, zip(projections, sections)))
        for use, projection, z in self.channels:
            if use.text() in found:
                use.setChecked(True)
                name, chosen = found[use.text()]
                projection.setCurrentText(name)
                z.setText(', '.join(str(i + 1) for i in chosen or ()))
        if settings.get('nuclear_channel'):
            self.nuclear.setCurrentText(settings['nuclear_channel'])
        for name, widget in (
                ('n_pixels', self.n_pixels), ('z_spacing', self.spacing),
                ('n_candidates', self.n_candidates),
                ('peak_radius', self.radius), ('nerode', self.erode),
                ('peak_threshold', self.threshold),
                ('ndilate', self.dilate)):
            if name in settings:
                widget.setText(str(settings[name]))

    def _show_options(self, *_):
        method = self.chosen
        self.channel_rows.setEnabled(METHODS[method].cell is not None)
        for name, widget in self.options.items():
            widget.setVisible(bool(self.rows[name]) and (
                name == method or name == 'z' and method in (
                    'nuclear variants', 'peaks')))

    def _get_options(self, method):
        def positive(widget, name):
            return parse_number(widget, name, 1)

        if method == 'nuclear marker':
            options = {'n_pixels': positive(self.n_pixels,
                                            'number of pixels'),
                       'n_candidates': positive(self.n_candidates,
                                                'number of pixels')}
            if self.nuclear.currentIndex():
                options['nuclear_channel'] = self.nuclear.currentText()
            return options
        if method == 'mother machine':
            return {'nerode': positive(self.erode, 'number of pixels'),
                    'ndilate': positive(self.dilate, 'number of pixels')}
        options = {}
        if method == 'peaks':
            options = {'peak_radius': positive(self.radius, 'radius'),
                       'peak_threshold': parse_number(self.threshold,
                                                      'threshold')}
        if method in ('peaks', 'nuclear variants'):
            spacing = _optional(self.spacing, 'distance', 1e-6)
            if spacing is not None:
                options['z_spacing'] = spacing
        return options

    def _run(self):
        experiment, indices, method = (self.experiment, self.indices,
                                       self.chosen)
        options = self._get_options(method)
        channels = []
        if METHODS[method].cell:
            if isinstance(self.reader, MissingReader):
                raise BadParam('The images were not found, so only the shape '
                               'of cells can be measured')
            channels = [(use.text(), projection.currentText(), parse_indices(
                z.text(), 'z sections') or None)
                for use, projection, z in self.channels if use.isChecked()]
            if not channels:
                raise BadParam('Choose at least one channel')
            _, options['projection'], sections = map(list, zip(*channels))
            if any(sections):
                options['sections'] = sections
        missing = [i for i in indices if not experiment.segmented[i]]
        if missing:
            raise BadParam('These have not been segmented: {}'.format(
                _names(experiment, missing)))
        total, empty = 0, []
        for i in indices:
            position = self._load(i)
            total += len(position.frames)
            if not any(trap.selected for trap in position.traps):
                empty.append(i)
        if len(empty) == len(indices):
            raise BadParam('First select cells, either automatically or in '
                           'the curation window')
        if empty and not self.ask('No cells selected', 'There are no '
                                  'selected cells in: {}.'.format(
                                      _names(experiment, empty))):
            return False
        return run_steps(self, 'Extracting data...', extract(
            experiment, self.reader, [name for name, _, _ in channels],
            method, indices, reassign_mothers=self.reassign.isChecked(),
            **options), total)


class CompileDialog(ProcessDialog):
    """Options to combine positions and to calculate growth rates"""
    title = 'Compile results'
    needs_images = False

    def __init__(self, parent, experiment, reader):
        super().__init__(parent, experiment, reader)
        self.by_group = QCheckBox('Separately for each group')
        self.by_group.setEnabled(bool(experiment.groups))
        self.by_group.setChecked(bool(experiment.groups))
        self.name = QLineEdit('all')
        self.name.setEnabled(not experiment.groups)
        self.by_group.toggled.connect(self.name.setDisabled)
        self.min_frames = number_box(1)
        self.interval = number_box('', 'minutes')
        self.pixel_size = number_box(experiment.pixel_size or '')
        self.form.addRow('Combine positions:', self.by_group)
        self.form.addRow('Name if combining all:', self.name)
        self.form.addRow('Minimum time points for each cell:',
                         self.min_frames)
        if experiment.times is None:
            self.form.addRow('Time interval:', self.interval)

        self.growth = QCheckBox('Calculate growth rates')
        self.growth.setChecked(True)
        self.form.addRow(self.growth)
        self.options = QWidget()
        form = QFormLayout(self.options)
        form.setContentsMargins(15, 0, 0, 0)
        self.volume = _menu(growth.VOLUMES.values())
        self.method = _menu(growth.METHODS.values())
        self.births = _menu(BIRTHS)
        self.log = QCheckBox('Specific growth rates, from log volume')
        self.width, self.daughter_width = (number_box('', 'default')
                                           for _ in range(2))
        self.full = QCheckBox('Fit all of the data for each daughter')
        self.full.setChecked(True)
        self.full.setToolTip('Daughters must also be selected. Otherwise, '
                             'uses each only until the next birth.')
        self.filters = QCheckBox('Remove and join daughters:')
        self.filters.setChecked(True)
        self.small_volume, self.small_growth = number_box(7), number_box(10)
        self.join_volume, self.short = number_box(7), number_box(5)
        self.daughters = QCheckBox('Save the results for each daughter')
        self.daughters.setChecked(True)
        form.addRow('Pixel size (µm):', self.pixel_size)
        form.addRow('Volume:', self.volume)
        form.addRow('Method:', self.method)
        form.addRow('Smooth over time points:', side_by_side(
            'mothers', self.width, 'daughters', self.daughter_width))
        form.addRow('Mother volume at births:', self.births)
        form.addRow(self.log)
        form.addRow(self.full)
        form.addRow(self.filters)
        self.filter_options = QWidget()
        inner = QFormLayout(self.filter_options)
        inner.setContentsMargins(15, 0, 0, 0)
        inner.addRow('Remove if both smaller than (µm³):', side_by_side(
            self.small_volume, 'and slower than (µm³/h)', self.small_growth))
        inner.addRow('Remove if fewer time points than:', self.short)
        inner.addRow('Join if volumes are within (µm³):', self.join_volume)
        form.addRow(self.filter_options)
        form.addRow(self.daughters)
        self.form.addRow(self.options)
        self.tables = QCheckBox('Also save CSV files')
        self.form.addRow(self.tables)
        self.form.addRow(QLabel('Results are saved to the folder of the '
                                'experiment.'))
        self.finish('Compile')
        self.resize(520, 640)
        self.growth.toggled.connect(self.options.setEnabled)
        for widget in (self.full, self.filters):
            widget.toggled.connect(self._enable)

    def _enable(self, *_):
        full = self.full.isChecked()
        self.filters.setEnabled(full)
        self.filter_options.setEnabled(full and self.filters.isChecked())

    def _get_options(self):
        def index(widget, names):
            return list(names)[widget.currentIndex()]

        return {
            'pixel_size': parse_number(self.pixel_size, 'pixel size', 1e-6),
            'volume': index(self.volume, growth.VOLUMES),
            'method': index(self.method, growth.METHODS),
            'births': BIRTHS[self.births.currentText()],
            'log': self.log.isChecked(),
            'width': _optional(self.width, 'number of time points', 2),
            'daughter_width': _optional(self.daughter_width,
                                        'number of time points', 2),
            'full_daughters': self.full.isChecked(),
            'filters': self.filters.isChecked(),
            'small_volume': parse_number(self.small_volume, 'volume', 0),
            'small_growth': parse_number(self.small_growth, 'growth rate'),
            'join_volume': parse_number(self.join_volume, 'volume', 0),
            'min_frames': parse_number(self.short, 'number of time points',
                                       1),
            'save_daughters': self.daughters.isChecked()}

    def _run(self):
        experiment, indices = self.experiment, self.indices
        calculate = self.growth.isChecked()
        options = self._get_options() if calculate else {}
        if not calculate and not self.tables.isChecked() and not self.ask(
                'Only compile?', 'This will combine positions, without any '
                'growth rates or CSV files.'):
            return False
        missing = [i for i in indices if not experiment.position_file(
            experiment.positions[i], 'extracted').is_file()]
        if missing:
            raise BadParam('First extract data for: {}'.format(
                _names(experiment, missing)))
        if self.by_group.isChecked():
            groups = {name: [i for i in group if i in indices]
                      for name, group in experiment.groups.items()}
            groups = {name: group for name, group in groups.items() if group}
            if not groups:
                raise BadParam('None of these positions are in a group')
        else:
            name = self.name.text().strip()
            if not name:
                raise BadParam('Specify a name for the results')
            groups = {name: indices}
        times = experiment.times
        if times is None and calculate:
            interval = parse_number(self.interval, 'time interval', 1e-6)
            n_frames = max(self._load(i).n_frames for i in indices)
            times = np.tile(interval * np.arange(n_frames),
                            (len(experiment.positions), 1))
        return run_steps(self, 'Compiling results...', compile_groups(
            experiment, groups, times, calculate, self.tables.isChecked(),
            parse_number(self.min_frames, 'number of time points', 1),
            **options), 100)


class ExportDialog(ProcessDialog):
    """Options for saving images and outlines to train models"""
    title = 'Export images for training'
    needs_images = False  # for outlines

    def __init__(self, parent, experiment, reader):
        super().__init__(parent, experiment, reader)
        self.folder = QLineEdit()
        browse = QPushButton('Choose...')
        browse.clicked.connect(self.choose_folder)
        self.channels = choice_list(experiment.channels,
                                    experiment.channels[:1])
        self.channels.setMaximumHeight(90)
        self.marks = [name for name, items in experiment.marks.items()
                      if items]
        self.mark = QComboBox()
        self.mark.addItems(['Marked as "{}"'.format(name)
                            for name in self.marks] + ['All'])
        if 'isCurated' in self.marks:
            self.mark.setCurrentIndex(self.marks.index('isCurated'))
        self.traps, self.times = QLineEdit(), QLineEdit()
        for widget in (self.traps, self.times):
            widget.setPlaceholderText('all')
        self.pixel_size = number_box(experiment.pixel_size or '', 'none')
        self.weight = number_box('', 'none')
        self.focus = QCheckBox('Include the z section in focus for each cell')
        layout = side_by_side(self.folder, browse)
        layout.setStretch(0, 1)
        self.form.addRow('Folder:', layout)
        self.form.addRow('Channels:', self.channels)
        self.form.addRow('Export:', self.mark)
        self.form.addRow('Limit to traps:', self.traps)
        self.form.addRow('Limit to time points:', self.times)
        self.form.addRow('Pixel size (µm):', self.pixel_size)
        self.form.addRow('Weight for training:', self.weight)
        self.form.addRow(self.focus)
        self.finish('Export')
        self.resize(480, 520)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, 'Folder for images', self.folder.text()
            or str(self.experiment.folder))
        if folder:
            self.folder.setText(folder)

    def _run(self):
        experiment, indices = self.experiment, self.indices
        if not self.folder.text().strip():
            raise BadParam('Choose a folder')
        folder = Path(self.folder.text().strip())
        channels = [experiment.channels[i]
                    for i in chosen_indices(self.channels)]
        if channels and isinstance(self.reader, MissingReader):
            raise BadParam('The images were not found. To only export '
                           'outlines, do not choose any channels.')
        traps, frames = (parse_indices(widget.text(), name) or None
                         for widget, name in ((self.traps, 'traps'),
                                              (self.times, 'time points')))
        choice = self.mark.currentIndex()
        mark = self.marks[choice] if choice < len(self.marks) else None

        def wanted(trap, frame):
            return ((traps is None or trap in traps)
                    and (frames is None or frame in frames))

        if mark is None:
            total = 0
            for i in indices:
                position = self._load(i)
                total += sum(wanted(trap, frame) for frame in position.frames
                             for trap in range(len(position.traps)))
        else:
            total = sum(i in indices and wanted(trap, frame)
                        for i, trap, frame in experiment.marks[mark])
        if not total:
            raise BadParam('Nothing matches these choices')
        if folder.is_dir() and any(folder.glob('*_segoutlines.png')) and (
                not self.ask('Folder has images', 'Any existing images with '
                             'the same names will be replaced.')):
            return False
        return run_steps(self, 'Exporting images...', export_training(
            experiment, self.reader, folder, channels, mark, indices, traps,
            frames, pixel_size=_optional(self.pixel_size, 'pixel size', 1e-6),
            weight=_optional(self.weight, 'weight', 0),
            focus=self.focus.isChecked()), total)
