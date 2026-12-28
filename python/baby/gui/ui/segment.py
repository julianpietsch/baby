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
"""Windows to segment cells, and to track them again"""
import numpy as np
from qtpy.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QLabel,
                            QLineEdit, QStackedWidget, QWidget)

from ...errors import BadParam
from ..images.readers import MissingReader
from ..processing.models import (Input, check_inputs, count_sections,
                                 default_model, filter_models, get_models,
                                 match_channels)
from ..processing.segment import segment
from ..processing.tracking import retrack
from .process import (ProcessDialog, number_box, parse_indices, parse_number,
                      side_by_side)
from .progress import PreviewProgress, run_steps

ANY = 'Any'


class SegmentDialog(ProcessDialog):
    """Choice of model, its images and other options for segmentation

    Args:
        parent: The parent window.
        experiment: The `Experiment`.
        reader: From :py:func:`open_images`.
        models: As from :py:func:`get_models`, which is used by default.
    """
    title = 'Segment and track cells'

    def __init__(self, parent, experiment, reader, models=None):
        super().__init__(parent, experiment, reader)
        self.available = count_sections(experiment, reader)
        self.all_models = get_models() if models is None else models
        self.add_frames()
        usable = filter_models(self.all_models, self.available)
        self.camera, self.zoom = QComboBox(), QComboBox()
        self.camera.addItems([ANY] + sorted({m.camera for m in usable}))
        self.zoom.addItems([ANY] + [
            '{}x'.format(n) for n in sorted({m.zoom for m in usable})])
        self.model = QComboBox()
        self.details = QLabel()
        self.inputs = QWidget()
        self.channels, self.sections = [], []
        self.refine = QCheckBox('Refine outlines')
        self.assign = QCheckBox('Assign mothers')
        self.keep = QCheckBox('Keep probabilities, so that mothers can be '
                              'assigned again after editing')
        self.assign.setChecked(True)
        self.keep.setChecked(True)
        self.form.addRow('Show models for:', side_by_side(
            'camera', self.camera, 'objective', self.zoom))
        self.form.addRow('Model:', self.model)
        self.form.addRow('', self.details)
        QFormLayout(self.inputs).setContentsMargins(0, 0, 0, 0)
        self.form.addRow(self.inputs)
        for widget in (self.refine, self.assign, self.keep):
            self.form.addRow(widget)
        self.finish()
        self.resize(480, 480)

        # Start from the settings used last
        settings = experiment.segmentation
        for menu, value in ((self.camera, settings.get('camera')),
                            (self.zoom, settings.get('zoom'))):
            if value:
                menu.setCurrentIndex(max(menu.findText(str(value)), 0))
        self._list_models()
        last = str(settings.get('modelset') or '').replace('_', '-')
        if self.model.findText(last) >= 0:
            self.model.setCurrentText(last)
            self._show_model()
            self._restore(settings)
        self.camera.currentIndexChanged.connect(self._list_models)
        self.zoom.currentIndexChanged.connect(self._list_models)
        self.model.currentIndexChanged.connect(self._show_model)

    @property
    def chosen(self):
        """The chosen `Model`, or None"""
        return next((m for m in self.all_models
                     if m.id == self.model.currentText()), None)

    def _list_models(self):
        camera, zoom = self.camera.currentText(), self.zoom.currentText()
        found = filter_models(
            self.all_models, self.available, '' if camera == ANY else camera,
            None if zoom == ANY else int(zoom[:-1]))
        present = self.chosen
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItems([model.id for model in found])
        choice = (present if present in found
                  else default_model(found, self.available))
        self.model.setCurrentIndex(found.index(choice) if choice else -1)
        self.model.blockSignals(False)
        self._show_model()

    def _show_model(self):
        """Show what the chosen model needs"""
        form = self.inputs.layout()
        while form.rowCount():
            form.removeRow(0)
        self.channels, self.sections = [], []
        model = self.chosen
        self.run_button.setEnabled(model is not None)
        if model is None:
            self.details.setText('Choose a model' if self.model.count()
                                 else 'No model suits these images')
            return
        self.details.setText('Trained at {:g} µm per pixel{}'.format(
            model.pixel_size, '; images are {:g}'.format(
                self.experiment.pixel_size) if self.experiment.pixel_size
            else ''))
        for name, n, match in zip(model.channels, model.sections,
                                  match_channels(model, self.available)):
            channel, sections = QComboBox(), QLineEdit()
            channel.addItems(list(self.available))
            channel.setCurrentIndex(-1 if match is None
                                    else channel.findText(match))
            self.channels.append(channel)
            self.sections.append(sections)
            channel.currentIndexChanged.connect(self._show_sections)
            layout = side_by_side(channel, 'z sections', sections)
            layout.setStretch(0, 1)
            form.addRow('{}:'.format(name.capitalize()), layout)
        self._show_sections()
        # As recommended for each device
        self.refine.setChecked('mothermachine' not in model.id)

    def _show_sections(self):
        for channel, sections, n in zip(self.channels, self.sections,
                                        self.chosen.sections):
            n_z = self.available.get(channel.currentText(), n)
            sections.setPlaceholderText(
                'all' if n_z == n else 'choose {} of {}'.format(n, n_z))

    def _restore(self, settings):
        channels = settings.get('channel') or []
        channels = [channels] if isinstance(channels, str) else channels
        sections = settings.get('zstacks') or []
        if (len(channels) != len(self.channels)
                or not set(channels) <= set(self.available)):
            return
        for widget, channel in zip(self.channels, channels):
            widget.setCurrentText(channel)
        for widget, chosen in zip(self.sections, sections):
            if isinstance(chosen, list):
                widget.setText(', '.join(str(z + 1) for z in chosen))
        self.refine.setChecked(settings.get('refine_outlines',
                                            self.refine.isChecked()))

    def _run(self):
        experiment, indices, frames = (self.experiment, self.indices,
                                       self.frames)
        model = self.chosen
        inputs = [Input(channel.currentText(), tuple(parse_indices(
            sections.text(), 'z sections')) or None)
            for channel, sections in zip(self.channels, self.sections)]
        check_inputs(model, inputs, self.available)
        names = [experiment.positions[i] for i in indices
                 if experiment.has_traps and not experiment.traps_tracked[i]]
        if names:
            raise BadParam('First select and track traps for: {}'.format(
                ', '.join(names)))
        names = [experiment.positions[i] for i in indices
                 if experiment.segmented[i]]
        if names and not self.ask(
                'Replace cells?', 'This will permanently replace the cells '
                'at these time points in: {}.'.format(', '.join(names))):
            return False
        experiment.segmentation.update(
            {name: '' if menu.currentText() == ANY else menu.currentText()
             for name, menu in (('camera', self.camera),
                                ('zoom', self.zoom))})
        n_frames = [self.reader.shape(i).frames for i in indices]
        total = 1 + sum(sum(frame < n for frame in frames) for n in n_frames)
        steps = segment(
            experiment, self.reader, model.id, inputs, indices, frames,
            self.refine.isChecked(), self.assign.isChecked(),
            self.keep.isChecked())
        # The log has the details of any error
        return run_steps(self, self.title, steps, total, Exception,
                         PreviewProgress(self, self.title, total))


METHODS = {'Mother machine': 'mother machine', 'Overlap': 'overlap',
           'Overlap, with divisions': 'divisions'}


class RetrackDialog(ProcessDialog):
    """Options for tracking cells without segmenting them again"""
    title = 'Track cells again'
    needs_images = False

    def __init__(self, parent, experiment, reader):
        super().__init__(parent, experiment, reader)
        self.add_frames()
        self.traps = QLineEdit()
        self.traps.setPlaceholderText('all')
        self.method = QComboBox()
        self.method.addItems(list(METHODS))
        self.options = QStackedWidget()
        for add in (self._machine, self._overlap, self._divisions):
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(0, 0, 0, 0)
            add(form)
            self.options.addWidget(page)
        self.method.currentIndexChanged.connect(self.options.setCurrentIndex)
        self.form.addRow('Traps:', self.traps)
        self.form.addRow('Method:', self.method)
        self.form.addRow(self.options)
        self.finish()
        self.resize(480, 600)

    def _machine(self, form):
        self.keep_first = QCheckBox('Keep labels at the first time point')
        self.keep_first.setChecked(True)
        self.inverted = QCheckBox('Mothers are at the top of the image')
        self.growth = number_box(0.02)
        self.max_growth = number_box(0.5)
        self.n_lag = number_box(20)
        self.low, self.high = number_box(0.2), number_box(2)
        self.min_area = number_box(50)
        self.top, self.bottom = (number_box('', 'top'),
                                 number_box('', 'bottom'))
        self.phase = number_box('', 'no limit')
        self.phase_channel = QComboBox()
        self.phase_channel.addItems(self.experiment.channels)
        form.addRow(self.keep_first)
        form.addRow(self.inverted)
        form.addRow('Growth in log length per time point:', side_by_side(
            'initially', self.growth, 'at most', self.max_growth))
        form.addRow('Average growth over (time points):', self.n_lag)
        form.addRow('Actual / expected length:', side_by_side(
            self.low, 'to', self.high))
        form.addRow('Ignore cells smaller than (pixels):', self.min_area)
        form.addRow('Ignore cells outside of rows:', side_by_side(
            self.top, 'to', self.bottom))
        form.addRow('Ignore cells brighter than:', side_by_side(
            self.phase, 'in', self.phase_channel))

    def _overlap(self, form):
        self.threshold = number_box(0.5)
        form.addRow('Minimum overlap (intersection / union):',
                    self.threshold)

    def _divisions(self, form):
        self.keep_labels = QCheckBox('Keep labels at the first time point')
        self.keep_labels.setChecked(True)
        form.addRow(self.keep_labels)

    def _get_options(self, method):
        if method == 'overlap':
            return {'threshold': parse_number(self.threshold, 'overlap',
                                              0, 1)}
        if method == 'divisions':
            return {'keep_first': self.keep_labels.isChecked()}
        low, high = (parse_number(widget, 'range of lengths', 1e-6)
                     for widget in (self.low, self.high))
        if low >= high:
            raise BadParam('Specify a valid range of lengths')
        options = {
            'overwrite_first': not self.keep_first.isChecked(),
            'inverted': self.inverted.isChecked(),
            'gr_init': parse_number(self.growth, 'initial growth'),
            'max_gr': parse_number(self.max_growth, 'maximum growth'),
            'n_lag': parse_number(self.n_lag, 'number of time points', 1),
            'tolerance': (low, high),
            'min_area': parse_number(self.min_area, 'minimum size', 0),
            'y_range': (parse_number(self.top, 'range of rows', 0,
                                     default=0),
                        parse_number(self.bottom, 'range of rows', 0,
                                     default=np.inf))}
        if self.phase.text().strip():
            if isinstance(self.reader, MissingReader):
                raise BadParam('The images were not found, so there cannot '
                               'be a limit on intensity')
            options['phase_threshold'] = parse_number(self.phase,
                                                      'intensity')
            options['phase_channel'] = self.phase_channel.currentText()
        return options

    def _run(self):
        experiment, indices = self.experiment, self.indices
        method = METHODS[self.method.currentText()]
        options = self._get_options(method)
        traps = parse_indices(self.traps.text(), 'traps') or None
        names = [experiment.positions[i] for i in indices
                 if not experiment.segmented[i]]
        if names:
            raise BadParam('These have not been segmented: {}'.format(
                ', '.join(names)))
        if not self.ask('Track again?', 'This will replace all labels, '
                        'mothers and edits to tracks at these time points.'):
            return False
        n_traps = [len(self._load(i).traps) for i in indices]
        total = sum(n_traps) if traps is None else sum(
            sum(trap < n for trap in traps) for n in n_traps)
        return run_steps(self, 'Tracking cells...', retrack(
            experiment, method, indices, self.frames, traps, self.reader,
            **options), total)
