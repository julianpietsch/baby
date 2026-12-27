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
"""Window for curation of outlines, tracks and lineages"""
from pathlib import Path

import numpy as np
from qtpy.QtCore import QSignalBlocker, QSize, Qt, QTimer
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (QAbstractButton, QApplication, QFileDialog,
                            QHBoxLayout, QMainWindow, QMessageBox, QSlider,
                            QVBoxLayout, QWidget)

from ...errors import BadFile, BadParam
from ..model import edits
from ..model.edits import EditError
from ..model.outlines import (bounding_rectangle, curve, from_points,
                              rotate_and_scale, stretch, to_points)
from ..model.tracks import Tracks
from ..processing.export import export_stack
from . import controls
from .controls import KNOTS, MODES, TRACK_SIZES, ZOOMS, ControlPanel
from .dialogs import NormDialog, choose_items, progress
from .images import SLIDER, ImageStrip, Overview
from .render import (BRIGHTNESS, FocusPicker, Geometry, Outline,
                     draw_overview, draw_overview_cells, focus_colour,
                     quantile_limits, scale, track_colour)
from .trackplot import TrackPlot

IMAGE_ERRORS = (OSError, BadFile, BadParam, KeyError, IndexError, ValueError)
CACHE_LABEL = 'ImageCache.txt'

VERTICAL, HORIZONTAL, OVERVIEW = range(3)
MODE_NAMES = [name for name, _, _ in MODES]
#: Modes to change to after a right click
NEXT_MODE = {'setactive': 'editoutline', 'removeoutline': 'addoutline',
             'removecell': 'addcell', 'breaktracks': 'swaptracks'}
MORPH, DRAG_CONTOUR, DRAG_RECTANGLE = range(3)

BLUE, ACTIVE = (0.1, 0.1, 0.9), (0.7, 0.8, 0.)
RED, GREEN = (1., 0., 0.), (0., 1., 0.)
MOTHER, DAUGHTER, UNRELATED = (1., 1., 0.), (0.8, 0.5, 0.), (0., 0., 1.)
HAS_FOCUS, NO_FOCUS = (0.8, 0.8, 1.), (1., 0.8, 0.8)


class CurationWindow(QMainWindow):
    """Displays and edits one trap at a time

    Changes are saved when changing position and on closing the window.

    Args:
        experiment: The `Experiment`.
        cache: The `ImageCache` for this experiment.
        position: Index of the first position to show.
        context: Number of frames to show on either side of the current one.
        channels: Names of the channels to show. By default, the first that
            seems to be a transmitted light channel.
    """

    def __init__(self, experiment, cache, position=0, context=2,
                 channels=None, parent=None):
        super().__init__(parent)
        self.experiment, self.cache = experiment, cache
        self.setWindowTitle(' - '.join(str(text) for text in (
            experiment.folder, experiment.metadata.get('date')) if text))
        if not channels:
            names = experiment.channels
            channels = [name for name in names if any(
                word in name.lower() for word in (
                    'field', 'dic', 'tl', 'phase'))][:1] or names[:1]
        self.channels = list(channels)
        self.overview_channel = self.channels[0]

        self.context = context
        self.position_index = self.trap_index = self.time = 0
        self.label = None  # of the active cell
        self.shift = 0  # column for editing, relative to the current time
        self.zoom_centre = None
        self.norm = {}  # display limits by channel, relative to the usual
        self.unsaved_position = self.unsaved_experiment = False
        self._drag = None  # state at the start of dragging a handle
        self._scaled = None, None  # last overview image and its identity
        self._arranging = False

        self.controls = ControlPanel()
        self.strip, self.overview = ImageStrip(), Overview()
        self.plot = TrackPlot()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setFixedHeight(SLIDER)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.statusBar().setSizeGripEnabled(False)
        self._overview_timer = QTimer(self, singleShot=True, interval=30)
        self._overview_timer.timeout.connect(self.refresh_overview)

        c = self.controls
        c.position.addItems(experiment.positions)
        c.zoom.setCurrentIndex(ZOOMS.index(1.5))
        c.context.setCurrentIndex(context)
        c.layout_mode.setCurrentIndex(VERTICAL if context else HORIZONTAL)
        c.stack_channel.addItems(experiment.channels)
        c.stack_folder.setText(str(Path.cwd()))
        self._load_position(position)
        self._connect()
        self._add_shortcuts()
        self._arrange()
        self._show_trap()
        self._adapt()
        self.refresh_overview()

    # State

    @property
    def mode(self):
        return MODE_NAMES[self.controls.mode.currentRow()]

    @mode.setter
    def mode(self, name):
        self.controls.mode.setCurrentRow(MODE_NAMES.index(name))

    @property
    def zoom(self):
        return ZOOMS[self.controls.zoom.currentIndex()]

    @property
    def trap(self):
        return self.position.traps[self.trap_index]

    @property
    def frame(self):
        """Index of the current raw frame"""
        return int(self.frames[self.time])

    @property
    def edit_frame(self):
        """Index of the raw frame for editing"""
        return int(self.frames[self.time + self.shift])

    @property
    def shape(self):
        return tuple(self.position.trap_shape)

    @property
    def cartesian(self):
        return self.controls.cartesian.isChecked()

    @property
    def focus_channels(self):
        """Channels for each z section, or an empty list if unavailable"""
        names = self.experiment.channels
        if not self.context or 'brightfield' not in map(str.lower, names):
            return []
        sections = [name for name in names
                    if name.lower().startswith('brightfield_')]
        if not set(sections) <= set(self.channels):
            return []
        return sections or [name for name in names
                            if name.lower() == 'brightfield']

    @property
    def annotating_focus(self):
        c = self.controls.focus_mode
        return c.isEnabled() and c.isChecked()

    def message(self, text):
        self.statusBar().showMessage(text, 15000)

    # Setting up

    def _connect(self):
        c = self.controls
        c.mode.currentRowChanged.connect(self.refresh)
        c.outline_mode.currentIndexChanged.connect(self.refresh)
        c.copy_previous.clicked.connect(lambda: self.copy_outline(-1))
        c.copy_next.clicked.connect(lambda: self.copy_outline(1))
        c.reset.clicked.connect(lambda: self._edit(
            edits.reset_outline, self.frame, self.label))
        c.outlines.toggled.connect(self._show_outlines)
        c.zoom_active.toggled.connect(self._zoom_to_active)
        c.knots.activated.connect(self.change_knots)
        c.save_position.clicked.connect(
            lambda: self.save_position(force=True))
        c.save_experiment.clicked.connect(
            lambda: self.save_experiment(force=True))

        c.position.currentIndexChanged.connect(self.change_position)
        c.traps.currentRowChanged.connect(self.change_trap)
        c.cells.currentRowChanged.connect(self._cell_chosen)
        c.last_modified.clicked.connect(self.jump_to_last_modified)
        c.preload.clicked.connect(self.preload)
        c.clear.clicked.connect(self.clear_cache)
        c.create_cache.clicked.connect(self.create_cache)
        c.load_cache.clicked.connect(self.load_cache)
        c.save_cache.clicked.connect(self.save_cache)

        c.layout_mode.currentIndexChanged.connect(self._change_layout)
        c.zoom.currentIndexChanged.connect(self._fit_window)
        c.context.currentIndexChanged.connect(self._change_context)
        c.channels.clicked.connect(self.choose_channels)
        c.overview_channel.clicked.connect(self.choose_overview_channel)
        c.auto_norm.clicked.connect(self.auto_norm)
        c.adjust_norm.clicked.connect(self.adjust_norm)
        c.track_mode.currentIndexChanged.connect(self.refresh_plot)
        c.track_size.currentIndexChanged.connect(self._change_layout)
        c.overview_from_cache.toggled.connect(self.refresh_overview)
        c.orphans.toggled.connect(self.refresh_plot)
        c.arrows.toggled.connect(self.refresh_strip)
        c.refresh_tracks.toggled.connect(self.refresh_plot)

        c.change_folder.clicked.connect(self._choose_stack_folder)
        c.save_stack.clicked.connect(self.save_stack)
        for name, (mark, unmark) in c.mark.items():
            mark.clicked.connect(lambda _, name=name: self.mark(name, True))
            unmark.clicked.connect(lambda _, name=name:
                                   self.mark(name, False))
        c.previous_curated.clicked.connect(lambda: self.jump_to_curated(-1))
        c.next_curated.clicked.connect(lambda: self.jump_to_curated(1))
        c.focus_mode.toggled.connect(self.refresh_strip)
        c.next_unfocused.clicked.connect(self.jump_to_unfocused)
        c.select_lineages.clicked.connect(
            lambda: self._edit(edits.select_lineages))
        c.unselect_all.clicked.connect(
            lambda: self._edit(lambda trap: trap.selected.clear()))

        self.slider.valueChanged.connect(self.change_time)
        self.slider.sliderReleased.connect(self.refresh_overview)
        self.strip.clicked.connect(self.click)
        self.strip.panned.connect(self.refresh_strip)
        self.strip.resized.connect(self.refresh_strip)
        self.strip.handle_moved.connect(self._drag_handle)
        # Wait until handling of the event has finished, in case the handles
        # are to be removed
        self.strip.handle_released.connect(
            lambda: QTimer.singleShot(0, self._drop_handle))
        self.overview.clicked.connect(self._click_overview)

    def _add_shortcuts(self):
        c = self.controls

        def add(key, action):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)

        def add_letter(letter, action):
            add('Shift+' + letter if letter.isupper() else letter.upper(),
                action)

        for row, (_, _, key) in enumerate(MODES):
            add_letter(key, lambda row=row: c.mode.setCurrentRow(row))
        for i in range(3):
            add(str(i + 1), lambda i=i: c.outline_mode.setCurrentIndex(i))
        for i, key in enumerate('bBr'):
            add_letter(key, lambda i=i: c.add_mode.setCurrentIndex(i))
        for key, checkbox in (
                ('T', c.refresh_tracks), ('R', c.reverse_space),
                ('f', c.outlines), ('w', c.zoom_active), ('o', c.orphans),
                ('l', c.arrows)):
            add_letter(key, checkbox.toggle)
        for n in (6, 8):
            add(str(n), lambda n=n: self.change_knots(1 + KNOTS.index(n)))
        add('0', lambda: c.zoom.setCurrentIndex(0))
        add_letter('m', lambda: c.track_mode.setCurrentIndex(
            int(c.track_mode.currentIndex() != 1)))
        add_letter('t', lambda: c.traps.setCurrentRow(
            min(self.trap_index + 1, c.traps.count() - 1)))
        add_letter('c', lambda: self.copy_outline(1))
        add_letter('C', lambda: self.copy_outline(-1))
        add_letter('n', self.jump_to_unfocused)
        add('Left', lambda: self.slider.setValue(self.time - 1))
        add('Right', lambda: self.slider.setValue(self.time + 1))
        add('Space', self._space)

    def _space(self):
        widget = QApplication.focusWidget()
        if isinstance(widget, QAbstractButton):
            widget.click()  # it has been chosen using the tab key
        else:
            reverse = self.controls.reverse_space.isChecked()
            self.slider.setValue(self.time + (-1 if reverse else 1))

    # Layout

    def _arrange(self):
        """Place the main elements according to the layout"""
        layout = self.controls.layout_mode.currentIndex()
        self.plot.set_height(TRACK_SIZES[
            self.controls.track_size.currentText()])

        def column(*items):
            box = QVBoxLayout()
            box.setSpacing(3)
            for item, share in items:
                if isinstance(item, QHBoxLayout):
                    box.addLayout(item, share)
                else:
                    box.addWidget(item, share)
            return box

        def row(*items):
            box = QHBoxLayout()
            box.setSpacing(3)
            for item in items:
                if item is None:
                    box.addStretch(1)
                else:
                    box.addWidget(item)
            return box

        main = [(self.strip, 1), (self.plot, 0), (self.slider, 0)]
        central = QWidget()
        if layout == VERTICAL:
            outer = column(*main, (row(self.controls, None, self.overview),
                                   0))
        else:
            outer = QHBoxLayout()
            if layout == HORIZONTAL:
                outer.addLayout(column(*main), 1)
                outer.addLayout(column((self.controls, 0),
                                       (self.overview, 1)))
            else:
                outer.addLayout(column(
                    *main, (row(self.controls, None), 0)), 1)
                outer.addWidget(self.overview)
        outer.setContentsMargins(3, 3, 3, 3)
        outer.setSpacing(3)
        central.setLayout(outer)
        old = self.takeCentralWidget()
        self.setCentralWidget(central)
        if old is not None:
            old.deleteLater()
        for widget in (self.strip, self.plot, self.slider, self.controls,
                       self.overview, central):
            widget.show()

    def _available(self):
        """Width and height that the window can have"""
        size = self.screen().availableGeometry().size()
        return QSize(int(0.96 * size.width()), size.height() - 35)

    def _fixed_size(self):
        """Width and height needed besides the images in the strip

        This also sets the size of the overview.
        """
        layout = self.controls.layout_mode.currentIndex()
        available = self._available()
        height, width = self.position.image_shape
        aspect = width / height
        below = (self.plot.height() + SLIDER + 9
                 + self.statusBar().sizeHint().height())
        scrollbar = SLIDER + 3
        if layout == VERTICAL:
            size = round(controls.HEIGHT * aspect), controls.HEIGHT
            fixed = 6 + scrollbar, below + 6 + controls.HEIGHT + scrollbar
        elif layout == HORIZONTAL:
            h = min(round(controls.WIDTH / aspect),
                    available.height() - controls.HEIGHT - 40)
            size = min(round(h * aspect), controls.WIDTH), h
            fixed = 9 + controls.WIDTH + scrollbar, below + 6 + scrollbar
        else:
            h = available.height() - 40
            # Leave room for the controls
            w = min(round(h * aspect),
                    available.width() - controls.WIDTH - 20)
            size = w, h
            fixed = (9 + w + scrollbar,
                     below + 6 + controls.HEIGHT + scrollbar)
        self.overview.wanted = tuple(max(n, 200) for n in size)
        vertical = layout == VERTICAL
        self.overview.setMinimumWidth(min(self.overview.wanted[0], 600)
                                      if vertical else 200)
        self.overview.setMinimumHeight(controls.HEIGHT if vertical else 200)
        self.overview.setMaximumHeight(controls.HEIGHT if vertical
                                       else 16777215)
        self.overview.updateGeometry()
        return fixed

    def _adapt(self):
        """Reduce the zoom and context until images fit on the screen"""
        c, available = self.controls, self._available()
        fixed = self._fixed_size()

        def excess(zoom, context):
            size = Geometry(self.shape, self.shape, context,
                            len(self.channels)).size
            return [zoom * n + extra - limit for n, extra, limit in zip(
                size, fixed, (available.width(), available.height()))]

        def reduce_zoom():
            i = c.zoom.currentIndex()
            while i > 0 and max(excess(ZOOMS[i], self.context)) > 0:
                i -= 1
            with QSignalBlocker(c.zoom):
                c.zoom.setCurrentIndex(i)

        def reduce_context():
            while self.context and excess(self.zoom, self.context)[0] > 0:
                self.context -= 1
            with QSignalBlocker(c.context):
                c.context.setCurrentIndex(self.context)
            self.shift = int(np.clip(self.shift, -self.context,
                                     self.context))

        steps = [reduce_zoom, reduce_context]
        if c.layout_mode.currentIndex() != VERTICAL:
            steps.reverse()
        for step in steps:
            step()
        self._fit_window()

    def _fit_window(self):
        """Resize the window to fit the images, or as many as possible"""
        self._fixed_size()
        self._arranging = True
        self.strip.fit(self._geometry(), self.zoom)
        self._arranging = False
        if not self.isMaximized() and not self.isFullScreen():
            # Pass on the new sizes, which would otherwise only happen later
            layout = self.centralWidget().layout()
            layout.invalidate()
            layout.activate()
            self.centralWidget().updateGeometry()
            self.layout().invalidate()
            self.resize(self.sizeHint().boundedTo(self._available()))
        self._check_focus_mode()
        self.refresh_strip()

    def _change_layout(self):
        self._arrange()
        if self.controls.layout_mode.currentIndex() == OVERVIEW:
            self.controls.scroll_overview.setChecked(True)
        self._adapt()

    def _change_context(self, context):
        self.context = context
        self.shift = int(np.clip(self.shift, -context, context))
        self._fit_window()

    def _geometry(self):
        return Geometry(self.shape, self.shape, self.context,
                        len(self.channels))

    # Moving around

    def _load_position(self, index):
        position = self.experiment.load_position(
            self.experiment.positions[index])
        frames = position.frames
        if not len(frames):
            frames = np.arange(position.n_frames)
        if not len(frames) or not position.traps:
            raise BadFile('Position "{}" has no {} to show.'.format(
                position.name, 'traps' if len(frames) else 'time points'))
        self.position, self.position_index = position, index
        self.frames = frames
        self.trap_index, self.label, self.shift = 0, None, 0
        self.time = min(self.time, len(frames) - 1)
        self.norm.clear()
        self._scaled = None, None

        times = self.experiment.times
        times = (np.arange(1., len(frames) + 1) if times is None
                 else np.asarray(times[index], float)[frames])
        text = 'Time (min)'
        if self.experiment.times is None or not np.isfinite(times).all():
            times, text = np.arange(1., len(frames) + 1), 'Time point'
        elif times.max() > 600:
            times, text = times / 60, 'Time (hours)'
        self.times = times
        self.plot.setLabel('bottom', text)

        c = self.controls
        with QSignalBlocker(c.position), QSignalBlocker(self.slider), \
                QSignalBlocker(c.traps):
            c.position.setCurrentIndex(index)
            self.slider.setRange(0, len(frames) - 1)
            self.slider.setPageStep(max(len(frames) // 10, 1))
            self.slider.setValue(self.time)
            c.traps.clear()
            c.traps.addItems([''] * len(position.traps))
            c.traps.setCurrentRow(0)
        for i in range(len(position.traps)):
            self._update_trap_item(i)

    def change_position(self, index):
        if index == self.position_index:
            return
        try:
            if not (self.save_position() and self.save_experiment()):
                raise BadFile('Could not save the current position.')
            self._load_position(index)
        except (OSError, BadFile, KeyError) as err:
            with QSignalBlocker(self.controls.position):
                self.controls.position.setCurrentIndex(self.position_index)
            QMessageBox.critical(self, 'Change position', str(err))
            return
        self._show_trap()
        self._fit_window()
        self._overview_timer.start()

    def change_trap(self, index):
        if index < 0:
            return
        self.trap_index, self.label = index, None
        self._show_trap()
        self._overview_timer.start()

    def _show_trap(self):
        self.zoom_centre = None
        self._update_cells()
        self.refresh_strip()
        self.refresh_plot()

    def change_time(self, time):
        self.time = int(np.clip(time, 0, len(self.frames) - 1))
        self.shift = int(np.clip(self.shift, -self.time,
                                 len(self.frames) - 1 - self.time))
        self.zoom_centre = None
        with QSignalBlocker(self.slider):
            self.slider.setValue(self.time)
        self.refresh_strip()
        self.plot.set_time(self.times[self.time])
        if (self.controls.scroll_overview.isChecked()
                or not self.slider.isSliderDown()):
            self._overview_timer.start()

    def change_cell(self, label):
        """Make a cell active"""
        self.label, self.zoom_centre = label, None
        self._update_cells()
        self.refresh()

    def _cell_chosen(self, row):
        if 0 <= row < len(self.tracks.labels):
            self.change_cell(self.tracks.labels[row])

    def jump(self, trap, frame, label=None):
        """Show the specified trap, raw frame and cell"""
        time = np.flatnonzero(self.frames == frame)
        if not len(time):
            self.message('That time point is not available for display.')
            return
        self.shift = 0
        with QSignalBlocker(self.controls.traps):
            self.controls.traps.setCurrentRow(trap)
        self.trap_index, self.label = trap, label
        self.time = int(time[0])
        self._update_cells()
        self.change_time(self.time)
        self.refresh_plot()

    def jump_to_last_modified(self):
        found = [(when, i, frame) for i, trap
                 in enumerate(self.position.traps)
                 for frame, when in trap.modified.items()
                 if when > 0 and frame in self.frames]
        if not found:
            self.message('There are no modified time points.')
            return
        when, i, frame = max(found)
        cells = self.position.traps[i].cells.get(frame, {})
        self.jump(i, frame, next((label for label, cell in cells.items()
                                  if cell.modified >= when), None))

    def jump_to_curated(self, step):
        """Show the next frame marked as curated, or previous if negative"""
        found = sorted((trap, frame) for position, trap, frame
                       in self.experiment.marks.get('isCurated', ())
                       if position == self.position_index)
        here = self.trap_index, self.frame
        found = [item for item in found
                 if (item > here if step > 0 else item < here)]
        if found:
            self.jump(*found[0 if step > 0 else -1])
        else:
            self.message('There are no {} curated time points.'.format(
                'later' if step > 0 else 'earlier'))

    def jump_to_unfocused(self):
        for i, trap in enumerate(self.position.traps):
            for frame in self.frames.tolist():
                for label, cell in sorted(trap.cells.get(frame, {}).items()):
                    if np.isnan(cell.focus):
                        self.jump(i, frame, label)
                        return
        self.message('All cells have an assigned focus in this position.')

    # Lists

    def _update_trap_item(self, index):
        trap = self.position.traps[index]
        text = 'Trap {}'.format(index + 1)
        if trap.cells:
            text += ' [*]'
        if trap.selected:
            text += ' [+]'
        for name, flag in (('forCuration', ' [.]'), ('isCurated', ' [C]')):
            if any(item[:2] == (self.position_index, index)
                   for item in self.experiment.marks.get(name, ())):
                text += flag
        self.controls.traps.item(index).setText(text)

    def _update_cells(self):
        """Update everything that depends on the tracks of this trap"""
        self.tracks = Tracks(self.trap, self.frames)
        labels = self.tracks.labels
        if labels and self.label not in labels:
            # As in Matlab, the next cell takes the same place in the list
            later = [label for label in labels if label > (self.label or 0)]
            self.label = later[0] if later else labels[-1]
        elif not labels:
            self.label = None
        cells = self.controls.cells
        with QSignalBlocker(cells):
            if cells.count() != len(labels):
                cells.clear()
                cells.addItems([''] * len(labels))
            for i, label in enumerate(labels):
                cells.item(i).setText('Cell {}'.format(label))
            cells.setCurrentRow(
                labels.index(self.label) if labels else -1)

    # Drawing

    def refresh(self, *_):
        """Redraw everything after a change to cells or modes"""
        self.refresh_strip()
        self.refresh_overview()
        self.refresh_plot()

    def _colours(self):
        """Colour of each cell for the current mode"""
        mode, labels = self.mode, self.tracks.labels
        if mode in ('setactive', 'removeoutline', 'breaktracks'):
            return {label: track_colour(label) for label in labels}
        if mode in ('selectcells', 'selectlineages'):
            return {label: GREEN if label in self.trap.selected else RED
                    for label in labels}
        if mode in ('setdaughter', 'unsetdaughter'):
            mothers = self.trap.mothers
            return {label: MOTHER if label == self.label else DAUGHTER
                    if self.label and mothers.get(label) == self.label
                    else UNRELATED for label in labels}
        return {label: ACTIVE if label == self.label else BLUE
                for label in labels}

    def _load_images(self, channel, frames):
        """Images of the current trap, scaled for display, by frame"""
        try:
            images = self.cache.trap(self.position, channel, self.trap_index,
                                     frames)
        except IMAGE_ERRORS as err:
            self.message('Cannot load images: {}'.format(err))
            return {frame: np.zeros(self.shape) for frame in frames}
        images = scale(images, *self.cache.limits(self.position, channel,
                                                  self.trap_index))
        if channel in self.norm:
            images = scale(images, *self.norm[channel])
        return dict(zip(frames, BRIGHTNESS * images))

    def _update_zoom(self):
        g, cell = self.geometry, None
        g.zoomed = None
        if self.controls.zoom_active.isChecked():
            g.zoomed = self.context + self.shift
            if self.zoom_centre is None:
                cell = self.trap.cell(self.edit_frame, self.label)
                self.zoom_centre = (
                    tuple((n - 1) / 2 for n in self.shape) if cell is None
                    else tuple(cell.centre))
            g.zoom_centre = self.zoom_centre

    def refresh_strip(self, *_):
        if self._arranging:
            return
        g = self.geometry = self._geometry()
        self._arranging = True
        self.strip.fit(g, self.zoom)
        self._arranging = False
        self._update_zoom()

        focusing, sections = self.annotating_focus, self.focus_channels
        picker = None
        if focusing:
            picker = FocusPicker(g, len(sections))
            if not picker.fits:
                self.message('There is not enough space to annotate focus. '
                             'Enlarge the window or show more channels.')
                focusing, picker = False, None
        self.picker = picker

        times = {column: self.time + column - self.context
                 for column in range(2 * self.context + 1)}
        if focusing:  # make room for the picker
            del times[self.context - 1]
            for column in range(self.context - 1):
                times[column] += 1
        frames = {column: int(self.frames[time])
                  for column, time in times.items()
                  if 0 <= time < len(self.frames)}

        show = self.controls.outlines.isChecked()
        self.colours = self._colours()
        dragging = not focusing and self._can_drag()
        strip = g.background()
        for row, channel in enumerate(self.channels):
            images = self._load_images(channel, sorted(set(frames.values())))
            section = (sections.index(channel) if channel in sections
                       else None)
            for column, frame in frames.items():
                outlines = []
                if show and not (focusing and column != self.context):
                    skip = (self.label if dragging
                            and column == self.context + self.shift else None)
                    outlines = [
                        Outline(cell.outline(self.shape),
                                self._focus_colour(label, cell, section)
                                if focusing else self.colours[label],
                                cell.autogen and not focusing)
                        for label, cell in self.trap.cells.get(
                            frame, {}).items() if label != skip]
                g.place(strip, g.draw(images[frame], outlines, column),
                        column, row)
        if focusing:
            self._draw_picker(strip)
        self.strip.show_strip(strip, self._lineage_arrows(times)
                              if show and not focusing else ())
        self._show_handles(dragging)
        self.controls.cache_group.setTitle('Image cache ({} MB)'.format(
            round(self.cache.n_bytes / 1e6)))

    def _focus_colour(self, label, cell, section):
        if label == self.label:
            return focus_colour(section, cell.focus, len(self.focus_channels))
        return NO_FOCUS if np.isnan(cell.focus) else HAS_FOCUS

    def _draw_picker(self, strip):
        cell = self.trap.cell(self.frame, self.label)
        images = [self._load_images(channel, [self.frame])[self.frame]
                  for channel in self.focus_channels]
        if cell is None:
            self.picker.draw(strip, images,
                             [(n - 1) / 2 for n in self.shape], np.nan)
        else:
            self.picker.draw(strip, images, cell.centre, cell.focus)

    def _lineage_arrows(self, times):
        if not self.controls.arrows.isChecked():
            return []
        g, arrows = self.geometry, []
        for (time, mother), daughter in self.tracks.daughters.items():
            column = time - self.time + self.context
            if column not in times or column == g.zoomed:
                continue
            cells = self.trap.cells[int(self.frames[time])]
            if mother not in cells:
                continue
            ends = np.array([cells[mother].centre, cells[daughter].centre])
            if self._visible(ends, column).all():
                for row in range(len(self.channels)):
                    arrows.append((*g.to_strip(ends, column, row),
                                   self.colours[mother]))
        return arrows

    def _visible(self, points, column):
        """Whether each point is within the visible part of an image"""
        inside = self.geometry.to_strip(points, column)
        start = np.array(self.geometry.origin(column, 0))
        return ((inside >= start)
                & (inside <= start + self.geometry.tile[::-1])).all(axis=1)

    def refresh_plot(self, *_):
        c = self.controls
        if not c.refresh_tracks.isChecked():
            return

        def marked(name):
            return [self.times[i] for i, frame in enumerate(self.frames)
                    if (self.position_index, self.trap_index, int(frame))
                    in self.experiment.marks.get(name, ())]

        self.plot.draw(
            c.track_mode.currentText(), self.trap, self.tracks, self.frames,
            self.times, self._colours(), self.shape, self.label,
            c.orphans.isChecked(), marked('isCurated'),
            marked('forCuration'))
        self.plot.set_time(self.times[self.time])

    def refresh_overview(self, *_):
        self._overview_timer.stop()
        c = self.controls
        if not c.update_overview.isChecked():
            return
        from_cache = c.overview_from_cache.isChecked()
        key = from_cache, self.overview_channel, self.frame
        if key != self._scaled[0]:
            load = self.cache.mosaic if from_cache else self.cache.whole
            try:
                image = load(self.position, self.overview_channel, self.frame)
                limits = quantile_limits(image[image > 0] if from_cache
                                         else image)
                image = BRIGHTNESS * scale(image.astype('float32'), *limits)
            except IMAGE_ERRORS as err:
                self.message('Cannot load images: {}'.format(err))
                image = np.zeros(self.position.image_shape, dtype='float32')
            self._scaled = key, image
        image = self._scaled[1]
        centres = (self.position.centres[self.frame]
                   if self.position.has_traps else None)
        rgb = draw_overview(image, centres, self.shape, self.trap_index)
        if c.outlines.isChecked():
            for i, trap in enumerate(self.position.traps):
                centre = None if centres is None else centres[i]
                if centre is None or np.isfinite(centre).all():
                    draw_overview_cells(
                        rgb, image, trap.cells.get(self.frame, {}),
                        trap.selected, self.shape, centre)
        self.overview.show_image(rgb)

    def _show_outlines(self):
        self.refresh_strip()
        self.refresh_overview()

    def _zoom_to_active(self):
        self.zoom_centre = None
        self.refresh_strip()

    # Editing

    def _edit(self, function, *args, **kwargs):
        """Change the current trap, then update the display

        Returns:
            True unless the change was not possible.
        """
        try:
            function(self.trap, *args, **kwargs)
        except EditError as err:
            self.message(str(err))
            return False
        except ValueError as err:
            self.message('Cannot make this change: {}'.format(err))
            return False
        self.statusBar().clearMessage()
        self.unsaved_position = True
        self._update_cells()
        self._update_trap_item(self.trap_index)
        self.refresh()
        return True

    def click(self, position, right=False):
        """Respond to a click at a (x, y) position in the strip"""
        found = self.geometry.locate(position)
        if found is None:
            return
        column, row = found
        if self.annotating_focus and self.picker:
            self._click_focus(position, column, row)
            return
        time = self.time + column - self.context
        if not 0 <= time < len(self.frames):
            return
        frame = int(self.frames[time])
        point = self.geometry.to_image(position, column, row)
        nearest = self.trap.nearest(frame, point)
        if right:
            self._right_click(nearest, column)
        else:
            self._left_click(nearest, column, frame, point)

    def _right_click(self, nearest, column):
        mode = self.mode
        if nearest is None:
            return
        if mode == 'selectcells':
            self._edit(lambda trap: trap.selected.discard(nearest))
            return
        if mode == 'selectlineages':
            self._edit(lambda trap: trap.selected.difference_update(
                edits.descendants(trap, nearest)))
            return
        if mode in ('setactive', 'editoutline'):
            self.shift = column - self.context
        with QSignalBlocker(self.controls.mode):
            self.mode = NEXT_MODE.get(mode, mode)
        self.change_cell(nearest)

    def _left_click(self, nearest, column, frame, point):
        mode, label, trap = self.mode, self.label, self.trap
        if mode == 'setactive':
            return
        if mode == 'addcell' or (mode == 'addoutline' and label is None):
            new = edits.new_label(trap)
            if self._add(frame, new, point) and label is None:
                self.change_cell(new)
            return
        if label is None:
            self.message('There are no cells in this trap.')
            return
        if mode == 'editoutline':
            if (self.controls.outline_mode.currentIndex() == MORPH
                    or column != self.context + self.shift):
                self._edit(edits.morph, frame, label, point, self.shape,
                           self.cartesian)
            return
        if mode == 'addoutline':
            self._add(frame, label, point)
            return
        if nearest is None:
            return
        if mode == 'removeoutline':
            self._edit(edits.remove_outline, frame, nearest)
        elif mode == 'removecell':
            if nearest == label:
                self._edit(edits.remove_cell, label)
            else:
                self.message('Only the active cell can be removed. Click on '
                             'an active outline to remove that cell.')
        elif mode == 'swaptracks':
            if nearest != label:
                self._edit(edits.join_tracks, frame, label, nearest)
        elif mode == 'breaktracks':
            self._edit(edits.break_track, frame, nearest)
        elif mode == 'selectcells':
            self._edit(lambda trap: trap.selected.add(nearest))
        elif mode == 'selectlineages':
            self._edit(lambda trap: trap.selected.update(
                edits.descendants(trap, nearest)))
        elif mode == 'setdaughter':
            self._edit(edits.set_mother, nearest, label)
        elif mode == 'unsetdaughter':
            self._edit(edits.set_mother, nearest, None)

    def _add(self, frame, label, point):
        """Add an outline, returning whether anything has changed"""
        how = edits.ADD_MODES[self.controls.add_mode.currentIndex()]
        added = []
        return self._edit(lambda trap: added.append(edits.add_outline(
            trap, frame, label, point, self.shape, how, self.cartesian,
            set(self.frames.tolist())))) and added[0]

    def _click_focus(self, position, column, row):
        if column == self.context - 1:
            if self.trap.cell(self.frame, self.label) is None:
                self.message('The active cell is not present at this time '
                             'point.')
                return
            focus = self.picker.pick(position[1])
            if focus is None:
                return
            self._edit(edits.set_focus, self.frame, self.label, focus)
            cells = self.trap.cells[self.frame]
            remaining = [label for label in sorted(cells)
                         if np.isnan(cells[label].focus)]
            if remaining:
                self.change_cell(remaining[0])
        elif column == self.context:
            nearest = self.trap.nearest(self.frame, self.geometry.to_image(
                position, column, row))
            if nearest is not None:
                self.change_cell(nearest)

    def _click_overview(self, point):
        if self.position.has_traps:
            distance = np.hypot(*(self.position.centres[self.frame]
                                  - point).T)
            if np.isfinite(distance).any():
                self.controls.traps.setCurrentRow(
                    int(np.nanargmin(distance)))

    def copy_outline(self, step):
        """Copy the outline of the active cell from an adjacent frame"""
        time = self.time + step
        if 0 <= time < len(self.frames):
            self._edit(edits.copy_outline, int(self.frames[time]), self.frame,
                       self.label)
        else:
            self.message('There is no {} time point.'.format(
                'next' if step > 0 else 'previous'))

    def change_knots(self, index):
        """Resample the active outline using an item from the menu"""
        with QSignalBlocker(self.controls.knots):
            self.controls.knots.setCurrentIndex(index)
        if index > 0:
            self._edit(edits.set_knots, self.edit_frame, self.label,
                       KNOTS[index - 1], self.shape, self.cartesian)

    # Dragging handles

    def _can_drag(self):
        """Whether the active outline is to have handles"""
        c = self.controls
        if (self.mode != 'editoutline' or not c.outlines.isChecked()
                or c.outline_mode.currentIndex() == MORPH):
            return False
        cell = self.trap.cell(self.edit_frame, self.label)
        return cell is not None and len(cell.radii) > 2 and (
            self._drag is not None or self._visible(
                to_points(cell.centre, cell.radii, cell.angles),
                self.context + self.shift).any())

    def _rectangle(self, points):
        """Corners and handle for reshaping, with the handle within reach"""
        corners, handle = bounding_rectangle(points)
        middle, size = points.mean(axis=0), np.array(self.geometry.size)
        for factor in (1, -1, .6, -.6):
            moved = middle + factor * (handle - middle)
            position = self.geometry.to_strip(moved,
                                              self.context + self.shift)
            if ((position > 3) & (position < size - 3)).all():
                return corners, moved
        return corners, handle

    def _show_handles(self, show=True, corners=None, handle=None):
        if not show:
            self.strip.show_handles()
            return
        cell = self.trap.cell(self.edit_frame, self.label)
        points = to_points(cell.centre, cell.radii, cell.angles)
        if self.controls.outline_mode.currentIndex() == DRAG_CONTOUR:
            corners, handle = points, cell.centre
        elif corners is None:
            corners, handle = self._rectangle(points)
        g, column = self.geometry, self.context + self.shift
        outline = np.stack(curve(cell.centre, cell.radii, cell.angles,
                                 cell.cartesian), axis=1)
        self.strip.show_handles(
            g.to_strip(handle, column), g.to_strip(corners, column),
            g.to_strip(outline, column),
            [g.origin(column, row)[1] - g.origin(column, 0)[1]
             for row in range(g.n_channels)])

    def _drag_handle(self, index, position, row):
        frame, label = self.edit_frame, self.label
        contour = self.controls.outline_mode.currentIndex() == DRAG_CONTOUR
        if self._drag is None:
            cell = self.trap.cell(frame, label)
            points = to_points(cell.centre, cell.radii, cell.angles)
            self._drag = (cell.centre, points) + self._rectangle(points)
        centre, points, corners, handle = self._drag
        shape = np.array(self.shape)
        to = np.clip(self.geometry.to_image(
            position, self.context + self.shift, row), -shape, 2 * shape)
        if contour:
            if index < 0:
                centre = to
            else:
                points = points.copy()
                points[index] = to
        else:
            modifiers = QApplication.keyboardModifiers()
            if index >= 0:
                move = stretch(points, corners, index, to)
            elif modifiers & (Qt.KeyboardModifier.ControlModifier
                              | Qt.KeyboardModifier.AltModifier):
                def move(p):
                    return p + to - handle
            else:
                move = rotate_and_scale(points, handle, to)
            centre, points, corners, handle = map(
                move, (np.asarray(centre), points, corners, handle))
        try:
            edits.set_outline(self.trap, frame, label, centre,
                              *from_points(points, centre), self.shape,
                              self.cartesian)
        except ValueError:
            return  # such as when knots coincide, so wait for the next move
        self.unsaved_position = True
        self._show_handles(True, corners, handle)

    def _drop_handle(self):
        self._drag = None
        self._update_cells()
        self.refresh()

    # Display options

    def _check_focus_mode(self):
        c = self.controls.focus_mode
        available = bool(self.focus_channels)
        if not available:
            c.setChecked(False)
        c.setEnabled(available)

    def choose_channels(self):
        found = choose_items(self, 'Pick channels to display',
                             self.experiment.channels, self.channels, True)
        if found:
            self.show_channels(found)

    def show_channels(self, channels):
        self.channels = list(channels)
        self._fit_window()

    def choose_overview_channel(self):
        found = choose_items(self, 'Pick a pos channel to display',
                             self.experiment.channels,
                             [self.overview_channel])
        if found:
            self.overview_channel = found[0]
            self.refresh_overview()

    def auto_norm(self):
        channel = self.channels[0]
        if len(self.channels) > 1:
            found = choose_items(self, 'Pick channel to normalise',
                                 self.channels, [channel])
            if not found:
                return
            channel = found[0]
        try:
            image = self.cache.trap(self.position, channel, self.trap_index,
                                    [self.frame])
        except IMAGE_ERRORS as err:
            self.message('Cannot load images: {}'.format(err))
            return
        image = scale(image, *self.cache.limits(self.position, channel,
                                                self.trap_index))
        self.norm[channel] = quantile_limits(image, extrapolate=True)
        self.refresh_strip()

    def adjust_norm(self):
        dialog = NormDialog(self, self.channels, self.norm,
                            self.refresh_strip)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    # Image cache

    def _run(self, text, steps, total):
        """Run a generator with a progress bar, returning if it finished"""
        try:
            with progress(self, text, total) as update:
                for i, _ in enumerate(steps):
                    if not update(i + 1):
                        steps.close()
                        return False
        except IMAGE_ERRORS as err:
            QMessageBox.critical(self, text, str(err))
            return False
        return True

    def preload(self):
        steps = (n for channel in self.channels for n
                 in self.cache.preload(self.position, channel, self.frames))
        self._run('Preloading images...', steps,
                  len(self.channels) * len(self.frames))
        self.refresh_strip()

    def clear_cache(self):
        self.cache.clear()
        self._scaled = None, None
        self.refresh()

    def _choose_folder(self, title, folder):
        folder = QFileDialog.getExistingDirectory(self, title, str(folder))
        return Path(folder) if folder else None

    def create_cache(self):
        """Choose a new folder for saving images"""
        folder = self._choose_folder('Create local image cache',
                                     self.cache.folder.parent)
        if folder is None:
            return
        label = folder / CACHE_LABEL
        if label.exists() and QMessageBox.question(
                self, 'Create local image cache', 'This folder already has '
                'an image cache. Overwrite it?'
                ) != QMessageBox.StandardButton.Yes:
            return
        try:
            label.write_text(self.experiment.id + '\n')
        except OSError as err:
            QMessageBox.critical(self, 'Create local image cache', str(err))
            return
        self.cache.use_folder(folder)
        self.message('Images can now be saved to {}'.format(folder))

    def load_cache(self):
        """Use images previously saved to another folder"""
        folder = self._choose_folder('Load local image cache',
                                     self.cache.folder.parent)
        if folder is None:
            return
        label = folder / CACHE_LABEL
        if not label.exists():
            text = 'This folder does not have an image cache.'
        elif label.read_text().strip() != self.experiment.id:
            text = 'This image cache is for a different experiment.'
        else:
            self.cache.use_folder(folder)
            self.clear_cache()
            return
        QMessageBox.critical(self, 'Load local image cache', text)

    def save_cache(self):
        """Save images for the current position and channels"""
        steps = (n for channel in self.channels
                 for n in self.cache.save(self.position, channel))
        if self._run('Saving images...', steps,
                     len(self.channels) * len(self.position.frames)):
            self.message('Images saved to {}'.format(self.cache.folder))
        self.refresh_strip()

    # Annotation

    def mark(self, name, value):
        """Set or remove a mark for the current trap and time point"""
        marks = self.experiment.marks.setdefault(name, set())
        item = self.position_index, self.trap_index, self.frame
        (marks.add if value else marks.discard)(item)
        self.unsaved_experiment = True
        self._update_trap_item(self.trap_index)
        self.refresh_plot()

    def _choose_stack_folder(self):
        label = self.controls.stack_folder
        folder = self._choose_folder('Save stacks to', label.text())
        if folder:
            label.setText(str(folder))

    def save_stack(self):
        c = self.controls
        try:
            path = export_stack(self.cache, self.position,
                                c.stack_channel.currentText(), self.frame,
                                self.trap_index, c.stack_folder.text())
        except IMAGE_ERRORS as err:
            QMessageBox.critical(self, 'Save stack', str(err))
        else:
            self.message('Saved {}'.format(path))

    # Saving

    def save_position(self, force=False):
        """Save if there are changes, returning False if this fails"""
        if self.unsaved_position or force:
            return self._save('unsaved_position',
                              self.experiment.save_position, self.position)
        return True

    def save_experiment(self, force=False):
        """Save if there are changes, returning False if this fails"""
        if self.unsaved_experiment or force:
            return self._save('unsaved_experiment', self.experiment.save)
        return True

    def _save(self, flag, function, *args):
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            function(*args)
        except OSError as err:
            self.message('Saving failed: {}'.format(err))
            self.error = err
            return False
        finally:
            QApplication.restoreOverrideCursor()
        setattr(self, flag, False)
        self.message('Saved')
        return True

    def closeEvent(self, event):
        saved = self.save_position()
        if not (self.save_experiment() and saved):
            choice = QMessageBox.critical(
                self, 'Saving failed', '{}\n\nClose the window and lose any '
                'changes?'.format(self.error),
                QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if choice != QMessageBox.StandardButton.Discard:
                event.ignore()
                return
        self._overview_timer.stop()
        self.cache.reader.close()
        super().closeEvent(event)
