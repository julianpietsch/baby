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
"""Control panel for curation, laid out as in the Matlab GUI"""
from qtpy.QtCore import QSize, Qt
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QGroupBox,
                            QHBoxLayout, QLabel, QListWidget, QPushButton,
                            QSizePolicy, QTabWidget, QVBoxLayout, QWidget)

from .trackplot import TrackPlot

WIDTH, HEIGHT = 500, 370

#: Name, description and shortcut of each action for clicks
MODES = (
    ('setactive', '<no action> / set active', 's'),
    ('editoutline', 'Edit outline / set active', 'e'),
    ('addoutline', 'Add outline / set active', 'a'),
    ('addcell', 'Add new cell / set active', 'A'),
    ('removeoutline', 'Remove outline / set active', 'x'),
    ('removecell', 'Remove cell / set active', 'X'),
    ('swaptracks', 'Join tracks / set active', 'q'),
    ('breaktracks', 'Break tracks / set active', 'd'),
    ('selectcells', 'Select / deselect cells', 'z'),
    ('selectlineages', 'Select / deselect lineages', 'Z'),
    ('setdaughter', 'Set daughter / set active', 'g'),
    ('unsetdaughter', 'Unset daughter / set active', 'G'))
OUTLINE_MODES = ('Morph to click (1)', 'Drag contour (2)',
                 'Drag rectangle (3)')
ADD_MODES = ('Best guess (b)', 'Add as bud (B)', 'Add as rod (r)')
KNOTS = (4, 6, 8, 10, 12, 16)
LAYOUTS = ('Vertical layout', 'Horizontal layout', 'Large overview')
ZOOMS = (0.5, 0.6, 0.7, 1, 1.5, 2, 2.5, 3, 4, 5)
MAX_CONTEXT = 8
TRACK_SIZES = {'Small': 50, 'Medium': 100, 'Large': 200}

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


def _button(text):
    button = QPushButton(text)
    button.setSizePolicy(QSizePolicy.Policy.Ignored,
                         QSizePolicy.Policy.Fixed)
    # A click leaves the focus, and so the space bar, where it was
    button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    return button


def _checkbox(text, checked=False):
    checkbox = QCheckBox(text)
    checkbox.setChecked(checked)
    checkbox.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    return checkbox


def _menu(items):
    menu = QComboBox()
    menu.addItems([str(item) for item in items])
    menu.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    menu.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    return menu


def _list():
    widget = QListWidget()
    widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    widget.setUniformItemSizes(True)
    widget.setMinimumHeight(20)
    return widget


def _fill(layout, items, height=None):
    """Add widgets, each optionally in a tuple with its stretch"""
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    for item in items:
        widget, stretch = item if isinstance(item, tuple) else (item, 0)
        if height:
            widget.setFixedHeight(height)
        layout.addWidget(widget, stretch)
    return layout


def _row(*items, height=23):
    row = QWidget()
    _fill(QHBoxLayout(row), items, height)
    return row


def _group(title, *items):
    group = QGroupBox(title)
    _fill(QHBoxLayout(group), [(item, 1) for item in items], 23)
    group.layout().setContentsMargins(3, 3, 3, 3)
    group.setFixedHeight(44)
    return group


class ControlPanel(QWidget):
    """The controls, without any behaviour"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(STYLE)
        self.setFixedSize(WIDTH, HEIGHT)
        self.tabs = QTabWidget()
        self.tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for name, items in (('Navigate', self._navigate()),
                            ('Options', self._options()),
                            ('Annotate', self._annotate())):
            page = QWidget()
            _fill(QVBoxLayout(page), items)
            page.layout().setContentsMargins(3, 3, 3, 3)
            if name != 'Navigate':
                page.layout().addStretch(1)
            self.tabs.addTab(page, name)
        left = QWidget()
        _fill(QVBoxLayout(left), self._edit())
        _fill(QHBoxLayout(self), [(left, 1), (self.tabs, 1)])

    def sizeHint(self):
        return QSize(WIDTH, HEIGHT)

    def _edit(self):
        self.mode = _list()
        self.mode.addItems(['{} ({})'.format(text, key)
                            for _, text, key in MODES])
        self.mode.setCurrentRow(0)
        self.outline_mode = _menu(OUTLINE_MODES)
        self.add_mode = _menu(ADD_MODES)
        self.copy_previous = _button('prev (C)')
        self.copy_next = _button('next (c)')
        self.reset = _button('Reset outline to segmented')
        self.outlines = _checkbox('Show outlines (f)', True)
        self.zoom_active = _checkbox('Zoom to active (w)')
        self.knots = _menu(('default',) + KNOTS)
        self.save_position = _button('Save position')
        self.save_experiment = _button('Save experiment')
        return [
            bold('Left/right click actions:'),
            (self.mode, 1),
            _row((bold('Edit mode:'), 2), (self.outline_mode, 3)),
            _row((bold('Add mode:'), 2), (self.add_mode, 3)),
            _row((bold('Copy from:'), 4), (self.copy_previous, 3),
                 (self.copy_next, 3)),
            self.reset,
            _row((self.outlines, 1), (self.zoom_active, 1), height=18),
            _row((bold('Number of knots:'), 3), (self.knots, 2)),
            _row((self.save_position, 1), (self.save_experiment, 1),
                 height=27)]

    def _navigate(self):
        self.position = _menu(())
        self.traps = _list()
        self.cells = _list()
        self.last_modified = _button('Jump to last modified...')
        self.preload = _button('Preload...')
        self.clear = _button('Clear...')
        self.create_cache = _button('Create...')
        self.load_cache = _button('Load...')
        self.save_cache = _button('Save...')
        self.cache_group = _group('Image cache', self.preload, self.clear)
        return [self.position, (self.traps, 1), (self.cells, 1),
                self.last_modified, self.cache_group,
                _group('Local image cache', self.create_cache,
                       self.load_cache, self.save_cache)]

    def _options(self):
        self.layout_mode = _menu(LAYOUTS)
        self.zoom = _menu('{:.1f}x zoom'.format(zoom) for zoom in ZOOMS)
        self.context = _menu('+{0}/-{0} context time points'.format(n)
                             for n in range(MAX_CONTEXT + 1))
        self.channels = _button('Trap channels...')
        self.overview_channel = _button('Pos channel...')
        self.auto_norm = _button('Auto norm...')
        self.adjust_norm = _button('Adjust norm...')
        self.track_mode = _menu(TrackPlot.MODES)
        self.track_size = _menu(TRACK_SIZES)
        self.update_overview = _checkbox('Update pos image', True)
        self.scroll_overview = _checkbox('Scroll pos image')
        self.overview_from_cache = _checkbox('Make pos image from cache')
        self.reverse_space = _checkbox('Reverse space bar (R)')
        self.orphans = _checkbox('Display orphan tracks (o)', True)
        self.arrows = _checkbox('Display lineage arrows (l)', True)
        self.refresh_tracks = _checkbox('Refresh track plot (T)', True)
        self.cartesian = _checkbox('Use cartesian spline')
        checkboxes = [self.update_overview, self.scroll_overview,
                      self.overview_from_cache, self.reverse_space,
                      self.orphans, self.arrows, self.refresh_tracks,
                      self.cartesian]
        for checkbox in checkboxes:
            checkbox.setFixedHeight(15)
        for menu in (self.layout_mode, self.zoom, self.context):
            menu.setFixedHeight(22)
        return [self.layout_mode, self.zoom, self.context,
                _row((self.channels, 1), (self.overview_channel, 1)),
                _row((self.auto_norm, 1), (self.adjust_norm, 1)),
                _group('Track display options', self.track_mode,
                       self.track_size), *checkboxes]

    def _annotate(self):
        self.stack_folder = QLabel()
        self.stack_folder.setWordWrap(True)
        self.stack_folder.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        QSizePolicy.Policy.Preferred)
        self.change_folder = _button('Change...')
        self.stack_channel = _menu(())
        self.save_stack = _button('Save stack...')
        self.mark = {}
        rows = []
        for name, text in (('forCuration', 'for curation.'),
                           ('isCurated', 'as curated.')):
            self.mark[name] = _button('Mark'), _button('Unmark')
            rows.append(_row((self.mark[name][0], 5), (bold('/'), 1),
                             (self.mark[name][1], 5), (bold(text), 7)))
        self.previous_curated = _button('Prev')
        self.next_curated = _button('Next')
        self.focus_mode = _checkbox('Focus annotation mode')
        self.next_unfocused = _button('Next with unassigned focus (n)...')
        self.select_lineages = _button('Select all lineages')
        self.unselect_all = _button('Unselect all')
        folder = _row((self.stack_folder, 1), self.change_folder, height=None)
        self.change_folder.setFixedWidth(60)
        folder.setFixedHeight(42)
        return [bold('Save stacks to:'), folder,
                _row((self.stack_channel, 1), (self.save_stack, 1)), *rows,
                _row((self.previous_curated, 5), (bold('/'), 1),
                     (self.next_curated, 5), (bold('curated.'), 7)),
                self.focus_mode, self.next_unfocused,
                _group('Cell selection for this trap', self.select_lineages,
                       self.unselect_all)]
