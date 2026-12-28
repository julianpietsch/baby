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
from qtpy.QtWidgets import (QHBoxLayout, QLabel, QSizePolicy, QTabWidget,
                            QVBoxLayout, QWidget)

from .trackplot import TrackPlot
from .widgets import (STYLE, bold, button, checkbox, fill, group, item_list,
                      menu, row)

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
            fill(QVBoxLayout(page), items)
            page.layout().setContentsMargins(3, 3, 3, 3)
            if name != 'Navigate':
                page.layout().addStretch(1)
            self.tabs.addTab(page, name)
        left = QWidget()
        fill(QVBoxLayout(left), self._edit())
        fill(QHBoxLayout(self), [(left, 1), (self.tabs, 1)])

    def sizeHint(self):
        return QSize(WIDTH, HEIGHT)

    def _edit(self):
        self.mode = item_list()
        self.mode.addItems(['{} ({})'.format(text, key)
                            for _, text, key in MODES])
        self.mode.setCurrentRow(0)
        self.outline_mode = menu(OUTLINE_MODES)
        self.add_mode = menu(ADD_MODES)
        self.copy_previous = button('prev (C)')
        self.copy_next = button('next (c)')
        self.reset = button('Reset outline to segmented')
        self.outlines = checkbox('Show outlines (f)', True)
        self.zoom_active = checkbox('Zoom to active (w)')
        self.knots = menu(('default',) + KNOTS)
        self.save_position = button('Save position')
        self.save_experiment = button('Save experiment')
        return [
            bold('Left/right click actions:'),
            (self.mode, 1),
            row((bold('Edit mode:'), 2), (self.outline_mode, 3)),
            row((bold('Add mode:'), 2), (self.add_mode, 3)),
            row((bold('Copy from:'), 4), (self.copy_previous, 3),
                (self.copy_next, 3)),
            self.reset,
            row((self.outlines, 1), (self.zoom_active, 1), height=18),
            row((bold('Number of knots:'), 3), (self.knots, 2)),
            row((self.save_position, 1), (self.save_experiment, 1),
                height=27)]

    def _navigate(self):
        self.position = menu(())
        self.traps = item_list()
        self.cells = item_list()
        self.last_modified = button('Jump to last modified...')
        self.preload = button('Preload...')
        self.clear = button('Clear...')
        self.create_cache = button('Create...')
        self.load_cache = button('Load...')
        self.save_cache = button('Save...')
        self.cache_group = group('Image cache', self.preload, self.clear)
        return [self.position, (self.traps, 1), (self.cells, 1),
                self.last_modified, self.cache_group,
                group('Local image cache', self.create_cache,
                      self.load_cache, self.save_cache)]

    def _options(self):
        self.layout_mode = menu(LAYOUTS)
        self.zoom = menu('{:.1f}x zoom'.format(zoom) for zoom in ZOOMS)
        self.context = menu('+{0}/-{0} context time points'.format(n)
                            for n in range(MAX_CONTEXT + 1))
        self.channels = button('Trap channels...')
        self.overview_channel = button('Pos channel...')
        self.auto_norm = button('Auto norm...')
        self.adjust_norm = button('Adjust norm...')
        self.track_mode = menu(TrackPlot.MODES)
        self.track_size = menu(TRACK_SIZES)
        self.shuffle_colours = button('Shuffle track colours')
        self.shuffle_colours.setFixedHeight(20)
        self.update_overview = checkbox('Update pos image', True)
        self.scroll_overview = checkbox('Scroll pos image')
        self.overview_from_cache = checkbox('Make pos image from cache')
        self.reverse_space = checkbox('Reverse space bar (R)')
        self.orphans = checkbox('Display orphan tracks (o)', True)
        self.arrows = checkbox('Display lineage arrows (l)', True)
        self.refresh_tracks = checkbox('Refresh track plot (T)', True)
        self.cartesian = checkbox('Use cartesian spline')
        checkboxes = [self.update_overview, self.scroll_overview,
                      self.overview_from_cache, self.reverse_space,
                      self.orphans, self.arrows, self.refresh_tracks,
                      self.cartesian]
        for widget in checkboxes:
            widget.setFixedHeight(15)
        for widget in (self.layout_mode, self.zoom, self.context):
            widget.setFixedHeight(22)
        return [self.layout_mode, self.zoom, self.context,
                row((self.channels, 1), (self.overview_channel, 1)),
                row((self.auto_norm, 1), (self.adjust_norm, 1)),
                group('Track display options', self.track_mode,
                      self.track_size), self.shuffle_colours, *checkboxes]

    def _annotate(self):
        self.stack_folder = QLabel()
        self.stack_folder.setWordWrap(True)
        self.stack_folder.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        QSizePolicy.Policy.Preferred)
        self.change_folder = button('Change...')
        self.stack_channel = menu(())
        self.save_stack = button('Save stack...')
        self.mark = {}
        rows = []
        for name, text in (('forCuration', 'for curation.'),
                           ('isCurated', 'as curated.')):
            self.mark[name] = button('Mark'), button('Unmark')
            rows.append(row((self.mark[name][0], 5), (bold('/'), 1),
                            (self.mark[name][1], 5), (bold(text), 7)))
        self.previous_curated = button('Prev')
        self.next_curated = button('Next')
        self.focus_mode = checkbox('Focus annotation mode')
        self.next_unfocused = button('Next with unassigned focus (n)...')
        self.select_lineages = button('Select all lineages')
        self.unselect_all = button('Unselect all')
        folder = row((self.stack_folder, 1), self.change_folder, height=None)
        self.change_folder.setFixedWidth(60)
        folder.setFixedHeight(42)
        return [bold('Save stacks to:'), folder,
                row((self.stack_channel, 1), (self.save_stack, 1)), *rows,
                row((self.previous_curated, 5), (bold('/'), 1),
                    (self.next_curated, 5), (bold('curated.'), 7)),
                self.focus_mode, self.next_unfocused,
                group('Cell selection for this trap', self.select_lineages,
                      self.unselect_all)]
