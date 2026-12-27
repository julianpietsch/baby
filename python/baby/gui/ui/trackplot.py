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
"""Plot of the tracks in a trap"""
import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import Qt

from ..model.edits import volume

GREY, DARK_GREY = (128, 128, 128), (102, 102, 102)
CURATED, FOR_CURATION = (0, 255, 0), (204, 128, 0)
AXIS_HEIGHT = 45


class TrackPlot(pg.PlotWidget):
    """Shows tracks, volumes of daughters or vertical locations over time"""
    MODES = ('Standard', 'Daughter areas', 'Vertical location')

    def __init__(self, parent=None):
        super().__init__(parent, background='w', enableMenu=False)
        item = self.getPlotItem()
        item.hideButtons()
        item.setMouseEnabled(False, False)
        item.hideAxis('left')
        axis = item.getAxis('bottom')
        axis.setPen('k')
        axis.setTextPen('k')
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.marker = pg.InfiniteLine(angle=90, pen=pg.mkPen(GREY, width=1))
        self.set_height(50)

    def wheelEvent(self, event):
        event.ignore()

    def set_height(self, height):
        self.setFixedHeight(height + AXIS_HEIGHT)

    def set_time(self, time):
        self.marker.setPos(time)

    def draw(self, mode, trap, tracks, frames, times, colours, shape,
             label=None, orphans=True, curated=(), for_curation=()):
        """Redraw everything except the marker for the current time

        Args:
            mode: One of `MODES`.
            trap: The `Trap`.
            tracks: Its `Tracks` for these frames.
            frames: Index of each frame.
            times: Time of each frame.
            colours: Dict with the colour of each cell by label.
            shape: Shape of trap images.
            label: Label of the active cell.
            orphans: Whether to show cells without a mother or daughter.
            curated: Times to mark as curated.
            for_curation: Times to mark for curation.
        """
        self.clear()
        for marks, colour in ((curated, CURATED),
                              (for_curation, FOR_CURATION)):
            for time in marks:
                self.addItem(pg.InfiniteLine(time, pen=pg.mkPen(
                    colour, width=1.5)))
        shown = tracks.order()
        if not orphans:
            hidden = set(tracks.orphans())
            shown = [cell for cell in shown if cell not in hidden]
        colours = {cell: tuple(int(255 * c) for c in colour)
                   for cell, colour in colours.items()}
        limits = 0.5, 1.5
        if mode == 'Daughter areas':
            if label in tracks.labels:
                limits = self._daughters(trap, tracks, frames, times, colours,
                                         shape, label)
        elif mode == 'Vertical location':
            if shown:
                limits = self._locations(trap, tracks, frames, times, colours,
                                         shown)
        else:
            limits = self._tracks(tracks, times, colours, shown)
        self.addItem(self.marker)
        self.setXRange(min(times.min(initial=0), 0),
                       max(times.max(initial=1), 1), padding=0.01)
        self.setYRange(*limits, padding=0)

    def _pairs(self, x, y, pen):
        """Lines between successive pairs of points"""
        self.addItem(pg.PlotCurveItem(np.ravel(x), np.ravel(y), pen=pen,
                                      connect='pairs'))

    def _births(self, tracks, shown):
        """Daughters with the index just before and at their first frame"""
        for cell in shown:
            mother, start = tracks.mothers.get(cell), tracks.starts[cell]
            if mother in shown:
                yield cell, mother, [max(start - 1, 0), start]

    def _tracks(self, tracks, times, colours, shown):
        row = {cell: i + 1 for i, cell in enumerate(shown)}
        births = [(times[index], (row[mother], row[cell]))
                  for cell, mother, index in self._births(tracks, shown)]
        if births:
            self._pairs(*zip(*births), pg.mkPen(
                DARK_GREY, style=Qt.PenStyle.DotLine))
        x, y, brushes = [], [], []
        for cell in shown:
            ends = times[np.ravel(tracks.segments(cell))]
            self.addItem(pg.PlotCurveItem(
                ends, np.full(len(ends), row[cell]), connect='pairs',
                pen=colours[cell]))
            x.extend(ends)
            y.extend([row[cell]] * len(ends))
            brushes.extend([pg.mkBrush(colours[cell])] * len(ends))
        # One item for all symbols is much faster than one for each cell
        self.addItem(pg.ScatterPlotItem(x, y, size=6, pen=None,
                                        brush=brushes))
        return 0.5, max(len(shown), 1) + 0.5

    def _daughters(self, trap, tracks, frames, times, colours, shape, label):
        for i, mother, _ in tracks.births:
            if mother == label:
                self.addItem(pg.InfiniteLine(times[i], pen=pg.mkPen(
                    DARK_GREY, style=Qt.PenStyle.DotLine)))
        highest = 1.
        for cell in [label] + [d for d, m in tracks.mothers.items()
                               if m == label and d in tracks.starts]:
            index = np.flatnonzero(
                tracks.present[tracks.labels.index(cell)])
            volumes = np.array([volume(trap.cells[int(frames[i])][cell].area(
                shape)) for i in index])
            highest = max(highest, volumes.max())
            self.addItem(pg.ScatterPlotItem(
                times[index], volumes, size=4, pen=None,
                brush=colours[cell]))
        return 0, highest

    def _locations(self, trap, tracks, frames, times, colours, shown):
        y = {cell: np.array([
            trap.cells[int(frame)][cell].centre[0] if present else np.nan
            for frame, present in zip(
                frames, tracks.present[tracks.labels.index(cell)])])
            for cell in shown}
        births = [(times[index], (y[mother][index[0]], y[cell][index[1]]))
                  for cell, mother, index in self._births(tracks, shown)]
        births = [birth for birth in births if np.isfinite(birth[1]).all()]
        if births:
            self._pairs(*zip(*births), pg.mkPen(DARK_GREY))
        for cell in shown:
            self.addItem(pg.PlotCurveItem(times, y[cell], pen=colours[cell],
                                          connect='finite'))
        values = np.concatenate(list(y.values()))
        low, high = np.nanmin(values), np.nanmax(values)
        if low == high:
            return low, low + 1
        margin = 0.05 * (high - low)
        return low - margin, high + margin
