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
"""Segmentation of a single position"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .outlines import rasterise, to_mask
from .transform import Transform

NO_VALUES = np.zeros(0)


@dataclass(frozen=True, eq=False)
class Cell:
    """The outline of a cell in one frame

    Cells never change. To edit one, replace it with a modified copy obtained
    using `dataclasses.replace`. The original can then be kept without copying.
    """
    centre: np.ndarray  # (row, column) in the trap image
    radii: np.ndarray = field(default_factory=NO_VALUES.copy)
    angles: np.ndarray = field(default_factory=NO_VALUES.copy)
    cartesian: bool = False
    #: Outline as flattened indices, if not reproducible from the knots
    pixels: np.ndarray | None = None
    autogen: bool = False
    modified: float = np.nan  # local time in seconds since 1970
    focus: float = np.nan  # 0-based z section; can be halfway between two
    volume: float = np.nan
    ellipse: tuple[float, float] = (np.nan, np.nan)  # major, minor

    def outline(self, shape):
        """Flattened indices of outline pixels in a trap image of this shape"""
        if self.pixels is not None:
            return self.pixels
        if not len(self.radii):
            return np.zeros(0, dtype=int)
        return self._remember('outline', shape, lambda: rasterise(
            self.centre, self.radii, self.angles, shape, self.cartesian))

    def mask(self, shape, fill=True):
        return to_mask(self.outline(shape), shape, fill)

    def area(self, shape):
        """Number of pixels within and including the outline"""
        return self._remember('area', shape,
                              lambda: int(self.mask(shape).sum()))

    def _remember(self, name, shape, calculate):
        key, shape = '_' + name, tuple(shape)
        found = self.__dict__.get(key)
        if found is None or found[0] != shape:
            found = shape, calculate()
            object.__setattr__(self, key, found)
        return found[1]


class BudProbs(NamedTuple):
    """Probability that each daughter (column) is a bud of each mother (row)"""
    labels: np.ndarray
    p: np.ndarray


@dataclass(eq=False)
class Trap:
    """All cells in a trap, or in the whole image if there are no traps"""
    #: Nested as `cells[frame][label]`; empty frames are omitted
    cells: dict[int, dict[int, Cell]] = field(default_factory=dict)
    #: As for `cells`, before the first manual edit. Unlike `cells`, includes
    #: empty frames, as these show that the frame had no cells to start with.
    original: dict[int, dict[int, Cell]] = field(default_factory=dict)
    modified: dict[int, float] = field(default_factory=dict)  # by frame
    errors: dict[int, str] = field(default_factory=dict)  # by frame
    bud_probs: dict[int, BudProbs] = field(default_factory=dict)  # by frame
    mothers: dict[int, int] = field(default_factory=dict)  # by daughter
    selected: set[int] = field(default_factory=set)

    @property
    def labels(self):
        return sorted({label for cells in self.cells.values()
                       for label in cells})

    def cell(self, frame, label):
        """The cell with this label, or None if absent from the frame"""
        return self.cells.get(frame, {}).get(label)

    def nearest(self, frame, point):
        """Label of the cell with centre closest to (row, column), or None"""
        cells = self.cells.get(frame, {})
        return min(cells, default=None, key=lambda label: np.hypot(
            *(np.asarray(cells[label].centre) - point)))


@dataclass(eq=False)
class Position:
    """Traps and cells for one position

    A position without traps has a single `Trap` that covers the whole image.
    """
    name: str
    image_shape: tuple[int, int]  # after any transformation
    trap_shape: tuple[int, int]
    #: (row, column) with shape (frames, traps, 2); NaN if not yet tracked
    centres: np.ndarray
    processed: np.ndarray  # boolean for each frame
    to_process: np.ndarray  # frame indices
    traps: list[Trap]
    has_traps: bool = True
    #: Names of image files for each frame, if not found by a reader
    files: list[list[str]] = field(default_factory=list)
    #: Overrides the transform of the experiment
    transform: Transform | None = None
    #: Data from other formats that is kept but not used
    legacy: dict = field(default_factory=dict)

    @property
    def n_frames(self):
        return len(self.processed)

    @property
    def frames(self):
        """Indices of the frames available for display"""
        return (np.flatnonzero(self.processed) if self.processed.any()
                else self.to_process)
