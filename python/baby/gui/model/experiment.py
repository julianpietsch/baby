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
"""An experiment and its folder of saved positions"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .transform import Transform


@dataclass(eq=False)
class Experiment:
    """Settings and progress shared by all positions

    Positions are stored in separate files, to be obtained as required using
    :py:meth:`load_position`.
    """
    folder: Path
    positions: list[str]
    channels: list[str]
    id: str = ''
    creator: str = ''
    pixel_size: float | None = None  # micrometres
    transform: Transform = field(default_factory=Transform)

    #: Type and location of images
    source: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    #: Acquisition time in minutes with shape (positions, frames)
    times: np.ndarray | None = None

    has_traps: bool = True
    trap_templates: list[np.ndarray] = field(default_factory=list)
    negative_trap_templates: list[np.ndarray] = field(default_factory=list)
    trap_channel: int | None = None

    #: Frames to process in new positions
    to_process: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=int))
    segmentation: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)
    extraction: dict = field(default_factory=dict)

    #: Position indices for each named group
    groups: dict[str, list[int]] = field(default_factory=dict)
    #: Sets of (position, trap, frame) for each named mark
    marks: dict[str, set[tuple[int, int, int]]] = field(default_factory=dict)

    # Progress of each position; all false by default
    traps_tracked: np.ndarray | None = None
    segmented: np.ndarray | None = None
    tracked: np.ndarray | None = None

    #: Data from other formats that is kept but not used
    legacy: dict = field(default_factory=dict)

    def __post_init__(self):
        self.folder = Path(self.folder)
        for name in ('traps_tracked', 'segmented', 'tracked'):
            if getattr(self, name) is None:
                setattr(self, name, np.zeros(len(self.positions), dtype=bool))

    @classmethod
    def load(cls, folder):
        from .store import load_experiment
        return load_experiment(folder)

    def save(self):
        from .store import save_experiment
        save_experiment(self)

    def position_file(self, name, kind='positions'):
        """Path to the file for a position in the specified subfolder"""
        return self.folder / kind / (quote(name, safe=' ') + '.h5')

    def load_position(self, name):
        from .store import load_position
        return load_position(self.position_file(name))

    def save_position(self, position):
        from .store import save_position
        save_position(position, self.position_file(position.name))
