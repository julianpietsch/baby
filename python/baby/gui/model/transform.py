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
"""Settings for transforming raw images"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(eq=False)
class Transform:
    """Applied in the order: flat field, scale, flip, rotate, offset"""
    raw_shape: tuple[int, int] | None = None
    scaled_shape: tuple[int, int] | None = None
    flipud: bool = False
    rotation: float = 0.  # degrees anticlockwise
    #: (row, column) for each channel; positive values shift up and left
    offsets: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    #: Multiplies the raw image, by channel index
    flat_fields: dict[int, np.ndarray] = field(default_factory=dict)
    #: Subtracted before applying the flat field then added back
    flat_field_offsets: dict[int, float] = field(default_factory=dict)

    def same_as(self, other):
        def flat(t):
            return [t.raw_shape, t.scaled_shape, t.flipud, t.rotation,
                    t.flat_field_offsets, sorted(t.flat_fields)]
        return (flat(self) == flat(other)
                and np.array_equal(self.offsets, other.offsets)
                and all(np.array_equal(image, other.flat_fields[channel])
                        for channel, image in self.flat_fields.items()))
