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
"""Makes outlines of growing cells, for testing how they are tracked

The same outlines were used to obtain `gui-data/matlab-tracks.npz` from the
original Matlab functions, run in Octave, so changes here will break tests.
"""
import numpy as np

from baby.gui.model import Cell
from baby.gui.model.outlines import rasterise


def _ellipse(centre, a, b, angle, shape):
    phi = np.arange(12) * 2 * np.pi / 12
    radii = a * b / np.sqrt((b * np.cos(phi - angle))**2
                            + (a * np.sin(phi - angle))**2)
    return rasterise(centre, radii, phi, shape)


def mother_machine(seed, inverted, shape=(180, 30)):
    """Outlines of cells in a line, some of which merge or are lost"""
    rng = np.random.default_rng(seed)
    lengths, frames = list(rng.uniform(14, 26, rng.integers(0, 5))), []
    for _ in range(30):
        grown = []
        for length in lengths:
            length *= np.exp(rng.uniform(0, .08))
            grown += ([length * .52, length * .46]
                      if length > 34 or rng.random() < .02 else [length])
        lengths, y, cells = grown, 175., []
        seen = list(lengths)
        if rng.random() < .15 and len(seen) > 1:
            i = rng.integers(len(seen) - 1)
            seen[i:i + 2] = [seen[i] + seen[i + 1]]
        if rng.random() < .08 and seen:
            del seen[rng.integers(len(seen))]
        if rng.random() < .08:
            seen = []
        for length in seen:
            if y - length < 4:
                break
            cells.append(_ellipse(
                (y - length / 2, 15 + rng.uniform(-1, 1)), length / 2, 4.5,
                rng.uniform(-.1, .1), shape))
            y -= length + 1.5
        for _ in range(rng.integers(0, 3)):  # debris
            cells.append(_ellipse((rng.uniform(5, 170), rng.uniform(4, 26)),
                                  2.5, 2, 0, shape))
        cells = [cells[i] for i in rng.permutation(len(cells))]
        if inverted:
            cells = [np.sort((shape[0] - 1 - c // 30) * 30 + c % 30)
                     for c in cells]
        frames.append(cells)
        if y < 10:
            lengths = lengths[:max(1, len(lengths) // 2 + 1)]
    return shape, frames


def dividing(seed, shape=(60, 60)):
    """Outlines of cells that move around, bud and are sometimes lost"""
    rng = np.random.default_rng(50 + seed)
    cells = [(rng.uniform(12, 48, 2), rng.uniform(5, 9)) for _ in range(3)]
    frames = []
    for t in range(30):
        cells = [(c + rng.normal(0, 1.2, 2), r * 1.02) for c, r in cells]
        if t % 6 == 3:
            c, r = cells[rng.integers(len(cells))]
            cells.append((c + rng.choice([-1, 1]) * np.array([r * .7, 2]),
                          r * .6))
        seen = []
        for c, r in cells:
            if rng.random() < .1:
                continue
            if np.all(c > r) and np.all(c < 60 - r):
                seen.append(_ellipse(c, r, r * .85, rng.uniform(0, 3), shape))
        cells = [(c, min(r, 11)) for c, r in cells][-6:]
        frames.append([seen[i] for i in rng.permutation(len(seen))])
    return shape, frames


def first_labels(case, n):
    """Arbitrary labels for the first frame, as for the reference"""
    return np.random.default_rng(case).permutation(n + 3)[:n] + 1


def phase_images(case, shape, n):
    rng = np.random.default_rng(900 + case)
    return (rng.uniform(0, 1, shape + (n,))
            + (np.arange(shape[0])[:, None, None] > 120) * .3)


def to_cells(frames, shape, labels):
    """Dicts of `Cell` by label, numbered from 1 after the first frame"""
    found = []
    for t, outlines in enumerate(frames):
        numbers = labels if t == 0 else range(1, len(outlines) + 1)
        found.append({int(label): Cell(np.argwhere(
            Cell(np.zeros(2), pixels=pixels).mask(shape)).mean(axis=0),
            pixels=pixels) for label, pixels in zip(numbers, outlines)})
    return found
