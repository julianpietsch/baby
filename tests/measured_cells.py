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
"""Makes cells, images and volumes, for testing extraction and growth rates

The same data were used to obtain `gui-data/matlab-extracted.npz` from the
original Matlab functions, run in Octave, so changes here will break tests.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from baby.gui.model import BudProbs, Cell, Position, Trap
from baby.gui.model.outlines import rasterise


def _trench(rng):
    cells, y = [], 170.
    while y > 40 and len(cells) < 4:
        length = rng.uniform(18, 34)
        cells.append((y - length / 2, 15 + rng.uniform(-1.5, 1.5),
                      length / 2, 4.5 + rng.uniform(0, 1),
                      rng.uniform(-.12, .12)))
        y -= length + 1
    return cells


def make_position(machine=False):
    """A position with four traps, and images with shape (frames, y, x, z)"""
    rng = np.random.default_rng(3 + machine)
    shape = (181, 31) if machine else (61, 61)
    whole = (260, 240) if machine else (200, 210)
    n_frames, n_traps = 3, 4
    centres = np.array([(130, 30), (130, 90), (130, 150), (130, 210)]
                       if machine else
                       [(40, 45), (150, 60), (60, 180), (165, 160)], float)
    centres = centres + np.arange(n_frames)[:, None, None]
    traps = [Trap() for _ in range(n_traps)]
    images = np.zeros((2, n_frames, *whole))
    y, x = np.indices(whole)
    for k, trap in enumerate(traps):
        cells = _trench(rng) if machine else [
            (30 + rng.uniform(-3, 3), 30 + rng.uniform(-3, 3), 14, 11,
             rng.uniform(0, 3)),
            (12 + rng.uniform(-2, 2), 14, 7, 5, .4), (50, 46, 4 + k, 3, 1.)]
        for f in range(n_frames):
            trap.cells[f] = {}
            start = (np.floor(centres[f, k] + .5).astype(int)
                     - np.array(shape) // 2)
            for i, (cy, cx, a, b, angle) in enumerate(cells):
                if f == 1 and i == 1:
                    continue
                phi = np.arange(8) * 2 * np.pi / 8
                radii = (a + f * .3) * b / np.sqrt(
                    (b * np.cos(phi - angle))**2
                    + (a * np.sin(phi - angle))**2)
                centre = np.array([cy, cx], float)
                cell = trap.cells[f][i + 1] = Cell(
                    centre, radii, phi,
                    pixels=rasterise(centre, radii, phi, shape))
                r, c = np.argwhere(cell.mask(shape)).T + start[:, None]
                ok = (r >= 0) & (r < whole[0]) & (c >= 0) & (c < whole[1])
                images[0, f, r[ok], c[ok]] += 300 + 40 * i
                images[0, f] += 900 * np.exp(-(
                    (y - start[0] - cy - 1)**2 + (x - start[1] - cx)**2)
                    / (2 * (a * .22)**2))
                images[1, f, r[ok], c[ok]] += 500
                for _ in range(rng.integers(0, 4)):  # spots
                    j = rng.integers(len(r))
                    if ok[j]:
                        images[1, f] += 500 * np.exp(-(
                            (y - r[j])**2 + (x - c[j])**2) / (2 * 1.4**2))
        trap.selected = {1, 3} if k == 1 else {1, 2}
    stacks = [np.stack([
        gaussian_filter(image, (0, .7, .7)) * weight + 200
        + rng.normal(0, 12, image.shape) for weight in (.6, 1, .8)], axis=-1)
        for image in images]
    return Position('pos1', whole, shape, centres, np.ones(n_frames, bool),
                    np.arange(n_frames), traps), stacks


def volumes():
    """List of trap, label, mother and volume over time, for each cell"""
    rng, n, cells = np.random.default_rng(1), 60, []
    for trap in range(3):
        mother = (60 + 5 * trap + 4 * np.sin(np.arange(n) / 9)
                  + rng.normal(0, 1.2, n))
        mother[:trap * 4] = mother[20 + trap] = np.nan
        cells.append([trap, 1, 0, mother])
        for i, start in enumerate((8 + trap * 2, 22, 37, 50)):
            volume = np.full(n, np.nan)
            length = min(n - start, rng.integers(18, 30))
            volume[start:start + length] = np.maximum(
                2 + 1.6 * np.arange(length) + rng.normal(0, 1., length), 1)
            cells.append([trap, i + 2, 1, volume])
        if trap == 1:
            # The track of one daughter is broken in two
            first, second = cells[-3][3], np.full(n, np.nan)
            middle = np.flatnonzero(np.isfinite(first))[8]
            second[middle:] = first[middle:]
            first[middle:] = np.nan
            cells.append([trap, 6, 1, second])
            debris = np.full(n, np.nan)
            debris[30:41] = 3 + rng.normal(0, .2, 11)
            cells.append([trap, 7, 1, debris])
    return cells


def bud_probabilities(n_traps=40, n_frames=12):
    """Traps with random probabilities, and cells without any outlines"""
    rng, traps = np.random.default_rng(2), []
    for _ in range(n_traps):
        trap, n = Trap(), rng.integers(3, 8)
        start = rng.integers(0, 8, n)
        stop = start + rng.integers(1, 12, n)
        typical = rng.random((n, n)) * (rng.random((n, n)) > .5)
        for f in range(n_frames):
            cells = rng.permutation(np.flatnonzero((start <= f) & (f < stop)))
            if len(cells):
                trap.cells[f] = {int(i) + 1: None for i in cells}
                p = (typical[np.ix_(cells, cells)]
                     * rng.random((len(cells),) * 2)
                     * (1 - np.eye(len(cells))))
                trap.bud_probs[f] = BudProbs(cells + 1, p)
        traps.append(trap)
    return traps
