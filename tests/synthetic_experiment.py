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
"""Makes an experiment with images of growing cells, for testing the GUI

Run as a script to save one to the given folder.
"""
import sys
from pathlib import Path

import numpy as np
import tifffile

from baby.gui.model import Cell, Experiment, Position, Trap

CHANNELS = ['Brightfield', 'Brightfield_001', 'Brightfield_002',
            'Brightfield_003', 'GFP']


def make_trap(rng, shape, n_frames, n_cells=3):
    """Cells that grow linearly in volume, each with daughters"""
    trap = Trap()
    angles = np.arange(8) * np.pi / 4
    middle = np.array(shape) / 2
    births, label = [], 0
    for i in range(n_cells):
        label += 1
        angle = 2 * np.pi * (i + rng.uniform(0, .4)) / n_cells
        centre = middle + 0.2 * min(shape) * np.array(
            [np.cos(angle), np.sin(angle)])
        births.append((label, 0, centre, .085 * min(shape), angle))
    for mother, _, centre, radius, angle in list(births):
        for start in range(int(rng.integers(1, 5)), n_frames, 9):
            label += 1
            trap.mothers[label] = mother
            births.append((label, start, centre + 1.7 * radius * np.array(
                [np.cos(angle + start), np.sin(angle + start)]), 2., angle))
    for label, start, centre, radius, angle in births:
        wobble = 1 + .12 * np.cos(2 * (angles - angle))
        for frame in range(start, min(n_frames, start + 9) if start
                           else n_frames):
            size = np.cbrt(radius**3 + 60 * (frame - start))
            size = min(size, .13 * min(shape))
            trap.cells.setdefault(frame, {})[label] = Cell(
                centre.round(1), size * wobble, angles)
    trap.selected = {1, *(d for d, m in trap.mothers.items() if m == 1)}
    return trap


def draw(position, frame, rng):
    """Images for all channels"""
    shape = position.image_shape
    base = 1000 + 25 * rng.standard_normal(shape)
    images = np.stack([base.copy() for _ in CHANNELS])
    images[-1] = 300 + 10 * rng.standard_normal(shape)
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    for trap, centre in zip(position.traps, position.centres[frame]):
        start = np.floor(centre + .5).astype(int) - np.array(
            position.trap_shape) // 2
        for side in (-1, 1):  # pillars
            pillar = (abs(rows - centre[0]) < 14) & (abs(
                cols - centre[1] - side * .43 * position.trap_shape[1]) < 5)
            images[:-1, pillar] = 650
        for label, cell in trap.cells.get(frame, {}).items():
            middle = start + cell.centre
            r = np.hypot(rows - middle[0], cols - middle[1])
            x = (r - cell.radii.mean()) / 1.5
            ring = np.exp(-x**2)
            images[:-1] += np.array([-1, -1.2, .4, 1.2])[:, None, None] * (
                350 * ring)
            images[:-1, r < cell.radii.mean() - 1] += 60
            images[-1] += (150 + 80 * (label % 4)) * (x < 0)
    return images.clip(0).astype('uint16')


def make_experiment(folder, n_frames=5, n_positions=2, image_shape=(150, 200),
                    trap_shape=(61, 61), n_traps=(2, 2), seed=3):
    """Create and save an experiment with images in the same folder"""
    folder, rng = Path(folder), np.random.default_rng(seed)
    names = ['pos{:03d}'.format(i + 1) for i in range(n_positions)]
    experiment = Experiment(
        folder, names, CHANNELS, 'synthetic-1', 'nobody', .263,
        source={'type': 'folder', 'root': str(folder / 'images'),
                'folders': {name: name for name in names}},
        metadata={'date': '2026-01-01'},
        times=np.tile(5. * np.arange(n_frames), (n_positions, 1)),
        to_process=np.arange(n_frames))
    centres = np.stack(np.meshgrid(*[
        (np.arange(n) + .5) * size / n
        for n, size in zip(n_traps, image_shape)], indexing='ij'),
        axis=-1).reshape(-1, 2).round()
    for name in names:
        files = [['{}_{:06d}_{}.tif'.format(name, frame + 1, channel)
                  for channel in CHANNELS] for frame in range(n_frames)]
        position = Position(
            name, tuple(image_shape), tuple(trap_shape),
            np.tile(centres, (n_frames, 1, 1)), np.ones(n_frames, bool),
            np.arange(n_frames),
            [make_trap(rng, trap_shape, n_frames) for _ in centres],
            files=files)
        (folder / 'images' / name).mkdir(parents=True)
        for frame in range(n_frames):
            for path, image in zip(files[frame], draw(position, frame, rng)):
                tifffile.imwrite(folder / 'images' / name / path, image)
        experiment.save_position(position)
    experiment.save()
    return experiment


if __name__ == '__main__':
    make_experiment(sys.argv[1], 40, 2, (512, 512), (81, 81), (4, 4))
