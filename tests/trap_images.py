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
"""Makes images of drifting traps, for testing the GUI

The same images were used to obtain `gui-data/matlab-traps.npz` from the
original Matlab functions, run in Octave, so changes here will break tests.
"""
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter


def draw_traps(rng, shape, spacing=40):
    """An irregular grid of traps, some near edges, and their centres"""
    image = 1000 + 45 * gaussian_filter(rng.standard_normal(shape), 1)
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    centres = []
    for r in np.arange(rng.integers(5, spacing), shape[0], spacing):
        for c in np.arange(rng.integers(5, spacing), shape[1], spacing):
            if rng.random() < .15:
                continue
            r0, c0 = r + rng.integers(-2, 3), c + rng.integers(-2, 3)
            for side in (-1, 1):  # pillars
                image[(abs(rows - r0) < 6)
                      & (abs(cols - c0 - side * 8) < 3)] -= 300
            for _ in range(rng.integers(0, 3)):  # cells
                y, x = r0 + rng.integers(-4, 5), c0 + rng.integers(-3, 4)
                image += 150 * np.exp(-(np.hypot(rows - y, cols - x) - 3)**2)
            centres.append((r0, c0))
    return image.clip(0).round().astype('uint16'), np.array(centres)


def cut(image, centre, shape):
    r, c = map(int, centre)
    h, w = (n // 2 for n in shape)
    return image[r - h:r + h + 1, c - w:c + w + 1]


def detection_cases():
    """Images, templates, negative templates, their shape, and some points"""
    for seed in range(6):
        rng = np.random.default_rng(seed)
        shape = 160, 190 + seed
        trap = (23, 27) if seed % 2 else (27, 25)
        image, centres = draw_traps(rng, shape)
        inside = [c for c in centres if 14 <= c[0] < shape[0] - 14
                  and 14 <= c[1] < shape[1] - 14]
        templates = [cut(image, c, trap) for c in inside[:1 + seed % 3]]
        negative = ([cut(image, np.add(inside[0], (18, 0)), trap)]
                    if seed >= 4 else [])
        yield (image, templates, negative, trap,
               rng.integers(1, np.array(shape) - 1, (8, 2)))


def drifting_series(seed, noise=10):
    """Images with drift, their movement, trap shape and points to track"""
    rng = np.random.default_rng(100 + seed)
    big, _ = draw_traps(rng, (260, 280))
    n = [170, 60, 40, 50][seed]
    speed = [(.05, -.08), (.5, .3), (-.4, .6), (0, .1)][seed]
    path = np.round(np.arange(n)[:, None] * speed).astype(int)
    if seed == 2:
        path[15] += (30, -30)  # one frame is lost
    if seed == 3:
        path[20:] += (5, -4)
    stack = np.stack([big[60 - r:180 - r, 60 - c:190 - c]
                      for r, c in path]).astype(float)
    stack = stack + rng.normal(0, noise, stack.shape)
    points = rng.integers(1, (119, 129), (6, 2))
    return stack.clip(0).round().astype('uint16'), path, (27, 23), points


def write_images(path, n_positions=2, n_frames=6, z=3, **metadata):
    """Save a multidimensional TIFF, returning traps in the first frame"""
    centres = []
    with tifffile.TiffWriter(path) as f:
        for p in range(n_positions):
            image, found = draw_traps(np.random.default_rng(20 + p),
                                      (200, 230))
            centres.append(found)
            frames = np.stack([np.roll(image, (t, -2 * t), (0, 1))
                               for t in range(n_frames)])
            data = np.stack([frames, frames // 4], axis=1)[:, :, None]
            data = data - 10 * np.arange(z, dtype='uint16')[:, None, None]
            f.write(data[:, :, 0] if z == 1 else data, metadata={
                'axes': 'TCYX' if z == 1 else 'TCZYX',
                'Name': 'XY{}'.format(p + 1),
                'Channel': {'Name': ['Phase', 'GFP']},
                'PhysicalSizeX': .263, 'PhysicalSizeXUnit': 'µm',
                **metadata})
    return centres
