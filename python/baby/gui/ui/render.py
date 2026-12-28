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
"""Composition of the images shown for curation, independent of Qt

Images are arrays with values between 0 and 1. As in Matlab, the first row is
displayed at the bottom.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from skimage.transform import resize

PAD = 3  # pixels between images
BRIGHTNESS = 0.8  # leaves room for outlines to stand out
ACTIVE_ZOOM = 2


def jet(n):
    """The colour map of the same name in Matlab"""
    k = int(np.ceil(n / 4))
    ramp = np.r_[np.arange(1, k + 1), np.full(k - 1, k), np.arange(k, 0, -1)]
    start = int(np.ceil(k / 2)) - (n % 4 == 1)
    colours = np.zeros((n, 3))
    for channel, shift in enumerate((k, 0, -k)):
        index = start + np.arange(len(ramp)) + shift
        valid = (index >= 0) & (index < n)
        colours[index[valid], channel] = ramp[valid] / k
    return colours


#: Colours for tracks, shuffled so that successive labels look different
TRACK_COLOURS = np.random.default_rng(4).permutation(jet(100))


def track_colour(label, palette=TRACK_COLOURS):
    return tuple(palette[(label - 1) % len(palette)].tolist())


def scale(image, low, high):
    """Rescale intensities between two limits to be from 0 to 1"""
    return np.clip((image - float(low)) / max(float(high) - float(low), 1e-9),
                   0, 1)


def quantile_limits(image, q=(1e-4, 0.9999), extrapolate=False):
    """Display limits that ignore any extreme pixels"""
    image = np.ravel(image)
    if image.size == 0:
        return 0., 1.
    if image.size > 10**6:
        image = image[::image.size // 10**6 + 1]
    low, high = np.quantile(image, q)
    if extrapolate:
        low, high = low + (np.array([0, 1]) - q[0]) * (high - low) / (
            q[1] - q[0])
    return float(low), float(high)


class Outline(NamedTuple):
    pixels: np.ndarray  # flattened indices
    colour: tuple[float, float, float]
    autogen: bool = False


def draw_outlines(image, outlines, shape, offset=(0, 0)):
    """Convert to RGB and draw outlines

    Args:
        image: Part of an image, starting from `offset`.
        outlines: List of `Outline`.
        shape: Shape of the entire image, to which the outlines refer.
    """
    rgb = np.repeat(image[..., None], 3, axis=2)
    for pixels, colour, autogen in outlines:
        rows, cols = np.unravel_index(pixels, shape)
        rows, cols = rows - offset[0], cols - offset[1]
        inside = ((rows >= 0) & (rows < image.shape[0])
                  & (cols >= 0) & (cols < image.shape[1]))
        rows, cols = rows[inside], cols[inside]
        values, colour = np.sqrt(rgb[rows, cols]), np.array(colour)
        rgb[rows, cols] = ((0.35 + 0.65 * colour) * values if autogen
                           else 0.5 * colour + 0.5 * values)
    return rgb


@dataclass
class Geometry:
    """Arrangement of images in the strip, with frames by column

    Positions in the strip are (x, y) in pixels at a zoom of 1, from the bottom
    left corner. Points in an image are (row, column), with integers at the
    centre of pixels.
    """
    source: tuple[int, int]  # shape of whole images
    tile: tuple[int, int]  # shape of the part that is shown
    context: int = 2  # number of frames on either side
    n_channels: int = 1
    offset: tuple[int, int] = (0, 0)  # of the part that is shown
    zoomed: int | None = None  # column that is enlarged
    zoom_centre: tuple[float, float] = (0., 0.)

    @property
    def size(self):
        """Width and height"""
        return (PAD + (self.tile[1] + PAD) * (2 * self.context + 1),
                PAD + (self.tile[0] + PAD) * self.n_channels)

    def origin(self, column, row):
        return (PAD + column * (self.tile[1] + PAD),
                PAD + row * (self.tile[0] + PAD))

    def view(self, column):
        """Zoom of a column, and the offset after applying that zoom"""
        if column != self.zoomed:
            return 1, self.offset
        return ACTIVE_ZOOM, tuple(
            int(np.clip(round(ACTIVE_ZOOM * (centre + 0.5) - tile / 2), 0,
                        ACTIVE_ZOOM * source - tile))
            for centre, tile, source in zip(self.zoom_centre, self.tile,
                                            self.source))

    def to_strip(self, points, column, row=0):
        """Position in the strip of points in an image"""
        zoom, offset = self.view(column)
        points = (np.asarray(points, float) + 0.5) * zoom - offset
        return points[..., ::-1] + self.origin(column, row)

    def to_image(self, position, column, row=0):
        """Point in an image for a position in the strip"""
        zoom, offset = self.view(column)
        point = (np.asarray(position, float) - self.origin(column, row))[::-1]
        return (point + offset) / zoom - 0.5

    def locate(self, position):
        """Column and row at a position, or None if between images"""
        found = []
        for x, size, n in zip(position, self.tile[::-1],
                              (2 * self.context + 1, self.n_channels)):
            i, remainder = divmod(x - PAD, size + PAD)
            if not 0 <= i < n or remainder >= size:
                return None
            found.append(int(i))
        return tuple(found)

    def draw(self, image, outlines, column):
        """The part of an image that is shown, with outlines, as RGB"""
        zoom, offset = self.view(column)
        if zoom == 1:
            start, stop = offset, np.add(offset, self.tile)
        else:  # include a margin for interpolation
            start = np.maximum(np.array(offset) // zoom - 2, 0)
            stop = np.minimum((np.add(offset, self.tile) - 1) // zoom + 3,
                              self.source)
        part = image[start[0]:stop[0], start[1]:stop[1]]
        rgb = draw_outlines(part, outlines, self.source, start)
        if zoom == 1:
            return rgb
        rgb = resize(rgb, (zoom * part.shape[0], zoom * part.shape[1], 3),
                     order=3, mode='edge').clip(0, 1)
        row, col = np.array(offset) - zoom * start
        return rgb[row:row + self.tile[0], col:col + self.tile[1]]

    def background(self):
        """White, except for light green around the current frame"""
        width, height = self.size
        strip = np.ones((height, width, 3))
        x = self.origin(self.context, 0)[0]
        strip[:, x - PAD:x + self.tile[1] + PAD, ::2] = 0.85
        return strip

    def place(self, strip, rgb, column, row):
        x, y = self.origin(column, row)
        strip[y:y + rgb.shape[0], x:x + rgb.shape[1]] = rgb


class FocusPicker:
    """Images of the active cell in each z section, for choosing its focus

    This takes the place of the frame before the current one. Between sections
    are markers for when the cell is in focus halfway between them.
    """

    def __init__(self, geometry, n_sections):
        self.geometry, self.n = geometry, n_sections
        half = [int(size / 6 + 0.5) for size in geometry.tile]
        self.half = tuple(half)
        self.shape = tuple(2 * n + 1 for n in half)
        self.marker = int(self.shape[0] / 2 + 0.5)
        self.height = (4 * n_sections * PAD + (n_sections + 1) * self.marker
                       + n_sections * self.shape[0])
        self.start = (geometry.size[1] - self.height) // 2
        self.fits = self.start >= 0 and geometry.context > 0

    def _sections(self):
        """Start and end of the border of each section"""
        size = self.shape[0] + 2 * PAD
        for i in range(self.n):
            start = (self.start + self.marker + PAD
                     + i * (size + self.marker + 2 * PAD))
            yield start, start + size

    def _markers(self):
        size = self.shape[0] + self.marker + 4 * PAD
        for i in range(self.n + 1):
            start = self.start + i * size
            yield start, start + self.marker

    def draw(self, strip, images, centre, focus):
        """Add to the strip, given the image for each z section"""
        width = self.shape[1] + 2 * PAD
        x = (self.geometry.origin(self.geometry.context - 1, 0)[0]
             + (self.geometry.tile[1] - width) // 2)
        chosen = None if np.isnan(focus) else round(2 * focus) / 2
        for i, (start, stop) in enumerate(self._markers()):
            strip[start:stop, x:x + width] = 0.8
            if chosen == i - 0.5:
                strip[start:stop, x:x + width, 1] = 1
        row, col = (int(np.floor(c + 0.5)) for c in centre)
        for i, (start, stop) in enumerate(self._sections()):
            strip[start:stop, x:x + width] = 0.8
            if chosen == i:
                strip[start:stop, x:x + width, 1] = 1
            padded = np.pad(images[i], [(n, n) for n in self.half],
                            constant_values=0.8)
            strip[start + PAD:stop - PAD, x + PAD:x + width - PAD] = padded[
                row:row + self.shape[0], col:col + self.shape[1], None]

    def pick(self, y):
        """The focus chosen by clicking at this height, or None"""
        if y < self.start:
            return -0.5
        if y >= self.start + self.height:
            return self.n - 0.5
        for i, (start, stop) in enumerate(self._sections()):
            if start <= y < stop:
                return float(i)
        for i, (start, stop) in enumerate(self._markers()):
            if start <= y < stop:
                return i - 0.5
        return None


def focus_colour(section, focus, n_sections):
    """Colour of the active cell according to its distance from focus"""
    value = 0.8
    if not np.isnan(focus) and section is not None:
        value -= 0.5 / (1 + 20 * (abs(section - focus) / n_sections)**4)
    return value, 1., value


def draw_overview(image, centres, trap_shape, active):
    """Whole frame with the area outside of traps darkened, as RGB

    Args:
        image: The image after scaling.
        centres: (row, column) of each trap, or None if there are no traps.
        trap_shape: Shape of trap images.
        active: Index of the trap to surround with a yellow frame.
    """
    if centres is None:
        return np.repeat(image[..., None], 3, axis=2)

    def box(centre, margin=0):
        start = (np.floor(centre + 0.5).astype(int)
                 - np.array(trap_shape) // 2 - margin)
        stop = start + trap_shape + 2 * margin
        return tuple(map(slice, start.clip(0), stop.clip(0)))

    outside = np.ones(image.shape, dtype=bool)
    valid = [i for i, c in enumerate(centres) if not np.isnan(c).any()]
    for i in valid:
        outside[box(centres[i])] = False
    rgb = np.repeat(np.where(outside, 0.7 * image, image)[..., None], 3,
                    axis=2)
    if active in valid:
        frame = np.zeros(image.shape, dtype=bool)
        frame[box(centres[active], PAD)] = True
        frame[box(centres[active])] = False
        rgb[frame, :2] = 0.4 + 0.6 * image[frame][:, None]
    return rgb


def draw_overview_cells(rgb, image, cells, selected, trap_shape, centre=None):
    """Draw outlines in green if selected or otherwise red, changing `rgb`

    Args:
        rgb: Output of :py:func:`draw_overview`.
        image: The image after scaling.
        cells: Dict of `Cell` by label.
        selected: Labels of selected cells.
        trap_shape: Shape of the trap image.
        centre: (row, column) of the trap, or None if there are no traps.
    """
    start = ((0, 0) if centre is None else np.floor(centre + 0.5).astype(int)
             - np.array(trap_shape) // 2)
    for label, cell in cells.items():
        rows, cols = np.unravel_index(cell.outline(trap_shape), trap_shape)
        rows, cols = rows + start[0], cols + start[1]
        inside = ((rows >= 0) & (rows < image.shape[0])
                  & (cols >= 0) & (cols < image.shape[1]))
        rows, cols = rows[inside], cols[inside]
        rgb[rows, cols, int(label in selected)] = np.sqrt(image[rows, cols])


def to_bytes(rgb):
    return (rgb * 255 + 0.5).astype('uint8')
