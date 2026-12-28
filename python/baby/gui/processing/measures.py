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
"""Measurements of single cells from their outline and images

Names of fields are those of the Matlab GUI. Each method in `METHODS` was a
separate function there, and names can have different meanings between them.
For the default method, `max5` is the mean of the brightest 2.5% of pixels.
"""
from __future__ import annotations

from functools import cached_property, lru_cache
from typing import Callable, NamedTuple

import numpy as np
from scipy import ndimage, signal, special
from skimage.morphology import disk

from baby.volume import conical

from ..images import crop

QUANTILES = np.arange(41) * 0.025

#: Fraction of the signal of a point source within its nominal radius
ALPHA = 0.95
#: Squared radius containing this fraction, for a 2D Gaussian with unit s.d.
CHI2 = -2 * np.log(1 - ALPHA)
#: Expected area of the nucleus as a fraction of that for the cell
NUCLEUS = 0.085


def round_half_up(x):
    return np.floor(np.asarray(x) + 0.5).astype(int)


def _disk(radius):
    """As for `strel` in Matlab, which approximates disks from radius 3"""
    return np.ones((5, 5), dtype=int) if radius == 3 else disk(radius)


def _mean(x):
    return x.mean() if x.size else np.nan


def _median(x):
    return np.median(x) if x.size else np.nan


def _mean_log(x, background=0):
    """Average logarithm of any pixels above the background"""
    return _mean(np.log(x[x > background] - background))


def _brightest(x, n):
    """Mean of the n largest values"""
    n = min(n, len(x))
    return np.partition(x, len(x) - n)[len(x) - n:].mean()


# Shapes

class Shape:
    """The mask of a cell within a small part of its trap

    Attributes:
        start: First row and column of this part.
        outline, mask: Boolean images.
        area: Number of pixels in the mask.
    """

    def __init__(self, cell, shape):
        self.cell, self.shape = cell, shape
        rows, columns = np.divmod(cell.outline(shape), shape[1])
        low = np.array([rows.min(), columns.min()])
        high = np.array([rows.max(), columns.max()]) + 1
        outline = np.zeros(high - low, dtype=bool)
        outline[rows - low[0], columns - low[1]] = True
        mask = ndimage.binary_fill_holes(outline)
        self.area = int(mask.sum())
        self.box = low, high
        # Space for all of the convolutions
        margin = int(max(np.ceil(2 * self.nuclear_radius),
                         np.ceil(0.015 * self.area) // 2 + 1, 4))
        self.start = np.maximum(low - margin, 0)
        stop = np.minimum(high + margin, shape)
        self.slices = tuple(map(slice, self.start, stop))
        padding = list(zip(low - self.start, stop - high))
        self.outline, self.mask = (np.pad(m, padding)
                                   for m in (outline, mask))

    @property
    def nuclear_radius(self):
        return np.sqrt(NUCLEUS * self.area / np.pi)

    @cached_property
    def ellipse(self):
        """Lengths of the axes, angle and centre of the matching ellipse"""
        return fit_ellipse(self.mask)

    @property
    def eccentricity(self):
        major, minor = self.ellipse[:2]
        return np.sqrt(1 - (minor / major)**2)

    @cached_property
    def volume(self):
        """From when segmented, or estimated in the same way if edited"""
        if np.isfinite(self.cell.volume):
            return self.cell.volume
        return float(conical(np.pad(self.outline, 1)))

    def dilated(self, radius):
        return ndimage.binary_dilation(self.mask, _disk(radius))

    def eroded(self, radius):
        return ndimage.binary_erosion(self.mask, _disk(radius),
                                      border_value=1)


def fit_ellipse(mask):
    """Ellipse with the same second moments, as for `regionprops`

    Returns:
        A tuple of the major and minor axis lengths, a unit vector (row,
        column) along the major axis, and the centre (row, column).
    """
    points = np.argwhere(mask)
    centre = points.mean(axis=0)
    offsets = points - centre
    moments = offsets.T @ offsets / len(points) + np.eye(2) / 12
    values, vectors = np.linalg.eigh(moments)
    minor, major = 4 * np.sqrt(values)
    return major, minor, vectors[:, 1], centre


# Images

class Outlines:
    """All cells in a frame

    Args:
        position: A `Position`.
        frame: Index of the frame.
        chosen: List of (trap, label) for cells to measure. Those that are
            absent are ignored.
    """

    def __init__(self, position, frame, chosen):
        self.position, self.frame = position, frame
        self.shape = tuple(position.trap_shape if position.has_traps
                           else position.image_shape)
        self.shapes = {}  # by index into those chosen
        for i, (trap, label) in enumerate(chosen):
            cell = position.traps[trap].cell(frame, label)
            if cell is not None and len(cell.outline(self.shape)):
                self.shapes[i] = Shape(cell, self.shape)
        #: First row and column of each trap in the whole image
        self.origins = (
            round_half_up(np.nan_to_num(position.centres[frame]))
            - np.array(self.shape) // 2 if position.has_traps
            else np.zeros((len(position.traps), 2), dtype=int))
        self._occupied = {}

    def occupied(self, trap, radius=0):
        """Mask of all cells in a trap, after dilation"""
        key = trap, radius
        if key not in self._occupied:
            if radius:
                mask = ndimage.binary_dilation(self.occupied(trap),
                                               _disk(radius))
            else:
                mask = np.zeros(self.shape, dtype=bool)
                for cell in self.position.traps[trap].cells.get(
                        self.frame, {}).values():
                    mask.flat[cell.outline(self.shape)] = True
                if mask.any():
                    mask = ndimage.binary_fill_holes(mask)
            self._occupied[key] = mask
        return self._occupied[key]


class ChannelImage:
    """Images from one channel and frame, for measuring cells

    Args:
        outlines: The `Outlines`.
        stack: Whole image with shape (rows, columns, z).
        projection: One of 'max', 'min', 'mean', 'std' or 'sum'.
        options: Any options for the method.
        index: Index of the channel into those being extracted.
        nuclear: Projection of the channel with a nuclear marker, if any.
    """

    def __init__(self, outlines, stack, projection='max', options=None,
                 index=0, nuclear=None):
        self.outlines, self.stack = outlines, stack
        self.options, self.index = options or {}, index
        self.nuclear = nuclear
        if projection == 'std':
            self.image = stack.std(axis=2, ddof=min(stack.shape[2] - 1, 1))
        else:
            self.image = getattr(np, projection)(stack, axis=2)
        self._traps, self._backgrounds, self._peaks = {}, {}, {}

    def option(self, name, default=None):
        value = self.options.get(name)
        return default if value is None else value

    def crop(self, image, trap):
        """Crop whole images to one trap"""
        position = self.outlines.position
        if not position.has_traps:
            return image
        centre = position.centres[self.outlines.frame][[trap]]
        if image.ndim == 2:
            return crop(image, centre, self.outlines.shape, image.mean())[0]
        return np.stack([self.crop(image[..., z], trap)
                         for z in range(image.shape[2])], axis=-1)

    def trap(self, trap, name='image'):
        """Image of one trap, from the attribute with this name"""
        if (trap, name) not in self._traps:
            self._traps[trap, name] = self.crop(getattr(self, name), trap)
        return self._traps[trap, name]

    def background(self, trap, radius=0, fallback=True):
        """Median of pixels in the trap away from any cells"""
        key = trap, radius, fallback
        if key not in self._backgrounds:
            image = self.trap(trap)
            values = image[~self.outlines.occupied(trap, radius)]
            values = values[~np.isnan(values)]
            if not values.size and fallback:
                values = image
            self._backgrounds[key] = _median(values)
        return self._backgrounds[key]

    @cached_property
    def blurred(self):
        # Limits are those of imgaussfilt in Matlab
        return ndimage.gaussian_filter(self.image, 1, mode='nearest',
                                       truncate=2)

    @cached_property
    def quantiles(self):
        return np.quantile(ndimage.gaussian_filter(
            self.image, 2, mode='nearest', truncate=2), QUANTILES,
            method='hazen')

    # For spots

    @cached_property
    def spots(self):
        """Laplacian and Gaussian filters, over all z sections"""
        radius = self.option('peak_radius', 3.5)
        half = int(np.ceil(2 * radius))
        x = np.arange(-half, half + 1)
        variance = radius**2 / CHI2
        squares = x**2 + x[:, None]**2
        gaussian = np.exp(-squares / (2 * variance))
        gaussian /= gaussian.sum()
        laplacian = gaussian * (squares - 2 * variance) / variance**2
        laplacian -= laplacian.mean()
        low = high = None
        for z in range(self.stack.shape[2]):
            section = self.stack[..., z]
            found = [signal.fftconvolve(section, kernel, mode='same')
                     for kernel in (laplacian, gaussian)]
            low = found[0] if low is None else np.minimum(low, found[0])
            high = found[1] if high is None else np.maximum(high, found[1])
        return low, high

    @property
    def laplacian(self):
        return self.spots[0]

    @property
    def smoothed(self):
        return self.spots[1]

    def peaks(self, trap):
        """Rows, columns and intensities of spots in a trap"""
        if trap not in self._peaks:
            image = self.trap(trap, 'laplacian')
            regions, n = ndimage.label(
                image < self.option('peak_threshold', -35), np.ones((3, 3)))
            found = np.array(ndimage.minimum_position(
                image, regions, range(1, n + 1)), dtype=int).reshape(-1, 2).T
            self._peaks[trap] = (
                *found, self.trap(trap, 'smoothed')[tuple(found)])
        return self._peaks[trap]

    # For mother machines

    @cached_property
    def outside_background(self):
        """Median of pixels outside of all traps"""
        outside = np.ones(self.image.shape, dtype=bool)
        for start in self.outlines.origins:
            stop = np.maximum(start + self.outlines.shape, 0)
            outside[tuple(map(slice, np.maximum(start, 0), stop))] = False
        values = self.image[outside]
        return _median(values[~np.isnan(values)])

    def vertical_background(self, trap, row):
        """Median near a row of the trap, away from any cells"""
        key = trap, 'rows'
        if key not in self._backgrounds:
            image = np.where(self.outlines.occupied(
                trap, self.option('ndilate', 2)), np.nan, self.trap(trap))
            self._backgrounds[key] = np.array([
                _median(values[~np.isnan(values)]) for values in image])
        rows = self._backgrounds[key][max(row - 5, 0):row + 6]
        return _median(rows[~np.isnan(rows)])

    @cached_property
    def spacing(self):
        """Average distance between trenches"""
        columns = np.sort(self.outlines.origins[:, 1])
        return (np.diff(columns).mean() if len(columns) > 1
                else self.outlines.shape[1])

    @cached_property
    def between_trenches(self):
        """Darkest smoothed pixel to the left and right of each trench

        Returns:
            Array with shape (2, rows, traps).
        """
        position, starts = self.outlines.position, self.outlines.origins
        n_rows, n_columns = self.image.shape
        # Slope of trenches, from where the cells are
        points = np.array([
            (cell.centre[0] + start[0], cell.centre[1])
            for trap, start in zip(position.traps, starts)
            for cell in trap.cells.get(self.outlines.frame, {}).values()])
        slope, intercept = (np.polyfit(*points.T, 1)
                            if len(np.unique(points[:, 0])) > 1
                            else (0, points[:, 1].mean()))
        width = 2 * int(round_half_up(self.spacing / 6)) + 1
        image = ndimage.median_filter(self.image, (1, width),
                                      mode='constant')
        order = np.argsort(starts[:, 1], kind='stable')
        centres = np.clip(round_half_up(
            starts[order, 1] + intercept
            + slope * np.arange(n_rows)[:, None]), 0, n_columns - 1)
        step = int(round_half_up(self.spacing))
        bounds = np.column_stack([
            np.maximum(centres[:, 0] - step, 0), centres,
            np.minimum(centres[:, -1] + step, n_columns - 1)])
        darkest = np.array([
            np.minimum(np.minimum.reduceat(row, b)[:-1], row[b[1:]])
            for row, b in zip(image, bounds)])
        darkest = ndimage.median_filter(darkest, (width, 1), mode='constant')
        rank = np.argsort(order)
        return np.stack([darkest[:, rank], darkest[:, rank + 1]])


class Sample:
    """One cell in one channel, from which measures are calculated"""

    def __init__(self, channel, trap, shape):
        self.channel, self.trap, self.shape = channel, trap, shape
        self.image = self.view('image')
        self.pixels = self.image[shape.mask]
        self.n = len(self.pixels)
        self.n_top = int(np.ceil(self.n * 0.025))

    def view(self, name):
        """Part of the trap that surrounds the cell"""
        return self.channel.trap(self.trap, name)[self.shape.slices]


# Convolution

def _cubic(x):
    x = np.abs(x)
    return np.where(x <= 1, 1.5 * x**3 - 2.5 * x**2 + 1, np.where(
        x <= 2, -.5 * x**3 + 2.5 * x**2 - 4 * x + 2, 0))


@lru_cache(maxsize=None)
def small_kernel(area):
    """A plus sign with about 2.5% of the area, enlarged as by `imresize`"""
    scale = area * 0.025 / 5
    size = 3
    blur = min(scale, 1)
    centres = (np.arange(np.ceil(scale * size)) + .5) / scale - .5
    n = int(np.ceil(4 / blur)) + 2
    indices = (np.floor(centres - 2 / blur).astype(int)[:, None]
               + np.arange(n))
    weights = _cubic(blur * (centres[:, None] - indices))
    weights /= weights.sum(axis=1, keepdims=True)
    # Pixels are reflected at the edges
    indices = np.mod(indices, 2 * size)
    indices = np.where(indices < size, indices, 2 * size - 1 - indices)
    matrix = np.zeros((len(centres), size))
    for row, (i, w) in enumerate(zip(indices, weights)):
        np.add.at(matrix[row], i, w)
    plus = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    return matrix @ plus @ matrix.T


def _brightest_spot(sample, kernel):
    """Maximum within the cell after convolution"""
    found = signal.convolve(sample.image, kernel, method='direct')
    start = np.array(kernel.shape) // 2  # as for conv2 in Matlab
    found = found[tuple(slice(a, a + n) for a, n
                        in zip(start, sample.image.shape))]
    return found[sample.shape.mask].max()


def _gaussian(radius, scale=1):
    """One dimension of a filter for a nucleus with this radius"""
    half = int(np.ceil(2 * radius * scale))
    x = np.arange(-half, half + 1)
    kernel = np.exp(-x**2 * CHI2 / (2 * (radius * scale)**2))
    return kernel / kernel.sum()


def _convolve(image, *kernels):
    for axis, kernel in enumerate(kernels):
        image = ndimage.convolve1d(image, kernel, axis=axis, mode='constant')
    return image


def _nuclear_estimate(image, shape):
    """Estimate the nuclear signal above that of the cell, per pixel"""
    radius = shape.nuclear_radius
    kernel = _gaussian(radius)
    image = np.where(shape.mask, image - np.median(image[shape.mask]), 0)
    return (_convolve(image, kernel, kernel).max() / (kernel**2).sum()**2
            * ALPHA / (np.pi * radius**2))


def _nuclear_estimate_3d(sample, by_mask):
    """As for :py:func:`_nuclear_estimate`, but over all z sections

    This is a reconstruction, as the original could not run in Matlab. The
    background is the median of the whole trap.

    Args:
        sample: The `Sample`.
        by_mask: Normalise by the volume of the filter that is within the
            cell. If False, then by that within the image.
    """
    channel, shape = sample.channel, sample.shape
    z_scale = channel.option('zx_ratio')  # pixel size / z spacing
    if z_scale is None or channel.stack.shape[2] < 2:
        return np.nan
    radius = shape.nuclear_radius
    kernels = [_gaussian(radius)] * 2 + [_gaussian(radius, z_scale)]
    sections = channel.trap(sample.trap, 'stack')
    mask = shape.mask[..., None]
    image = np.where(mask, sections[shape.slices] - np.median(sections), 0)
    if by_mask:
        norm = _convolve(np.broadcast_to(mask, image.shape).astype(float),
                         *kernels)
    else:
        x, y, z = (np.convolve(np.ones(max(n, len(kernel))), kernel, 'same')
                   for n, kernel in zip(sections.shape, kernels))
        norm = np.multiply.outer(np.outer(x, y)[shape.slices],
                                 z[:sections.shape[2]])
    # Elsewhere, there is nothing but rounding errors
    valid = norm > 1e-9
    found = _convolve(image, *kernels)[valid] / norm[valid]
    return (found.max() / np.prod([(k**2).sum() for k in kernels])
            * ALPHA / (4 / 3 * np.pi * radius**3))


def _distance_from_normal(x):
    """Kolmogorov-Smirnov statistic, for sorted values"""
    if len(x) < 2:
        return np.nan
    deviation = np.abs(x - x.mean()).mean() / special.ndtri(0.75)
    if deviation == 0:
        return np.nan
    expected = special.ndtr((x - np.median(x)) / deviation)
    return np.abs(np.linspace(0, 1, len(x)) - expected).max()


def _find_nucleus(image, shape):
    """Brightness and location of the brightest spot in a cell"""
    kernel = _gaussian(shape.nuclear_radius)
    weights = _convolve(shape.mask.astype(float), kernel, kernel)
    found = _convolve(np.where(
        shape.mask, image - np.median(image[shape.mask]), 0), kernel, kernel)
    found = np.divide(found, weights, out=np.full(found.shape, -np.inf),
                      where=weights > 1e-9)
    peak = found.argmax()
    return found.flat[peak], np.unravel_index(peak, found.shape)


def _nuclear_background(image, shape, peak):
    """Find the background of a cell from pixels away from its nucleus

    This is a reconstruction, as the original could not run in Matlab. The
    nucleus is a disk centred on the brightest spot. The background is the
    median outside of the radius for which those pixels are closest to being
    normally distributed.

    Returns:
        A tuple of the background, the quantile that this is of pixels in the
        cell, and the radius of the disk with 95% of the signal above it.
    """
    n = shape.area
    radii = np.sqrt(np.array([0.01, 2.5]) * n / np.pi)
    radii = np.linspace(max(radii[0], 1), min(radii[1], 20), 30)
    mask = shape.mask
    distances = ((np.argwhere(mask) - peak)**2).sum(axis=1)
    pixels = image[mask]
    order = np.argsort(pixels, kind='stable')
    pixels, distances = pixels[order], distances[order]
    inside = distances <= radii[:, None]**2
    scores = np.array([
        _distance_from_normal(pixels[~rows]) if rows.any() else np.nan
        for rows in inside])
    if np.isnan(scores).all():
        return np.nan, np.nan, np.nan
    background = np.median(pixels[~inside[np.nanargmin(scores)]])
    quantile = np.abs(pixels - background).argmin() / (n - 1)
    signal_ = pixels - background
    with np.errstate(divide='ignore', invalid='ignore'):
        fraction = (inside * signal_).sum(axis=1) / signal_.sum()
    above = np.flatnonzero(fraction > ALPHA)
    radius = np.nan
    if len(above) and above[0] > 0:
        i = above[0] - 1
        radius = np.interp(ALPHA, fraction[i:i + 2], radii[i:i + 2])
    return background, quantile, radius


# Measures of each cell. These all take a `Sample` and return a dict.

def _basic(s):
    return {'mean': s.pixels.mean(), 'median': np.median(s.pixels)}


def _spread(s):
    return {'std': s.pixels.std(ddof=min(s.n - 1, 1)), 'min': s.pixels.min()}


def _membrane(s, n):
    pixels = s.image[s.shape.outline]
    return {'membraneMedian': np.median(pixels),
            'membraneMax5': _brightest(pixels, n)}


def _eroded(s):
    pixels = s.image[s.shape.eroded(2)]
    return {'smallmean': _mean(pixels), 'smallmedian': _median(pixels)}


def _standard(s):
    found = {'max5': _brightest(s.pixels, s.n_top), **_basic(s),
             **_spread(s), **_membrane(s, s.n_top), **_eroded(s)}
    with np.errstate(divide='ignore', invalid='ignore'):
        found['proteinLocalization'] = np.divide(found['max5'],
                                                 found['median'])
    found['smallmax5'] = _brightest_spot(s, small_kernel(s.n))
    found['imBackground'] = s.channel.background(s.trap)
    return found


def _with_nuclear_marker(s):
    """Uses a fixed number of pixels, and optionally a nuclear marker"""
    n = s.channel.option('n_pixels', 5)
    halo = s.image[s.shape.dilated(3) & ~s.shape.mask]
    found = {
        'max5': _brightest(s.pixels, n), **_basic(s), **_spread(s),
        **_membrane(s, n), **_eroded(s),
        'smallmax5': _brightest_spot(s, disk(1)),
        'cellHaloMedian': _median(halo), 'cellHaloMean': _mean(halo),
        'cellHaloQ95': (np.quantile(halo, .95, method='hazen')
                        if halo.size else np.nan),
        'imBackground': s.channel.background(s.trap),
        'imBackgroundDistant': s.channel.background(s.trap, 3, False)}
    if s.channel.nuclear is not None:
        marker = s.view('nuclear')[s.shape.mask]
        allowed = np.argsort(-marker, kind='stable')[
            :max(s.channel.option('n_candidates', 25), n)]
        with np.errstate(divide='ignore', invalid='ignore'):
            found['nuclearTagLoc'] = np.divide(
                _brightest(s.pixels[allowed], n), found['median'])
    return found


def _dilated(s):
    """Compares the cell to a ring around it"""
    found = {'max5': _brightest(s.pixels, 5),
             'max25p': _brightest(s.pixels, s.n_top), **_basic(s),
             **_spread(s), 'imBackground': s.channel.background(s.trap),
             'imBackgroundOuter': s.channel.background(s.trap, 2)}
    outer = s.shape.dilated(2)
    for name, mask in (('outer', outer), ('membrane', outer & ~s.shape.mask)):
        pixels = s.image[mask]
        found.update({name + 'Area': len(pixels), name + 'Mean': _mean(pixels),
                      name + 'Median': _median(pixels),
                      name + 'Max5': (_brightest(pixels, 5) if pixels.size
                                      else np.nan)})
    return found


def _nuclear(s):
    return {**_basic(s), 'max5px': _brightest(s.pixels, 5),
            'max2p5pc': _brightest(s.pixels, s.n_top),
            'imBackground': s.channel.background(s.trap),
            'smallPeakConv': _brightest_spot(s, small_kernel(s.n)),
            'nucEstConv': _nuclear_estimate(s.image, s.shape)}


def _peaks(s):
    """Counts spots, such as from single molecules"""
    found = _nuclear(s)
    found['nucEstConv3Edge'] = _nuclear_estimate_3d(s, by_mask=False)
    rows, columns, values = s.channel.peaks(s.trap)
    rows, columns = rows - s.shape.start[0], columns - s.shape.start[1]
    size = s.shape.mask.shape
    near = (rows >= 0) & (rows < size[0]) & (columns >= 0) & (
        columns < size[1])
    near[near] = s.shape.dilated(1)[rows[near], columns[near]]
    values = values[near]
    return {**found, 'nPeaks': len(values),
            'meanPeakIntensity': _mean(values),
            'minPeakIntensity': values.min() if values.size else np.nan}


def _nuclear_variants(s):
    """Several estimates of nuclear localisation"""
    found = _nuclear(s)
    found['nucEstConv3'] = _nuclear_estimate_3d(s, by_mask=True)
    sections = np.moveaxis(s.view('stack'), 2, 0)
    if len(sections) > 1:
        found['nucEstConvDW'] = max(_nuclear_estimate(image, s.shape)
                                    for image in sections)
    # DW is for depth-wise: the single section with the brightest spot
    brightest = max(sections, key=lambda x: _find_nucleus(x, s.shape)[0])
    for suffix, image in (('', s.image), ('DW', brightest)):
        background, quantile, radius = _nuclear_background(
            image, s.shape, _find_nucleus(image, s.shape)[1])
        found.update({'ksOptBgd' + suffix: background,
                      'ksOptBgdQuantile' + suffix: quantile,
                      'alphaRadius' + suffix: radius,
                      'alphaRadiusArea' + suffix: np.pi * radius**2})
    return found


def _design(row, column, model):
    """Terms of a polynomial, as for `x2fx` in Matlab"""
    terms = [1, row, column]
    if model in ('interaction', 'quadratic'):
        terms.append(row * column)
    if model in ('quadratic', 'purequadratic'):
        terms += [row**2, column**2]
    return np.array(terms)


def _shifted(s, background, experiment_background):
    """Measures after correcting for an offset that depends on location"""
    channel = s.channel
    origin = channel.outlines.origins[s.trap]
    # Coordinates started from 1 when fitting the coefficients
    terms = _design(*(s.shape.cell.centre + origin + 1),
                    channel.options['shift_model'])
    x, y = (terms @ np.ravel(c)
            for c in channel.options['shift_coefs'][channel.index])
    points = (np.argwhere(s.shape.mask) + s.shape.start + origin).T
    pixels, blurred = (ndimage.map_coordinates(
        image, points - np.array([[y], [x]]), order=1, mode='nearest')
        for image in (channel.image, channel.blurred))
    found = {'meanShift': pixels.mean(),
             'meanLogShiftBgdSub': _mean_log(pixels, background),
             'meanBlurShift': blurred.mean(),
             'meanLogBlurShiftBgdSub': _mean_log(blurred, background)}
    if experiment_background is not None:
        found['meanLogBlurShiftExptBgd'] = _mean_log(blurred,
                                                     experiment_background)
    return found


def _pill(s, mask):
    """Pixels within 0.32 micrometres of the long axis of the cell"""
    major, _, direction, centre = fit_ellipse(mask)
    half_width = 0.32 / s.channel.options['pixel_size']
    offsets = np.argwhere(np.ones(mask.shape, dtype=bool)) - centre
    limit = max(major / 2 - half_width, 0)
    along = np.clip(offsets @ direction, -limit, limit)
    distances = np.hypot(*(offsets - along[:, None] * direction).T)
    return s.image.ravel()[distances <= half_width]


def _mother_machine(s):
    channel, mask = s.channel, s.shape.mask
    outlines = channel.outlines
    inner = s.shape.eroded(channel.option('nerode', 2))
    blurred = s.view('blurred')
    background = channel.outside_background
    with np.errstate(divide='ignore', invalid='ignore'):
        mean_log = np.log(s.pixels).mean()
    found = {
        **_basic(s), 'innerMean': _mean(s.image[inner]),
        'innerMedian': _median(s.image[inner]),
        'meanBlur': blurred[mask].mean(),
        'innerMeanBlur': _mean(blurred[inner]), 'meanLog': mean_log,
        'meanLogBgdSub': _mean_log(s.pixels, background),
        'meanLogBlurBgdSub': _mean_log(blurred[mask], background)}
    expected = channel.option('experiment_background')
    if expected is not None:
        expected = expected[channel.index]
        found['meanLogBlurExptBgd'] = _mean_log(blurred[mask], expected)
    if channel.option('shift_coefs') is not None:
        found.update(_shifted(s, background, expected))

    row = int(np.clip(round_half_up(s.shape.cell.centre[0]), 0,
                      outlines.shape[0] - 1))
    found['bgdvert'] = channel.vertical_background(s.trap, row)
    found['imBackground'] = channel.background(s.trap,
                                               channel.option('ndilate', 2))
    regions, n = ndimage.label(mask, np.ones((3, 3)))
    if n > 1:
        regions = regions == np.bincount(regions.flat)[1:].argmax() + 1
    rows = np.flatnonzero((regions > 0).any(axis=1))
    start = outlines.origins[s.trap][0] + s.shape.start[0]
    extra = int(round_half_up(channel.spacing / 2))
    rows = slice(max(start + rows[0] - extra, 0),
                 max(start + rows[-1] + 2 + extra, 0))
    for name, values in zip(('bgdleft', 'bgdright'),
                            channel.between_trenches):
        found[name] = _mean(values[rows, s.trap])
    pixels = _pill(s, regions > 0)
    found['pillmean'], found['pillmedian'] = _mean(pixels), _median(pixels)
    return found


# Measures for each trap or frame

def _quantiles(channel):
    return {'imQuantiles': channel.quantiles}


def _trench_frame(channel):
    return {**_quantiles(channel),
            'nonTrapBackground': channel.outside_background}


def _trench(channel, trap):
    # Matlab used pixels inside of cells from all of the traps
    occupied = channel.outlines.occupied(trap, channel.option('ndilate', 2))
    pixels = channel.trap(trap)[~occupied]
    return {'trapBgdMean': _mean(pixels), 'trapBgdMedian': _median(pixels),
            'trapBgdArea': len(pixels)}


class Method(NamedTuple):
    """Functions for each cell, trap and frame, all optional"""
    description: str
    cell: Callable | None = None
    trap: Callable | None = None
    frame: Callable | None = None


METHODS = {
    'standard': Method('Standard', _standard),
    'nuclear marker': Method('Standard, with nuclear marker',
                             _with_nuclear_marker),
    'dilated': Method('Cell and surrounding ring', _dilated),
    'nuclear': Method('Nuclear estimate', _nuclear, frame=_quantiles),
    'nuclear variants': Method('Nuclear localisation, all estimates',
                               _nuclear_variants, frame=_quantiles),
    'peaks': Method('Spots', _peaks, frame=_quantiles),
    'mother machine': Method('Mother machine', _mother_machine, _trench,
                             _trench_frame),
    'shape': Method('Shape only')}
