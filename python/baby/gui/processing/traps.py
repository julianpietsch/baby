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
"""Detection of traps and tracking of their drift"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import fft
from scipy.ndimage import correlate
from skimage.feature import match_template

from baby.errors import BadParam

from ..model import Trap

MIN_CORRELATION = 0.05
#: Smallest distance between detected traps, relative to their size
SPACING = 1.2


def _disk():
    """Fraction of each pixel in a disk of radius 1, as fspecial in Matlab"""
    def area(x):  # below the unit circle
        return (x * np.sqrt(1 - x**2) + np.arcsin(x)) / 2
    x = np.sqrt(.75)
    side = x - .5 + 2 * (area(1.) - area(x))
    corner = (np.pi - 1) / 4 - side
    return np.array([[corner, side, corner], [side, 1, side],
                     [corner, side, corner]]) / np.pi


DISK = _disk()


def odd_shape(template):
    """Shape of the images of traps for a template

    The dimensions are always odd, so that there is a central pixel.
    """
    return tuple(2 * (n // 2) + 1 for n in template.shape[:2])


# Selection of traps

def correlation(image, templates, negative=()):
    """Similarity of each part of an image to the templates for traps

    Args:
        image: A 2D image.
        templates: List of images of traps.
        negative: List of images that are not traps.

    Returns:
        An array of the same size as the image, with high values at the
        centres of traps.
    """
    if not len(templates):
        raise BadParam('there are no templates for traps')
    image = np.asarray(image, dtype=float)

    def mean_match(templates):
        total = np.zeros(image.shape)
        for template in templates:
            pad = [(n // 2, n // 2) for n in template.shape]
            padded = np.pad(image, pad, constant_values=np.median(image))
            match = match_template(padded, np.asarray(template, dtype=float))
            total += match[:image.shape[0], :image.shape[1]]
        return total / len(templates)

    match = mean_match(templates)
    if len(negative):
        match -= mean_match(negative)
    return correlate(match, DISK, mode='constant')


def find_traps(match, trap_shape):
    """Centres of traps, starting with those most like the templates

    Repeatedly takes the maximum and rules out the area around it, until a
    maximum is much lower than the others.

    Args:
        match: Output of :py:func:`correlation`.
        trap_shape: Number of rows and columns in the image of a trap.

    Returns:
        An array with (row, column) of each trap.
    """
    match = match.copy()
    lowest = max(np.quantile(match, .95, method='hazen'), MIN_CORRELATION)
    half = np.floor(np.array(trap_shape) // 2 * SPACING).astype(int)
    threshold, area = lowest, np.prod(2 * half + 1)
    centres, maxima = [], []
    while True:
        peak = np.unravel_index(match.argmax(), match.shape)
        maxima.append(match[peak])
        if centres:
            low, middle, high = np.quantile(maxima, [.25, .5, .75],
                                            method='hazen')
            threshold = max(middle - 2 * (high - low), lowest)
        if maxima[-1] <= threshold:
            break
        centres.append(peak)
        match[tuple(slice(max(p - h, 0), p + h + 1)
                    for p, h in zip(peak, half))] = 0
        if np.count_nonzero(match > 0) < area:
            break
    return np.array(centres, dtype=float).reshape(-1, 2)


def snap_to_trap(match, point, trap_shape):
    """Move a point to the most likely centre of a trap nearby"""
    point = np.clip(np.round(point).astype(int), 0,
                    np.array(match.shape) - 1)
    # Round halves up, as Matlab does
    reach = np.floor(np.array(trap_shape) // 2 / 3 + .5).astype(int)
    start = np.maximum(point - reach, 0)
    near = match[tuple(map(slice, start, point + reach + 1))]
    return start + np.unravel_index(near.argmax(), near.shape)


class Margins(NamedTuple):
    """Distance from each edge of the image within which to exclude traps"""
    top: int = 0
    bottom: int = 0
    left: int = 0
    right: int = 0

    @classmethod
    def around(cls, trap_shape, drift=(0, 0)):
        """Exclude traps that are, or will be, mostly out of the image

        Args:
            trap_shape: Number of rows and columns in the image of a trap.
            drift: Total movement of traps in (rows, columns).
        """
        margins = []
        for size, move in zip(trap_shape, drift):
            edge, move = int(size / 3 + .5), int(round(move))
            margins += [edge + max(-move, 0), edge + max(move, 0)]
        return cls(*margins)

    def exclude(self, centres, image_shape):
        """Whether each centre is within the margins"""
        centres = np.asarray(centres, dtype=float).reshape(-1, 2)
        last = np.array(image_shape) - 1
        return ((centres <= (self.top, self.left)).any(axis=1)
                | (centres >= last - (self.bottom, self.right)).any(axis=1))


def set_traps(position, frame, centres):
    """Replace the traps of a position, which removes any cells"""
    centres = np.asarray(centres, dtype=float).reshape(-1, 2)
    position.centres = np.full((position.n_frames, len(centres), 2), np.nan)
    position.centres[frame] = centres
    clear_cells(position)


def clear_cells(position):
    """Remove all cells, so that the position is no longer segmented"""
    position.traps = [Trap() for _ in range(position.centres.shape[1])]
    position.processed = np.zeros(position.n_frames, dtype=bool)


def has_cells(position):
    return any(trap.cells or trap.original for trap in position.traps)


# Drift

def track_drift(images, trap_shape, frames=None, reset_after=80,
                max_jump=None, image_fraction=.8):
    """Measure the movement of images relative to the first

    Movements are a whole number of pixels, so very slow drift is missed
    unless there are enough frames between each change of reference image.

    Args:
        images: Iterable of 2D images of the same size.
        trap_shape: Number of rows and columns in the image of a trap. The
            reference image changes after moving by half this distance, since
            traps look the same.
        frames: Index of the frame for each image, if not successive.
        reset_after: Number of frames until the reference image changes.
        max_jump: Movements of more than this number of (rows, columns)
            between two frames are assumed to be errors, for example due to a
            loss of focus, and ignored. By default, a quarter of a trap.
        image_fraction: Sets the size of the region to compare. This excludes
            20% of the image from every side by default.

    Yields:
        The total movement (rows, columns) for each image.
    """
    half = np.array(trap_shape) // 2
    max_jump = half / 2 if max_jump is None else np.asarray(max_jump)
    reference, first = None, 0
    base = shift = np.zeros(2, dtype=int)
    for i, image in enumerate(images):
        frame = i if frames is None else frames[i]
        edge = np.floor(np.array(image.shape) * (1 - image_fraction)
                        ).astype(int)
        region = image[tuple(slice(max(n - 1, 0), size - n)
                             for n, size in zip(edge, image.shape))]
        region, mean = region.astype(float), region.mean()
        if i == 0:
            first = frame
        if mean == 0:  # the image is missing
            yield base + shift
            continue
        transformed = fft.rfft2(region / mean, workers=-1)
        if reference is None:
            reference = transformed
            yield base + shift
            continue
        match = fft.irfft2(reference.conj() * transformed, region.shape,
                           workers=-1)
        found = np.array(np.unravel_index(match.argmax(), match.shape))
        size = np.array(match.shape)
        # The second half are negative movements
        found = np.where(found > size - size // 2, found - size, found)
        shift = np.where(abs(found - shift) > max_jump, shift, found)
        yield base + shift
        if ((frame - first + 1) % reset_after == 0
                or (abs(shift) > half).any()):
            reference, base = transformed, base + shift
            shift = np.zeros(2, dtype=int)


def track_traps(position, get_image, frames=None, keep=False, **options):
    """Follow traps from the first frame, in which they must be selected

    Any traps that leave the image are kept at its edge until they return.

    Args:
        position: The `Position` to update. Its cells are removed unless
            `keep` is true.
        get_image: Function to return the image for a frame.
        frames: Indices of frames; by default, all of those to process.
        keep: Only change frames that have not yet been tracked.
        options: See :py:func:`track_drift`.

    Yields:
        The number of frames completed.
    """
    frames = position.to_process if frames is None else frames
    if not len(frames):
        raise BadParam('there are no time points to track')
    if not position.has_traps:
        yield len(frames)
        return
    centres = position.centres[frames[0]].copy()
    if not len(centres) or np.isnan(centres).any():
        raise BadParam('traps have not been selected at time point {} of '
                       'position "{}"'.format(frames[0] + 1, position.name))
    if not keep:
        clear_cells(position)
    last = np.array(position.image_shape) - 1
    moves = track_drift(map(get_image, frames), position.trap_shape, frames,
                        **options)
    for i, (frame, move) in enumerate(zip(frames, moves)):
        if keep and np.isfinite(position.centres[frame]).all():
            # Follow from here instead
            centres = position.centres[frame] - move
        else:
            position.centres[frame] = np.clip(centres + move, 0, last)
        yield i + 1


def total_drift(position, frames=None):
    """Movement (rows, columns) of most traps between first and last frame"""
    frames = position.to_process if frames is None else frames
    moves = position.centres[frames[-1]] - position.centres[frames[0]]
    values, counts = np.unique(moves, axis=0, return_counts=True)
    return tuple(values[counts.argmax()].tolist())
