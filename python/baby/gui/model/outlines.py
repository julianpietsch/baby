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
"""Conversion of outline knots to pixels, and manipulation of knots

`baby.segmentation.draw_radial` samples radial splines at different angles to
Matlab, so gives slightly different pixels. It cannot be changed, as trained
models depend on it.

Points and centres are (row, column), either singly or as the rows of an array.
"""
import numpy as np
from scipy.ndimage import binary_fill_holes

from baby.segmentation import eval_cartesian_spline, eval_radial_spline


def curve(centre, radii, angles, cartesian=False):
    """Closely spaced points along the outline defined by a set of knots

    Args:
        centre: (row, column) of the origin of the knots.
        radii: Distance of each knot from the centre.
        angles: Angle of each knot.
        cartesian: Whether to interpolate in cartesian, not radial, space.

    Returns:
        Arrays of the row and column of each point.

    Raises:
        ValueError: if the knots do not define a spline.
    """
    radii = np.asarray(radii, dtype=float)
    angles = np.asarray(angles, dtype=float)
    if (len(radii) < 3 or len(radii) != len(angles)
            or not np.isfinite(np.r_[centre, radii, angles]).all()
            or radii.max() <= 0):
        raise ValueError('an outline needs at least three valid knots')

    if cartesian:
        rows, cols = radii * np.cos(angles), radii * np.sin(angles)
        perimeter = np.hypot(np.diff(rows, append=rows[0]),
                             np.diff(cols, append=cols[0])).sum()
        t = np.linspace(0, 2 * np.pi, max(int(2.5 * perimeter + 0.5), 1))
        rows, cols = eval_cartesian_spline(t, radii, angles)
    else:
        # Matlab angles run in the opposite direction, so start from the last
        step = 0.33 / radii.max()
        x = angles.max() - step * np.arange(int(2 * np.pi / step) + 1)
        r = eval_radial_spline(x, radii, angles)
        rows, cols = r * np.cos(x), r * np.sin(x)
    return centre[0] + rows, centre[1] + cols


def rasterise(centre, radii, angles, shape, cartesian=False):
    """Draw the outline defined by a set of knots

    Args:
        shape: (height, width) of the image. Outlines are clipped to fit.
        Others are as for :py:func:`curve`.

    Returns:
        A sorted array of unique indices into the flattened image.
    """
    rows, cols = curve(centre, radii, angles, cartesian)
    # Matlab rounds halves up
    rows = np.floor(rows + 0.5).astype(int).clip(0, shape[0] - 1)
    cols = np.floor(cols + 0.5).astype(int).clip(0, shape[1] - 1)
    return np.unique(rows * shape[1] + cols)


def to_mask(pixels, shape, fill=False):
    """Convert the flattened indices of outline pixels to a boolean image"""
    mask = np.zeros(shape, dtype=bool)
    mask.flat[pixels] = True
    return binary_fill_holes(mask) if fill else mask


# Manipulation of knots

#: Size of the rectangle for reshaping, relative to the outline
RECTANGLE_SCALE = 1.5
#: Distance of the handle for rotation, relative to the outline
HANDLE_SCALE = 3.5


def to_points(centre, radii, angles):
    """Position of each knot"""
    radii, angles = np.asarray(radii), np.asarray(angles)
    return np.asarray(centre) + np.stack(
        [radii * np.cos(angles), radii * np.sin(angles)], axis=1)


def from_points(points, centre):
    """Radii and angles for the position of each knot"""
    rows, cols = (np.asarray(points) - centre).T
    return np.hypot(rows, cols), np.arctan2(cols, rows) % (2 * np.pi)


def move_nearest_knot(point, centre, radii, angles):
    """Change the radius of the knot at the closest angle to the point"""
    (radius,), (angle,) = from_points([point], centre)
    difference = np.abs((np.asarray(angles) - angle + np.pi) % (2 * np.pi)
                        - np.pi)
    radii = np.array(radii, dtype=float)
    radii[difference.argmin()] = radius
    return radii


def principal_axes(points):
    """Mean, axes as columns with the longest first, and coordinates on them"""
    points = np.asarray(points, dtype=float)
    mean = points.mean(axis=0)
    axes = np.linalg.svd(points - mean, full_matrices=False)[2].T
    axes = axes * np.sign(axes[np.abs(axes).argmax(axis=0), [0, 1]])
    return mean, axes, (points - mean) @ axes


def radii_at(angles, radii, knot_angles, cartesian=False):
    """Distance from the centre to an outline at the specified angles"""
    if not cartesian:
        return eval_radial_spline(np.asarray(angles), np.asarray(radii),
                                  np.asarray(knot_angles))
    rows, cols = eval_cartesian_spline(
        np.linspace(0, 2 * np.pi, 720, endpoint=False), np.asarray(radii),
        np.asarray(knot_angles))
    return np.interp(angles, np.arctan2(cols, rows), np.hypot(rows, cols),
                     period=2 * np.pi)


def resample(n, mask, radii, angles, cartesian=False):
    """Replace knots by `n` others, spaced according to the shape of the mask

    Returns:
        A tuple of the new radii and angles.
    """
    _, axes, coords = principal_axes(np.argwhere(mask))
    t = np.arange(n) * 2 * np.pi / n
    # Points at equal steps around an ellipse of the same proportions
    rows, cols = axes @ (coords.std(axis=0)[:, None]
                         * np.stack([np.cos(t), np.sin(t)]))
    new = np.arctan2(cols, rows) % (2 * np.pi)
    return radii_at(new, radii, angles, cartesian), new


def bounding_rectangle(points):
    """Corners of a rectangle aligned to the knots, and the rotation handle"""
    mean, axes, coords = principal_axes(points)
    (a0, b0), (a1, b1) = coords.min(axis=0), coords.max(axis=0)
    box = np.array([(a0, b0), (a0, b1), (a1, b1), (a1, b0)])
    return (mean + RECTANGLE_SCALE * box @ axes.T,
            mean + HANDLE_SCALE * b1 * axes[:, 1])


def stretch(points, corners, i, to):
    """Function to transform points when corner `i` is dragged

    The opposite corner stays in place.
    """
    mean, axes, _ = principal_axes(points)
    box = (corners - mean) @ axes
    fixed = box[(i + 2) % 4]
    scale = ((np.asarray(to) - mean) @ axes - fixed) / (box[i] - fixed)
    return lambda p: mean + (
        fixed + scale * ((p - mean) @ axes - fixed)) @ axes.T


def rotate_and_scale(points, start, end):
    """Function to transform points when the handle is dragged"""
    mean = np.mean(points, axis=0)
    ratio = complex(*(end - mean)) / complex(*(start - mean))
    matrix = np.array([[ratio.real, ratio.imag], [-ratio.imag, ratio.real]])
    return lambda p: mean + (p - mean) @ matrix
