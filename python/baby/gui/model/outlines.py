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
"""Conversion of outline knots to pixels, matching the Matlab GUI

`baby.segmentation.draw_radial` samples radial splines at different angles to
Matlab, so gives slightly different pixels. It cannot be changed, as trained
models depend on it.
"""
import numpy as np
from scipy.ndimage import binary_fill_holes

from baby.segmentation import eval_cartesian_spline, eval_radial_spline


def rasterise(centre, radii, angles, shape, cartesian=False):
    """Draw the outline defined by a set of knots

    Args:
        centre: (row, column) of the origin of the knots.
        radii: Distance of each knot from the centre.
        angles: Angle of each knot.
        shape: (height, width) of the image. Outlines are clipped to fit.
        cartesian: Whether to interpolate in cartesian, not radial, space.

    Returns:
        A sorted array of unique indices into the flattened image.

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

    # Matlab rounds halves up
    rows = np.floor(centre[0] + rows + 0.5).astype(int).clip(0, shape[0] - 1)
    cols = np.floor(centre[1] + cols + 0.5).astype(int).clip(0, shape[1] - 1)
    return np.unique(rows * shape[1] + cols)


def to_mask(pixels, shape, fill=False):
    """Convert the flattened indices of outline pixels to a boolean image"""
    mask = np.zeros(shape, dtype=bool)
    mask.flat[pixels] = True
    return binary_fill_holes(mask) if fill else mask
