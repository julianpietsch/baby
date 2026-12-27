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
"""Transformation of raw images and cropping to traps"""
import numpy as np
from scipy.ndimage import affine_transform
from skimage.transform import resize


def rotate(image, angle, fill, shape=None):
    """Rotate image planes anticlockwise about their centre

    Args:
        image: An array with shape (rows, columns, z).
        angle: Angle in degrees.
        fill: Value for pixels from outside of the image.
        shape: Number of rows and columns for the output. By default, this is
            the size used by Matlab, which is larger than it needs to be to
            hold the image.
    """
    if angle % 90 == 0:
        return np.rot90(image, int(angle // 90))
    size = np.array(image.shape[:2])
    theta = np.deg2rad(angle)
    cos, sin = np.cos(theta), np.sin(theta)
    if shape is None:
        # Matlab pads the image, rotates, then removes the same padding
        pad = np.ceil(size.max() / 2)
        rows, columns = size + 2 * pad - 1
        shape = np.round([rows * abs(cos) + columns * abs(sin) + 1,
                          rows * abs(sin) + columns * abs(cos) + 1]
                         ) - 2 * pad
    shape = tuple(int(n) for n in shape)
    # Maps coordinates in the output to those of the input
    matrix = np.array([[cos, sin], [-sin, cos]])
    offset = (size - 1) / 2 - matrix @ ((np.array(shape) - 1) / 2)
    return np.stack([
        affine_transform(image[..., z], matrix, offset, shape, order=1,
                         mode='grid-constant', cval=fill)
        for z in range(image.shape[2])], axis=-1)


def shift(image, offset, fill):
    """Move image up and left by the (row, column) offset"""
    shifted = np.full_like(image, fill)
    source, target = [], []
    for n, size in zip(np.asarray(offset, dtype=int), image.shape):
        n = np.clip(n, -size, size)
        source.append(slice(max(n, 0), size + min(n, 0)))
        target.append(slice(max(-n, 0), size - max(n, 0)))
    shifted[tuple(target)] = image[tuple(source)]
    return shifted


def transform_image(image, transform, channel=0, shape=None):
    """Apply the transformation for an experiment to a raw image

    Args:
        image: An array with shape (rows, columns, z).
        transform: The `Transform` to apply.
        channel: Index of the channel in the experiment.
        shape: Number of rows and columns for the output of rotations that
            are not a multiple of 90 degrees.

    Returns:
        A floating point image. Pixels from outside of the raw image are
        filled with the mean of the raw image.
    """
    image = image.astype(float)
    fill = image.mean()
    if channel in transform.flat_fields:
        offset = transform.flat_field_offsets.get(channel, 0.)
        image = offset + ((image - offset)
                          * transform.flat_fields[channel][..., None])
    if transform.scaled_shape not in (None, transform.raw_shape):
        image = resize(image, tuple(transform.scaled_shape)
                       + image.shape[2:], order=3, mode='symmetric',
                       anti_aliasing=True, preserve_range=True)
    if transform.flipud:
        image = image[::-1]
    if transform.rotation:
        image = rotate(image, transform.rotation, fill, shape)
    if channel < len(transform.offsets) and transform.offsets[channel].any():
        image = shift(image, transform.offsets[channel], fill)
    return image


def crop(image, centres, shape, fill=None):
    """Crop an image to each trap

    Args:
        image: An array with shape (rows, columns) or (rows, columns, z).
        centres: (row, column) for each trap. Those with NaNs are left empty.
        shape: Number of rows and columns for each trap.
        fill: Value for pixels outside of the image. By default, uses 1.2
            times the mean of the image, as for display in Matlab.

    Returns:
        An array with shape (traps, rows, columns) or (traps, rows, columns, z).
    """
    if fill is None:
        fill = 1.2 * image.mean()
    crops = np.full((len(centres),) + tuple(shape) + image.shape[2:], fill,
                    dtype=image.dtype)
    size = np.array(shape)
    for trap, centre in zip(crops, np.asarray(centres, dtype=float)):
        if np.isnan(centre).any():
            continue
        # Round halves up, as Matlab does
        start = np.floor(centre + 0.5).astype(int) - size // 2
        low = np.clip(start, 0, image.shape[:2])
        high = np.clip(start + size, low, image.shape[:2])
        trap[tuple(map(slice, low - start, high - start))] = image[
            tuple(map(slice, low, high))]
    return crops
