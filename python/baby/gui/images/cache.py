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
"""Trap images held in memory, and optionally saved to disk"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote

import h5py
import numpy as np

from baby.errors import BadFile

from ..model.store import atomic_write, open_read, put
from .transform import crop, transform_image


#: Number of whole images to keep, as each can take several megabytes
MAX_WHOLE = 4


class ImageCache:
    """Provides transformed images, keeping those of traps for reuse

    Images of traps are maximum projections. Unlike Matlab, they are kept at
    their original intensities rather than scaled to 8 bits.

    Args:
        experiment: The experiment.
        reader: The reader from :py:func:`open_images`.
        folder: Where to save images on disk. By default, uses the folder
            `cache` within that of the experiment.
        max_bytes: Memory to use before dropping the images used least
            recently.
    """

    def __init__(self, experiment, reader, folder=None, max_bytes=2 * 10**9):
        self.experiment, self.reader = experiment, reader
        self.folder = Path(folder or experiment.folder / 'cache')
        self.max_bytes = max_bytes
        self.n_bytes = 0
        self._frames = OrderedDict()  # by (position name, channel, frame)
        self._whole = OrderedDict()  # the last few whole images, similarly
        self._limits = {}  # by (position name, channel)
        self._saved = {}  # frames on disk by (position name, channel)

    def image(self, position, channel, frame, projection='max'):
        """Whole image after transformation

        Args:
            position: A `Position`.
            channel: Name of the channel.
            frame: Index of the frame.
            projection: One of 'max', 'min' or 'sum', or None to keep z
                sections as the last dimension.
        """
        raw = self.reader.read(self.experiment.positions.index(position.name),
                               channel, frame)
        if projection:
            if projection == 'sum':
                raw = raw.astype(float)
            raw = getattr(np, projection)(raw, axis=2, keepdims=True)
        image = self.transform(raw, position, channel)
        return image[..., 0] if projection else image

    def transform(self, raw, position, channel):
        """Transform a raw image with shape (rows, columns, z)"""
        return transform_image(
            raw, position.transform or self.experiment.transform,
            self.experiment.channels.index(channel), position.image_shape)

    def _load(self, position, channel, frame):
        image = self.whole(position, channel, frame)
        if not position.has_traps:
            return image[None]
        fill = 1.2 * image.mean()
        if image.dtype.kind == 'u':
            fill = min(round(fill), 65535)
        return crop(image, position.centres[frame], position.trap_shape, fill)

    def whole(self, position, channel, frame):
        """Maximum projection of the whole frame, for display"""
        key = position.name, channel, int(frame)
        if key not in self._whole:
            image = self.image(position, channel, frame)
            # Half the size; any rounding is negligible for 16-bit images
            self._whole[key] = (
                np.round(image).astype('uint16')
                if image.min() >= 0 and image.max() <= 65535
                else image.astype('float32'))
            while len(self._whole) > MAX_WHOLE:
                self._whole.popitem(last=False)
        self._whole.move_to_end(key)
        return self._whole[key]

    def mosaic(self, position, channel, frame):
        """Whole frame made from the images of traps, with zeros between"""
        images = self._frame(position, channel, frame)
        if not position.has_traps:
            return images[0]
        margin = max(position.trap_shape)
        whole = np.zeros(np.add(position.image_shape, 2 * margin),
                         dtype=images.dtype)
        for image, centre in zip(images, position.centres[frame]):
            if np.isnan(centre).any():
                continue
            row, col = (np.floor(centre + 0.5).astype(int) + margin
                        - np.array(image.shape) // 2)
            if min(row, col) >= 0:
                part = whole[row:row + image.shape[0],
                             col:col + image.shape[1]]
                part[:] = image[:part.shape[0], :part.shape[1]]
        return whole[margin:-margin, margin:-margin]

    # Images in memory

    def _frame(self, position, channel, frame):
        """Images of all traps for one frame"""
        key = position.name, channel, int(frame)
        if key in self._frames:
            self._frames.move_to_end(key)
            return self._frames[key]
        images = self._load_saved(position, channel, frame)
        if images is None:
            images = self._load(position, channel, frame)
        self._frames[key] = images
        self.n_bytes += images.nbytes
        while self.n_bytes > self.max_bytes and len(self._frames) > 1:
            self.n_bytes -= self._frames.popitem(last=False)[1].nbytes

        low, high = images.min(axis=(1, 2)), images.max(axis=(1, 2))
        if key[:2] in self._limits:
            limits = self._limits[key[:2]]
            low = np.minimum(low, limits[:, 0])
            high = np.maximum(high, limits[:, 1])
        self._limits[key[:2]] = np.stack([low, high], axis=1).astype(float)
        return images

    def trap(self, position, channel, trap, frames):
        """Images of one trap with shape (frames, rows, columns)"""
        return np.stack([self._frame(position, channel, frame)[trap]
                         for frame in frames])

    def frame(self, position, channel, frame):
        """Images of all traps with shape (traps, rows, columns)

        Without traps, there is a single image of the whole frame.
        """
        return self._frame(position, channel, frame).copy()

    def limits(self, position, channel, trap):
        """Lowest and highest intensity in the frames loaded so far"""
        return tuple(self._limits[position.name, channel][trap])

    def preload(self, position, channel, frames=None):
        """Load all frames, yielding the number done after each"""
        frames = position.frames if frames is None else frames
        for i, frame in enumerate(frames):
            self._frame(position, channel, frame)
            yield i + 1

    def clear(self, position=None):
        """Forget images in memory for all positions, or just the one given

        This is necessary after changing the transformation or traps.
        """
        name = None if position is None else position.name
        for key in [k for k in self._frames if name in (None, k[0])]:
            self.n_bytes -= self._frames.pop(key).nbytes
        for index in (self._limits, self._saved, self._whole):
            for key in [k for k in index if name in (None, k[0])]:
                del index[key]

    # Images on disk

    def use_folder(self, folder):
        """Change where images are saved on disk"""
        self.folder = Path(folder)
        self._saved.clear()

    def _path(self, position, channel):
        return (self.folder / quote(position.name, safe=' ')
                / (quote(channel, safe=' ') + '.h5'))

    def _signature(self, position, channel):
        """Identifies everything that affects the images of a channel"""
        transform = position.transform or self.experiment.transform
        i = self.experiment.channels.index(channel)
        offset = (transform.offsets[i].tolist()
                  if i < len(transform.offsets) else [0., 0.])
        settings = (self.experiment.id, position.name, channel,
                    position.has_traps, tuple(position.image_shape),
                    tuple(position.trap_shape), transform.raw_shape,
                    transform.scaled_shape, bool(transform.flipud),
                    float(transform.rotation), offset,
                    transform.flat_field_offsets.get(i))
        digest = hashlib.sha1(repr(settings).encode())
        for array in (position.centres, transform.flat_fields.get(i, 0.)):
            digest.update(np.asarray(array, dtype=float).tobytes())
        return digest.hexdigest()

    def _load_saved(self, position, channel, frame):
        key, path = (position.name, channel), self._path(position, channel)
        if key not in self._saved:
            self._saved[key] = {}
            try:
                with open_read(path, 'images') as f:
                    if (f.attrs['signature']
                            == self._signature(position, channel)):
                        self._saved[key] = {
                            int(n): i for i, n in enumerate(f['frames'])}
            except (OSError, KeyError, BadFile):
                pass  # not saved or not usable, so read from the source
        index = self._saved[key].get(int(frame))
        if index is None:
            return None
        try:
            with h5py.File(path, 'r') as f:
                return f['images'][index]
        except OSError:
            del self._saved[key]
            return None

    def save(self, position, channel):
        """Save all frames to disk, yielding the number done after each

        Nothing is saved unless this runs to completion.
        """
        frames = position.frames
        with atomic_write(self._path(position, channel), 'images') as f:
            f.attrs['signature'] = self._signature(position, channel)
            put(f, 'frames', frames)
            images = None
            for i, frame in enumerate(frames):
                loaded = self._frame(position, channel, frame)
                if images is None:
                    images = f.create_dataset(
                        'images', (len(frames),) + loaded.shape,
                        dtype=loaded.dtype, chunks=(1,) + loaded.shape,
                        compression='lzf', shuffle=True)
                images[i] = loaded
                yield i + 1
        self._saved.pop((position.name, channel), None)
