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
"""Readers that give the same access to images whatever their file format"""
from __future__ import annotations

import re
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np

from baby.errors import BadFile, BadParam, MissingDependency


class Shape(NamedTuple):
    frames: int
    channels: int
    z: int
    rows: int
    columns: int


class ImageReader:
    """Base class for access to images by position, channel and frame

    Subclasses must set `positions` and define `shape`, `channels` and `plane`.
    Positions are specified by index, and channels by name.
    """
    positions: list[str]
    pixel_size: float | None = None  # micrometres

    def shape(self, position) -> Shape:
        raise NotImplementedError

    def channels(self, position) -> list[str]:
        raise NotImplementedError

    def plane(self, position, channel, frame, z):
        """A single 2D image by index, or None if missing from the file"""
        raise NotImplementedError

    def times(self, position):
        """Time of each frame in minutes, or NaN if not known"""
        return np.full(self.shape(position).frames, np.nan)

    def start_time(self, position):
        """Time in minutes on a clock shared with other files, if known"""
        return np.nan

    def find_channel(self, position, name):
        """Indices of the channel and z section (None for all) for a name

        Append, for example, `_002` to the name of a channel to specify its
        second z section.
        """
        channels = self.channels(position)
        if name in channels:
            return channels.index(name), None
        match = re.fullmatch(r'(.*)_(\d{3})', name)
        if match and match[1] in channels:
            z = int(match[2]) - 1
            if not 0 <= z < self.shape(position).z:
                raise BadParam('channel {} has no z section {}'.format(
                    match[1], z + 1))
            return channels.index(match[1]), z
        raise BadParam('no channel named "{}"; choose from: {}'.format(
            name, ', '.join(channels)))

    def read(self, position, channel, frame):
        """Raw image with shape (rows, columns, z)

        Any z sections that are missing are filled with zeros.
        """
        index, z = self.find_channel(position, channel)
        shape = self.shape(position)
        if not 0 <= frame < shape.frames:
            raise IndexError('no frame {} in position {}'.format(
                frame, self.positions[position]))
        return stack_planes(
            [self.plane(position, index, frame, i)
             for i in (range(shape.z) if z is None else [z])],
            (shape.rows, shape.columns))

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class MissingReader(ImageReader):
    """Takes the place of images that cannot be found"""
    positions = ()

    def read(self, position, channel, frame):
        raise BadFile('the images of this experiment were not found')


def stack_planes(planes, shape):
    present = [plane for plane in planes if plane is not None]
    if not present:
        return np.zeros(tuple(shape) + (len(planes),), dtype='uint16')
    if any(plane.ndim != 2 for plane in present):
        raise BadFile('colour images are not supported')
    blank = np.zeros_like(present[0])
    return np.stack([blank if plane is None else plane for plane in planes],
                    axis=-1)


def unique_names(names):
    """Make repeated names distinct so that all can be selected"""
    found = []
    for name in names:
        new, n = name, 2
        while new in found:
            new, n = '{} ({})'.format(name, n), n + 1
        found.append(new)
    return found


def default_names(kind, n):
    return ['{}{:03d}'.format(kind, i + 1) for i in range(n)]


def read_image(path, page=0):
    if Path(path).suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        return tifffile.imread(path, key=page)
    from imageio import v3 as iio
    return iio.imread(path)


# Folders of images

TEMPLATES = {
    'posdir_T_channel_Z': r'<pos>/[^.]*\D<t>_<channel>_<z>',
    'prefixed': '<pos>{t<t>;c<c>;z<z>}'}

TOKENS = {
    '<t>': r'(?P<t>\d+)', '<c>': r'(?P<c>\d+)', '<p>': r'(?P<p>\d+)',
    '<z>': r'(?P<z>\d*)',  # empty for channels without z sections
    '<pos>': r'(?P<pos>[^./]+)', '<channel>': r'(?P<channel>[^./]+)'}


def compile_template(template):
    """Translate a file name template to a list of equivalent patterns

    Templates are regular expressions except that `*` matches anything,
    parentheses are literal, and `<t>`, `<z>`, `<c>`, `<p>`, `<channel>` and
    `<pos>` match the number or name of the frame, z section, channel and
    position. Elements within `{a;b;c}` can be in any order.
    """
    if template in TEMPLATES:
        template = TEMPLATES[template]
    else:
        template = (template.replace('*', '.*').replace('(', r'\(')
                    .replace(')', r'\)'))
    blocks = re.findall(r'\{[^}]*;[^}]*\}', template)
    options = [template]
    if len(blocks) == 1:
        elements = [item.strip() for item in blocks[0][1:-1].split(';')]
        if len(elements) > 4:
            raise BadParam('no more than 4 elements can be in any order')
        options = [template.replace(blocks[0], '.*'.join(order))
                   for order in permutations(elements)]
    elif blocks:
        raise BadParam('only one part of a template can be in any order')
    patterns = []
    for option in options:
        for token, pattern in TOKENS.items():
            option = option.replace(token, pattern)
        patterns.append(re.compile(option))
    return patterns


def _number(matches, key):
    """0-based indices from matches that may be numbered from 0 or 1"""
    if key not in matches[0]:
        return None
    numbers = np.array([int(match[key] or 1) for match in matches])
    return numbers if (numbers == 0).any() else numbers - 1


def _identify(numbers, names, default, n):
    """Unique names, and the index of the name for each file"""
    if names is None:
        if numbers is None:
            numbers = np.zeros(n, dtype=int)
        found, index = np.unique(numbers, return_inverse=True)
        return [default.format(i + 1) for i in found], index
    if numbers is None:
        found, index = np.unique(names, return_inverse=True)
        return found.tolist(), index
    pairs = sorted(set(zip(numbers.tolist(), names)))
    found = [name for _, name in pairs]
    if len(set(found)) < len(pairs) or len({i for i, _ in pairs}) < len(pairs):
        raise BadFile('names and numbers in file names do not correspond')
    return found, np.array([found.index(name) for name in names])


class FileSeriesReader(ImageReader):
    """Reads a folder that has a separate file for each image

    Args:
        root: Folder to search, including any subfolders.
        ext: Extensions of image files.
        template: Name of an entry in `TEMPLATES`, or a custom template. See
            :py:func:`compile_template`.
        pixel_size: Size of pixels in micrometres.
        time_interval: Minutes between frames, optionally for each position.
        times: Time of each frame in minutes, optionally with a row for each
            position.
    """

    def __init__(self, root, ext=('png', 'tif', 'jpg'),
                 template='posdir_T_channel_Z', pixel_size=None,
                 time_interval=None, times=None):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError('{} is not a folder'.format(root))
        ext = {'.' + item.lower().lstrip('.')
               for item in ([ext] if isinstance(ext, str) else ext)}
        patterns = compile_template(template)
        files, matches = [], []
        for path in sorted(self.root.rglob('*')):
            if path.suffix.lower() not in ext:
                continue
            name = path.relative_to(self.root).with_suffix('').as_posix()
            name = name if '/' in name else '/' + name
            match = next(filter(None, (p.search(name) for p in patterns)),
                         None)
            if match:
                files.append(path)
                matches.append(match.groupdict())
        if not files:
            raise BadFile('no images in {} match the template "{}"'.format(
                root, template))

        def names(key):
            return ([match[key] for match in matches]
                    if key in matches[0] else None)

        def index(key):
            found = _number(matches, key)
            return np.zeros(len(files), dtype=int) if found is None else found

        self.positions, p = _identify(
            _number(matches, 'p'), names('pos'), 'pos{:03d}', len(files))
        self._channels, c = _identify(
            _number(matches, 'c'), names('channel'), 'channel{:02d}',
            len(files))
        self._files = [{} for _ in self.positions]
        for i, *key in zip(p, c, index('t'), index('z'), files):
            channel, frame, z, path = key
            self._files[i][int(channel), int(frame), int(z)] = path

        self.pixel_size = pixel_size
        n = len(self.positions)
        self._times = self._intervals = None
        if times is not None:
            times = np.atleast_2d(np.asarray(times, dtype=float))
            self._times = np.broadcast_to(times, (n, times.shape[1]))
            if times.shape[1] <= index('t').max():
                raise BadParam('fewer times than frames')
        if time_interval is not None:
            self._intervals = np.broadcast_to(
                np.ravel(np.asarray(time_interval, dtype=float)), n)

    def _present(self, position):
        return sorted({c for c, _, _ in self._files[position]})

    def channels(self, position):
        return [self._channels[c] for c in self._present(position)]

    @lru_cache(maxsize=None)
    def shape(self, position):
        files = self._files[position]
        image = read_image(next(iter(files.values())))
        if image.ndim != 2:
            raise BadFile('colour images are not supported')
        return Shape(1 + max(frame for _, frame, _ in files),
                     len(self.channels(position)),
                     1 + max(z for _, _, z in files), *image.shape)

    def times(self, position):
        n = self.shape(position).frames
        if self._times is not None:
            return self._times[position, :n]
        if self._intervals is not None:
            return self._intervals[position] * np.arange(n)
        return super().times(position)

    def plane(self, position, channel, frame, z):
        path = self._files[position].get(
            (self._present(position)[channel], frame, z))
        return None if path is None else read_image(path)


class ListedFilesReader(ImageReader):
    """Reads images from the names of files saved with each position

    This is for experiments that Matlab made from a folder for each position.
    The name of a channel is a pattern to search for in the names of files.

    Args:
        positions: Names of positions.
        folders: Folder for each position.
        get_files: Function that takes the name of a position and returns the
            list of file names for each frame.
        channels: Names of channels.
    """

    def __init__(self, positions, folders, get_files, channels):
        self.positions = list(positions)
        self._folders, self._names = folders, list(channels)
        self._get_files = lru_cache(maxsize=None)(get_files)

    def channels(self, position):
        return self._names

    def _find(self, position, channel, frame):
        """Paths and pages for files with the most matches to the channel"""
        name = self.positions[position]
        files = self._get_files(name)[frame]
        try:
            pattern = re.compile(channel)
        except re.error:
            pattern = re.compile(re.escape(channel))
        counts = [len(pattern.findall(file)) for file in files]
        most = max(counts, default=0)
        found = [file for file, n in zip(files, counts) if n == most > 0]
        # Matlab reads successive pages for this extension, but only in capitals
        return [(Path(self._folders[name]) / re.split(r'[\\/]', file)[-1],
                 i if file.endswith('TIF') else 0)
                for i, file in enumerate(found)]

    @lru_cache(maxsize=None)
    def shape(self, position):
        files = self._get_files(self.positions[position])
        first = next((names[0] for names in files if names), None)
        if first is None:
            raise BadFile('no images are listed for position {}'.format(
                self.positions[position]))
        folder = Path(self._folders[self.positions[position]])
        image = read_image(folder / re.split(r'[\\/]', first)[-1])
        n_z = max(len(self._find(position, name, frame))
                  for frame in range(len(files)) for name in self._names)
        return Shape(len(files), len(self._names), max(n_z, 1),
                     *image.shape[:2])

    def read(self, position, channel, frame):
        shape = self.shape(position)
        if not 0 <= frame < shape.frames:
            raise IndexError('no frame {} in position {}'.format(
                frame, self.positions[position]))
        planes = [read_image(*file)
                  for file in self._find(position, channel, frame)]
        return stack_planes(planes or [None], (shape.rows, shape.columns))


# Files with multiple dimensions

class ND2Reader(ImageReader):
    """Reads Nikon ND2 files"""

    def __init__(self, path):
        import nd2
        self._file = nd2.ND2File(path)
        try:
            self._parse(path)
        except Exception:
            self.close()
            raise

    def _parse(self, path):
        file, sizes = self._file, dict(self._file.sizes)
        other = [axis for axis, size in sizes.items()
                 if axis not in 'PTCZYX' and size > 1]
        if file.is_rgb or other:
            raise BadFile('{} has unsupported dimensions: {}'.format(
                path, 'colour' if file.is_rgb else ', '.join(other)))
        self._index = {
            tuple(loop.get(axis, 0) for axis in 'PTZ'): i
            for i, loop in enumerate(file.loop_indices)}
        n_positions = sizes.get('P', 1)
        names = []
        for loop in file.experiment:
            if loop.type == 'XYPosLoop':
                names = [point.name for point in loop.parameters.points]
        self.positions = (
            names if all(names) and len(set(names)) == n_positions
            else default_names('pos', n_positions))
        self._channels = unique_names(
            [channel.channel.name or 'channel{}'.format(i + 1)
             for i, channel in enumerate(file.metadata.channels or [])]
            or ['channel1'])
        self._shape = Shape(sizes.get('T', 1), sizes.get('C', 1),
                            sizes.get('Z', 1), sizes['Y'], sizes['X'])
        self.pixel_size = file.voxel_size().x or None

    def shape(self, position):
        return self._shape

    def channels(self, position):
        return self._channels

    def _stamp(self, position, frame):
        index = self._index.get((position, frame, 0))
        if index is None:  # acquisition was stopped early
            return None
        channels = getattr(self._file.frame_metadata(index), 'channels', None)
        return channels[0].time if channels else None

    @lru_cache(maxsize=None)
    def times(self, position):
        stamps = [self._stamp(position, frame)
                  for frame in range(self._shape.frames)]
        return np.array([np.nan if stamp is None
                         else stamp.relativeTimeMs / 60000
                         for stamp in stamps])

    def start_time(self, position):
        stamp = self._stamp(position, 0)
        return (np.nan if stamp is None else
                stamp.absoluteJulianDayNumber * 24 * 60
                - stamp.relativeTimeMs / 60000)

    def plane(self, position, channel, frame, z):
        index = self._index.get((position, frame, z))
        if index is None:
            return None
        image = self._file.read_frame(index)
        return image if image.ndim == 2 else image[channel]

    def close(self):
        self._file.close()


#: Multiples of each unit in micrometres or minutes
MICROMETRES = {'µm': 1, 'μm': 1, 'um': 1, 'micron': 1, 'microns': 1,
               '\\u00B5m': 1, 'nm': 1e-3, 'mm': 1e3, 'cm': 1e4, 'm': 1e6}
MINUTES = {'ms': 1 / 60000, 's': 1 / 60, 'sec': 1 / 60, 'min': 1, 'h': 60}


class TiffReader(ImageReader):
    """Reads OME-TIFF, ImageJ and other multi-page TIFF files"""

    def __init__(self, path):
        import tifffile
        self._file = tifffile.TiffFile(path)
        try:
            self._parse(path)
        except Exception:
            self.close()
            raise

    def _parse(self, path):
        file = self._file
        self._series, self._axes, self._shapes = [], [], []
        for series in file.series:
            # Pages without a known meaning are most likely to be frames
            axes, sizes = series.axes, dict(zip(series.axes, series.shape))
            unknown = [axis for axis in axes
                       if axis not in 'TCZYX' and sizes[axis] > 1]
            if len(unknown) == 1 and 'T' not in sizes and unknown != ['S']:
                axes = axes.replace(unknown[0], 'T')
                sizes['T'] = sizes[unknown[0]]
            elif unknown:
                raise BadFile('{} has unsupported dimensions: {}'.format(
                    path, axes))
            if axes[-2:] != 'YX' and axes[-3:] != 'YXS':
                raise BadFile('{} has unsupported dimensions: {}'.format(
                    path, axes))
            self._series.append(series)
            self._axes.append(axes)
            self._shapes.append(Shape(*(sizes.get(a, 1) for a in 'TCZYX')))
        n = len(self._series)
        names = [series.name for series in self._series]
        self._images = [None] * n
        if file.is_ome:
            root = ElementTree.fromstring(file.ome_metadata)
            images = root.findall('{*}Image')
            if len(images) == n:
                self._images = [image.find('{*}Pixels') for image in images]
                names = [image.get('Name') for image in images]
        self.positions = (names if n > 1 and all(names) and len(set(names)) == n
                          else default_names('pos', n))
        self._interval = np.nan
        if self._images[0] is not None:
            size = self._images[0].get('PhysicalSizeX')
            scale = MICROMETRES.get(
                self._images[0].get('PhysicalSizeXUnit', 'µm'))
            if size and scale:
                self.pixel_size = float(size) * scale
        elif file.is_imagej:
            info = file.imagej_metadata
            if 'finterval' in info:
                self._interval = info['finterval'] * MINUTES.get(
                    info.get('tunit', 's'), np.nan)
            scale = MICROMETRES.get(info.get('unit'))
            tag = file.pages[0].tags.get('XResolution')
            if scale and tag and tag.value[0]:
                self.pixel_size = tag.value[1] / tag.value[0] * scale

    def shape(self, position):
        return self._shapes[position]

    @lru_cache(maxsize=None)
    def channels(self, position):
        n = self.shape(position).channels
        pixels = self._images[position]
        found = [] if pixels is None else [
            channel.get('Name') for channel in pixels.findall('{*}Channel')]
        found += [None] * (n - len(found))
        return unique_names([name or 'channel{}'.format(i + 1)
                             for i, name in enumerate(found[:n])])

    @lru_cache(maxsize=None)
    def times(self, position):
        times = self._interval * np.arange(self.shape(position).frames)
        pixels = self._images[position]
        if pixels is not None:
            step = float(pixels.get('TimeIncrement', 'nan'))
            times = times.astype(float)
            times[:] = np.arange(len(times)) * step * MINUTES.get(
                pixels.get('TimeIncrementUnit', 's'), np.nan)
            for plane in pixels.findall('{*}Plane'):
                if (plane.get('TheC') == plane.get('TheZ') == '0'
                        and plane.get('DeltaT')):
                    times[int(plane.get('TheT'))] = (
                        float(plane.get('DeltaT')) * MINUTES.get(
                            plane.get('DeltaTUnit', 's'), np.nan))
        return times

    def plane(self, position, channel, frame, z):
        series, axes = self._series[position], self._axes[position]
        index = 0
        for axis, size in zip(axes[:axes.index('Y')], series.shape):
            index = index * size + {'T': frame, 'C': channel, 'Z': z}.get(
                axis, 0)
        rows, columns = self.shape(position)[-2:]
        if series.dataoffset is not None:  # also for pages that ImageJ omits
            handle = self._file.filehandle
            data = handle.read_array(
                series.keyframe.parent.byteorder + series.dtype.char,
                rows * columns,
                series.dataoffset
                + index * rows * columns * series.dtype.itemsize)
            return data.reshape(rows, columns).astype(series.dtype)
        page = series.pages[index]
        return None if page is None else page.asarray().reshape(rows, columns)

    def close(self):
        self._file.close()


class BioformatsReader(ImageReader):
    """Reads any format supported by Bio-Formats, which needs Java"""

    def __init__(self, path):
        try:
            from bioio_bioformats.biofile import BioFile
        except ImportError as err:
            raise MissingDependency(
                'install baby-seg[bioformats] to read {}'.format(path)
            ) from err
        self._file = BioFile(str(path))
        self._images = self._file.ome_metadata.images
        self._file.open()  # closed after reading the metadata
        names = [image.name for image in self._images]
        self.positions = (names if all(names) and len(set(names)) == len(names)
                          else default_names('pos', len(names)))
        pixels = self._images[0].pixels
        scale = MICROMETRES.get(getattr(pixels.physical_size_x_unit, 'value',
                                        pixels.physical_size_x_unit))
        if pixels.physical_size_x and scale:
            self.pixel_size = pixels.physical_size_x * scale
        self._data = {}

    def shape(self, position):
        pixels = self._images[position].pixels
        return Shape(pixels.size_t, pixels.size_c, pixels.size_z,
                     pixels.size_y, pixels.size_x)

    def channels(self, position):
        return unique_names([
            channel.name or 'channel{}'.format(i + 1) for i, channel
            in enumerate(self._images[position].pixels.channels)])

    @lru_cache(maxsize=None)
    def times(self, position):
        def minutes(value, unit):
            return (np.nan if value is None else value * MINUTES.get(
                getattr(unit, 'value', unit), np.nan))
        pixels = self._images[position].pixels
        times = np.arange(pixels.size_t) * minutes(
            pixels.time_increment, pixels.time_increment_unit)
        for plane in pixels.planes:
            if (plane.the_c == plane.the_z == 0
                    and plane.delta_t is not None):
                times[plane.the_t] = minutes(plane.delta_t,
                                             plane.delta_t_unit)
        return times

    def plane(self, position, channel, frame, z):
        self._file.set_series(position)
        return np.asarray(self._file.to_dask()[frame, channel, z])

    def close(self):
        self._file.close()


# Combinations of files

class JoinedReader(ImageReader):
    """Presents positions from several readers as if from one

    Args:
        sources: A tuple of the reader and its position index for each position.
        positions: Names of positions, if different from those of the readers.
        labels: Dict with replacements for the names of any channels.
    """

    def __init__(self, sources, positions=None, labels=None):
        self._sources, self._labels = list(sources), dict(labels or {})
        self.positions = list(positions or unique_names(
            [reader.positions[i] for reader, i in self._sources]))
        self.pixel_size = self._sources[0][0].pixel_size

    def shape(self, position):
        reader, i = self._sources[position]
        return reader.shape(i)

    def channels(self, position):
        reader, i = self._sources[position]
        return [self._labels.get(name, name) for name in reader.channels(i)]

    def times(self, position):
        reader, i = self._sources[position]
        return reader.times(i)

    def start_time(self, position):
        reader, i = self._sources[position]
        return reader.start_time(i)

    def plane(self, position, channel, frame, z):
        reader, i = self._sources[position]
        return reader.plane(i, channel, frame, z)

    def close(self):
        for reader in {id(r): r for r, _ in self._sources}.values():
            reader.close()


class StackedReader(ImageReader):
    """Joins files, or groups of positions, along one dimension

    Args:
        readers: Readers with the same positions.
        along: One of 'T', 'Z' or 'C'.
        positions_per_stack: If specified, there must be only one reader, and
            this number of successive positions are joined to form each stack.
    """

    def __init__(self, readers, along='T', positions_per_stack=None):
        if along not in ('T', 'Z', 'C'):
            raise BadParam('images can only be stacked along T, Z or C')
        self._readers, self._along = list(readers), along
        first = self._readers[0]
        n = len(first.positions)
        if positions_per_stack:
            if len(self._readers) > 1:
                raise BadParam('positions can only be stacked for one file')
            if n % positions_per_stack:
                raise BadParam('number of positions is not a multiple of '
                               '{}'.format(positions_per_stack))
            starts = range(0, n, positions_per_stack)
            self._sources = [
                [(first, start + i) for i in range(positions_per_stack)]
                for start in starts]
        else:
            if any(len(reader.positions) != n for reader in self._readers):
                raise BadFile('files have different numbers of positions')
            self._sources = [[(reader, i) for reader in self._readers]
                             for i in range(n)]
        if len({reader.pixel_size for reader in self._readers}) > 1:
            raise BadFile('files have different pixel sizes')
        self.pixel_size = first.pixel_size
        self.positions = [first.positions[sources[0][1]]
                          for sources in self._sources]
        same = [i for i, axis in enumerate('TCZYX')
                if axis not in ('C', along)]
        for sources in self._sources:
            if len({tuple(reader.shape(p)[i] for i in same)
                    for reader, p in sources}) > 1:
                raise BadFile('images to stack differ in size')

    @lru_cache(maxsize=None)
    def channels(self, position):
        names = [name for reader, p in self._sources[position]
                 for name in reader.channels(p)]
        # Unless stacking channels, a channel can be missing from some files
        return (unique_names(names) if self._along == 'C'
                else list(dict.fromkeys(names)))

    @lru_cache(maxsize=None)
    def shape(self, position):
        shapes = [reader.shape(p) for reader, p in self._sources[position]]
        combined = shapes[0]._replace(channels=len(self.channels(position)))
        if self._along == 'T':
            combined = combined._replace(frames=sum(s.frames for s in shapes))
        elif self._along == 'Z':
            combined = combined._replace(z=sum(s.z for s in shapes))
        return combined

    def times(self, position):
        sources = self._sources[position]
        times = [reader.times(p) for reader, p in sources]
        if self._along != 'T':
            return times[0]
        starts = np.array([reader.start_time(p) for reader, p in sources])
        # Without start times, only those of the first are certain
        starts = starts - starts[0]
        starts[0] = 0
        return np.concatenate([t + start for t, start in zip(times, starts)])

    def start_time(self, position):
        reader, p = self._sources[position][0]
        return reader.start_time(p)

    def plane(self, position, channel, frame, z):
        index = {'T': frame, 'C': channel, 'Z': z}
        axis = 'TCZ'.index(self._along)
        name = self.channels(position)[channel]
        for reader, p in self._sources[position]:
            size = reader.shape(p)[axis]
            if index[self._along] < size:
                break
            index[self._along] -= size
        if self._along != 'C':
            channels = reader.channels(p)
            if name not in channels:
                return None
            index['C'] = channels.index(name)
        return reader.plane(p, index['C'], index['T'], index['Z'])

    def close(self):
        for reader in self._readers:
            reader.close()


def open_file(path):
    """Open a file with multiple dimensions using the appropriate reader"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('{} not found'.format(path))
    if path.suffix.lower() == '.nd2':
        return ND2Reader(path)
    if path.suffix.lower() in ('.tif', '.tiff'):
        return TiffReader(path)
    return BioformatsReader(path)


#: Names used by Matlab for arguments of `FileSeriesReader`
MATLAB_ARGUMENTS = {'pixelSize': 'pixel_size', 'timeInterval': 'time_interval'}


def open_images(experiment):
    """Open the images for an experiment

    The reader has the same positions, in the same order, as the experiment.
    """
    source = experiment.source
    kind, positions = source.get('type'), experiment.positions
    labels = source.get('channel_labels')
    if kind == 'fileseries':
        reader = FileSeriesReader(source['root'], **{
            MATLAB_ARGUMENTS.get(name, name): value
            for name, value in (source.get('reader') or {}).items()
            if value is not None})
        # Positions can be renamed
        folders = source.get('positions') or positions
        missing = set(folders) - set(reader.positions)
        if missing:
            reader.close()
            raise BadFile('no images found for: ' + ', '.join(sorted(missing)))
        return JoinedReader(
            [(reader, reader.positions.index(name)) for name in folders],
            positions, labels)
    if kind == 'folder':
        root = Path(source.get('root') or '')
        return ListedFilesReader(
            positions, {name: root / folder for name, folder
                        in source.get('folders', {}).items()},
            lambda name: experiment.load_position(name).files,
            experiment.channels)
    if kind != 'bioformats':
        raise BadParam('cannot open images of type "{}"'.format(kind))
    files, series = source['files'], source['series']
    readers = {}
    try:
        for path in files:
            if path not in readers:
                readers[path] = open_file(path)
        if source.get('stack_along') or source.get('positions_per_stack'):
            stacked = StackedReader(readers.values(),
                                    source.get('stack_along') or 'T',
                                    source.get('positions_per_stack'))
            sources = [(stacked, i) for i in series]
        else:
            sources = [(readers[path], i) for path, i in zip(files, series)]
        return JoinedReader(sources, positions, labels)
    except Exception:
        for reader in readers.values():
            reader.close()
        raise


def relocate(experiment, folder):
    """Look for the images of an experiment in a different folder

    Args:
        experiment: The experiment, whose `source` is updated.
        folder: The folder with the image files, or for experiments made from
            folders of images, the one with a folder for each position.
    """
    folder, source = Path(folder), experiment.source

    def moved(path):
        return folder / re.split(r'[\\/]', str(path).rstrip('\\/'))[-1]

    if source.get('type') == 'bioformats':
        files = [moved(path) for path in source['files']]
        missing = sorted({path.name for path in files if not path.is_file()})
        if missing:
            raise FileNotFoundError('{} does not contain {}'.format(
                folder, ', '.join(missing)))
        source['files'] = [str(path) for path in files]
        return
    if source.get('type') == 'folder':
        # Those within the original root are already relative to it
        source['folders'] = {
            name: (str(moved(path)) if re.match(r'[A-Za-z]:|[\\/]', path)
                   else path)
            for name, path in source.get('folders', {}).items()}
    source['root'] = str(folder)
