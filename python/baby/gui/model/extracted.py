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
"""Measurements of cells over time, for one or more positions"""
from __future__ import annotations

from dataclasses import dataclass, field

import h5py
import numpy as np

from baby.errors import BadParam

from .store import (atomic_write, get_json, get_tree, open_read, put,
                    put_json)

#: Fields with (column, row) positions. In Matlab, these start from 1.
COORDINATES = {'xloc', 'yloc', 'xpos', 'ypos', 'xtrap', 'ytrap', 'trapX',
               'trapY'}
#: Fields without a channel, which Matlab stores with the first channel
GENERAL = COORDINATES | {
    'area', 'radius', 'segmentedRadius', 'eccentricity', 'volume',
    'ellipseMajor', 'ellipseMinor', 'births', 'daughterLabel',
    'daughterArea', 'daughterVolume', 'daughterEllipseMajor',
    'daughterEllipseMinor', 'trapNCells', 'radiusFL', 'radiusAC', 'nucArea',
    'distToNuc'}
#: Fields with a value for each trap or frame, instead of for each cell
TRAP_FIELDS = {'trapX', 'trapY', 'trapNCells', 'trapBgdMean',
               'trapBgdMedian', 'trapBgdArea'}
FRAME_FIELDS = {'imQuantiles', 'nonTrapBackground'}
#: These use 0 for none, rather than NaN
COUNTS = {'births': bool, 'daughterLabel': int}


@dataclass
class Table:
    """Values over time, with a row for each cell, trap or position

    Attributes:
        index: What each row is for: arrays such as `position`, `trap` and
            `label`. Only labels start from 1.
        fields: Nested as `fields[channel][name]`, with '' as the channel for
            those that do not have one. Each array has rows first and frames
            last, with NaN if absent.
    """
    index: dict[str, np.ndarray] = field(default_factory=dict)
    fields: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)

    def __len__(self):
        return len(next(iter(self.index.values()), ()))

    def select(self, rows):
        return Table({name: values[rows]
                      for name, values in self.index.items()},
                     {channel: {name: values[rows]
                                for name, values in fields.items()}
                      for channel, fields in self.fields.items()})


@dataclass
class Extracted:
    """Everything measured for one or more positions"""
    cells: Table = field(default_factory=Table)
    traps: Table = field(default_factory=Table)
    frames: Table = field(default_factory=Table)  # with a row per position
    #: How this was extracted
    settings: dict = field(default_factory=dict)

    @property
    def n_frames(self):
        return next((values.shape[-1] for table in self._tables().values()
                     for fields in table.fields.values()
                     for values in fields.values()), 0)

    def _tables(self):
        return {name: getattr(self, name)
                for name in ('cells', 'traps', 'frames')}

    def save(self, path):
        with atomic_write(path, 'extracted') as f:
            f.attrs['source'] = 'python'
            put_json(f, 'settings', self.settings)
            for level, table in self._tables().items():
                group = f.create_group(level)
                for name, values in table.index.items():
                    put(group, 'index/' + name, values)
                for i, (channel, fields) in enumerate(table.fields.items()):
                    part = group.create_group('channels/{}'.format(i))
                    part.attrs['name'] = channel
                    for name, values in fields.items():
                        put(part, name, values)

    @classmethod
    def load(cls, path, index=0):
        """Load a file for a position, or that for compiled positions

        Args:
            path: Path to the file.
            index: Index of the position, only required for data from Matlab.
        """
        with open_read(path, 'extracted') as f:
            if f.attrs['source'] == 'matlab':
                return _from_matlab(f, index)
            tables = {}
            for level in ('cells', 'traps', 'frames'):
                group = f[level]
                channels = group.get('channels', {})
                tables[level] = Table(
                    {name: values[()] for name, values
                     in group.get('index', {}).items()},
                    {channels[str(i)].attrs['name']: {
                        name: values[()] for name, values
                        in channels[str(i)].items()}
                     for i in range(len(channels))})
            return cls(settings=get_json(f, 'settings'), **tables)


def _from_matlab(f, index):
    channels = [f['channels'][str(i)] for i in range(len(f['channels']))]
    settings = {}
    if channels and 'extractionParameters' in channels[0]:
        item = channels[0]['extractionParameters']
        found = get_tree(item) if 'type' in item.attrs else None
        settings = found if isinstance(found, dict) else {}
    parameters = settings.get('functionParameters')
    names = (parameters or {}).get('channels') if isinstance(
        parameters, dict) else None
    names = [names] if isinstance(names, str) else names
    if (not isinstance(names, list) or len(names) != len(channels)
            or not all(isinstance(name, str) for name in names)):
        names = ['channel{}'.format(i + 1) for i in range(len(channels))]

    rows = {name: values[()] for name, values in f.get('index', {}).items()}
    n = len(rows.get('trap', ()))
    position = rows.get('position', np.full(n, index))
    cells = Table({'position': position, 'trap': rows.get('trap', position),
                   'label': rows.get('label', position),
                   'mother': np.zeros(n, dtype=int)})
    traps, frames = Table(), Table()
    for i, (channel, group) in enumerate(zip(names, channels)):
        for name, values in group.items():
            if not isinstance(values, h5py.Dataset) or not values.shape:
                continue
            values = values[()]
            if name == 'mothers':
                if i == 0 and values.size == n:
                    cells.index['mother'] = np.nan_to_num(
                        values.ravel()).astype(int)
                continue
            if name in COUNTS:
                values = np.nan_to_num(values).astype(COUNTS[name])
            elif values.dtype.kind == 'i':  # areas
                values = np.where(values < 0, np.nan, values)
            elif name in FRAME_FIELDS or name in TRAP_FIELDS:
                values = values.astype(float)
            else:
                values = np.where(values == 0, np.nan, values)
            if name in COORDINATES:
                values = values - 1
            if name == 'imQuantiles':
                values = np.moveaxis(np.atleast_3d(values), 2, 0)
            table = (traps if name in TRAP_FIELDS else frames
                     if name in FRAME_FIELDS else cells)
            if values.ndim < 2 or (table is cells and len(values) != n):
                continue
            if name in GENERAL:
                channel_name = ''
                if i > 0:
                    continue
            else:
                channel_name = channel
            table.fields.setdefault(channel_name, {})[name] = values
    for table in (traps, frames):
        n_rows = max((len(values) for fields in table.fields.values()
                      for values in fields.values()), default=0)
        if n_rows:
            unique = list(dict.fromkeys(position.tolist()))
            table.index['position'] = (
                np.array(unique) if len(unique) == n_rows
                else np.full(n_rows, index))
    if traps.fields:
        n_rows = len(traps.index['position'])
        traps.index['position'] = rows.get('trapwise_position', np.full(
            n_rows, index))
        traps.index['trap'] = rows.get('trapwise_trap', np.arange(n_rows))
    return Extracted(cells, traps, frames, settings)


def _pad(values, n_frames):
    if values.shape[-1] == n_frames:
        return values
    fill = np.nan if values.dtype.kind == 'f' else 0
    width = [(0, 0)] * (values.ndim - 1) + [(0, n_frames - values.shape[-1])]
    return np.pad(values, width, constant_values=fill)


def combine(items):
    """Join the measurements of several positions

    Positions without any cells are left out, and those with fewer frames are
    padded.

    Args:
        items: List of `Extracted`, which must have the same settings.
    """
    items = [item for item in items if len(item.cells)]
    if not items:
        raise BadParam('No cells have been extracted')
    if any(item.settings != items[0].settings for item in items):
        raise BadParam('These positions were extracted using different '
                       'settings. First extract them all again.')
    n_frames = max(item.n_frames for item in items)
    result = Extracted(settings=items[0].settings)
    for level in ('cells', 'traps', 'frames'):
        tables = [getattr(item, level) for item in items]
        first = tables[0]
        if not all(len(table) for table in tables):
            continue
        setattr(result, level, Table(
            {name: np.concatenate([table.index[name] for table in tables])
             for name in first.index},
            {channel: {name: np.concatenate([
                _pad(table.fields[channel][name], n_frames)
                for table in tables]) for name in fields if all(
                    name in table.fields.get(channel, {})
                    for table in tables)}
             for channel, fields in first.fields.items()}))
    return result
