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
"""Storage of experiments and positions as HDF5

Cells are saved as columns with one row per cell, sorted by trap then frame.
Values of variable length are concatenated, with `*_start` giving offsets.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

import h5py
import numpy as np

from baby.errors import BadFile

from .experiment import Experiment
from .position import BudProbs, Cell, Position, Trap
from .transform import Transform

VERSION = 1


@contextmanager
def atomic_write(path, kind):
    """Create an HDF5 file that only replaces `path` once fully written"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    try:
        with h5py.File(temp, 'w') as f:
            f.attrs['format'] = 'baby-gui-' + kind
            f.attrs['version'] = VERSION
            yield f
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def open_read(path, kind):
    with h5py.File(path, 'r') as f:
        if f.attrs.get('format') != 'baby-gui-' + kind:
            raise BadFile('{} is not a BABY {} file'.format(path, kind))
        if f.attrs['version'] > VERSION:
            raise BadFile('{} was saved by a newer version of BABY'.format(
                path))
        yield f


# Basic types

def put(group, name, values, dtype=None):
    """Save an array, with compression if worthwhile"""
    values = np.asarray(values, dtype=dtype)
    options = (dict(compression='gzip', compression_opts=4, shuffle=True)
               if values.size > 256 else {})
    return group.create_dataset(name, data=values, **options)


def _to_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError('cannot save {} as JSON'.format(type(value)))


def put_json(group, name, value):
    # Not an attribute, as those are limited to 64 kB
    group[name] = json.dumps(value, default=_to_json)


def get_json(group, name):
    return json.loads(group[name].asstr()[()])


def put_tree(parent, name, value):
    """Save arbitrarily nested dicts, lists and arrays"""
    name = name.replace('/', '|')
    if isinstance(value, dict) or isinstance(value, (list, tuple)):
        group = parent.create_group(name)
        group.attrs['type'] = 'dict' if isinstance(value, dict) else 'list'
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            put_tree(group, str(key), item)
    elif value is None:
        parent[name] = h5py.Empty('f')
    elif isinstance(value, np.ndarray) and value.dtype.kind not in 'OUSM':
        put(parent, name, value)
    elif isinstance(value, np.ndarray):
        put_tree(parent, name, value.tolist())
    else:
        parent[name] = value


def get_tree(item):
    if isinstance(item, h5py.Group):
        if item.attrs['type'] == 'list':
            return [get_tree(item[str(i)]) for i in range(len(item))]
        return {key: get_tree(value) for key, value in item.items()}
    if item.shape is None:
        return None
    if h5py.check_string_dtype(item.dtype):
        return item.asstr()[()]
    value = item[()]
    return value.item() if isinstance(value, np.generic) else value


# Positions

def _starts(items):
    return np.cumsum([0] + [len(item) for item in items])


def _concat(items, dtype):
    return np.concatenate([np.zeros(0, dtype)] + list(items)).astype(dtype)


def _put_cells(group, traps):
    rows = [(i, tp, label, cell)
            for i, frames in enumerate(traps) for tp in sorted(frames)
            for label, cell in frames[tp].items()]
    index = np.array([row[:3] for row in rows], dtype='int32').reshape(-1, 3)
    cells = [row[3] for row in rows]
    for name, column in zip(('trap', 'tp', 'label'), index.T):
        put(group, name, column)
    put(group, 'centre', np.reshape([c.centre for c in cells], (-1, 2)), 'f8')
    put(group, 'ellipse', np.reshape([c.ellipse for c in cells], (-1, 2)),
        'f4')
    for name, dtype in (('cartesian', bool), ('autogen', bool),
                        ('modified', 'f8'), ('focus', 'f4'),
                        ('volume', 'f4')):
        put(group, name, [getattr(c, name) for c in cells], dtype)

    # Not single precision, as outlines must be exactly reproducible
    put(group, 'knot_start', _starts([c.radii for c in cells]))
    put(group, 'radii', _concat([c.radii for c in cells], 'f8'))
    put(group, 'angles', _concat([c.angles for c in cells], 'f8'))

    fixed = [i for i, c in enumerate(cells) if c.pixels is not None]
    put(group, 'pixel_cell', fixed, 'int64')
    put(group, 'pixel_start', _starts([cells[i].pixels for i in fixed]))
    put(group, 'pixels', _concat([cells[i].pixels for i in fixed], 'int32'))


def _get_cells(group, traps):
    columns = {name: group[name][()] for name in group
               if isinstance(group[name], h5py.Dataset)}
    pixels = {cell: columns['pixels'][start:stop] for cell, start, stop in zip(
        columns['pixel_cell'].tolist(), columns['pixel_start'],
        columns['pixel_start'][1:])}
    scalars = ['trap', 'tp', 'label', 'cartesian', 'autogen', 'modified',
               'focus', 'volume', 'ellipse', 'knot_start']
    rows = zip(*(columns[name].tolist() for name in scalars))
    stops = columns['knot_start'][1:].tolist()
    for i, (trap, tp, label, cartesian, autogen, modified, focus, volume,
            ellipse, start) in enumerate(rows):
        traps[trap].setdefault(tp, {})[label] = Cell(
            centre=columns['centre'][i],
            radii=columns['radii'][start:stops[i]],
            angles=columns['angles'][start:stops[i]],
            cartesian=cartesian, pixels=pixels.get(i), autogen=autogen,
            modified=modified, focus=focus, volume=volume,
            ellipse=tuple(ellipse))


def _put_pairs(group, name, rows, columns, dtype='int32'):
    rows = np.array(sorted(rows), dtype=dtype).reshape(-1, len(columns))
    group = group.create_group(name)
    for column, values in zip(columns, rows.T):
        put(group, column, values)


def _get_pairs(group, *columns):
    return zip(*(group[column][()].tolist() for column in columns))


def _put_transform(parent, transform):
    group = parent.create_group('transform')
    for name in ('raw_shape', 'scaled_shape'):
        if getattr(transform, name) is not None:
            group.attrs[name] = getattr(transform, name)
    group.attrs['flipud'] = transform.flipud
    group.attrs['rotation'] = transform.rotation
    put(group, 'offsets', transform.offsets)
    for channel, image in transform.flat_fields.items():
        put(group, 'flat_field/{}'.format(channel), image)
    for channel, value in transform.flat_field_offsets.items():
        put(group, 'flat_field_offset/{}'.format(channel), value)


def _get_transform(parent):
    if 'transform' not in parent:
        return None
    group = parent['transform']

    def shape(name):
        return (tuple(group.attrs[name].tolist()) if name in group.attrs
                else None)

    return Transform(
        raw_shape=shape('raw_shape'), scaled_shape=shape('scaled_shape'),
        flipud=bool(group.attrs['flipud']),
        rotation=float(group.attrs['rotation']),
        offsets=group['offsets'][()],
        flat_fields={int(channel): image[()] for channel, image
                     in group.get('flat_field', {}).items()},
        flat_field_offsets={int(channel): float(value[()]) for channel, value
                            in group.get('flat_field_offset', {}).items()})


def save_position(position, path):
    traps = position.traps
    with atomic_write(path, 'position') as f:
        f.attrs['name'] = position.name
        f.attrs['image_shape'] = position.image_shape
        f.attrs['trap_shape'] = position.trap_shape
        f.attrs['has_traps'] = position.has_traps
        put(f, 'traps/centre', position.centres, 'f8')
        put(f, 'frames/processed', position.processed, bool)
        put(f, 'frames/to_process', position.to_process, 'int32')

        _put_cells(f.create_group('cells'), [t.cells for t in traps])
        _put_cells(f.create_group('original'), [t.original for t in traps])
        _put_pairs(f['original'], 'frames',
                   [(i, tp) for i, t in enumerate(traps) for tp in t.original],
                   ('trap', 'tp'))
        _put_pairs(f, 'lineage',
                   [(i, *pair) for i, t in enumerate(traps)
                    for pair in t.mothers.items()],
                   ('trap', 'daughter', 'mother'))
        _put_pairs(f, 'selected',
                   [(i, label) for i, t in enumerate(traps)
                    for label in t.selected], ('trap', 'label'))
        _put_pairs(f, 'modified',
                   [(i, *pair) for i, t in enumerate(traps)
                    for pair in t.modified.items()],
                   ('trap', 'tp', 'time'), 'f8')
        put_json(f, 'errors', [(i, tp, error) for i, t in enumerate(traps)
                               for tp, error in sorted(t.errors.items())])

        probs = [(i, tp, t.bud_probs[tp]) for i, t in enumerate(traps)
                 for tp in sorted(t.bud_probs)]
        group = f.create_group('bud_probs')
        put(group, 'trap', [i for i, _, _ in probs], 'int32')
        put(group, 'tp', [tp for _, tp, _ in probs], 'int32')
        put(group, 'n_cells', [len(b.labels) for _, _, b in probs], 'int32')
        put(group, 'labels', _concat([b.labels for _, _, b in probs], 'int32'))
        put(group, 'p', _concat([b.p.ravel() for _, _, b in probs], 'f4'))

        put_json(f, 'files', position.files)
        if position.transform is not None:
            _put_transform(f, position.transform)
        if position.legacy:
            put_tree(f, 'legacy', position.legacy)


def load_position(path):
    with open_read(path, 'position') as f:
        centres = f['traps/centre'][()]
        traps = [Trap() for _ in range(centres.shape[1])]
        _get_cells(f['cells'], [t.cells for t in traps])
        for trap, tp in _get_pairs(f['original/frames'], 'trap', 'tp'):
            traps[trap].original[tp] = {}
        _get_cells(f['original'], [t.original for t in traps])
        for trap, daughter, mother in _get_pairs(f['lineage'], 'trap',
                                                 'daughter', 'mother'):
            traps[trap].mothers[daughter] = mother
        for trap, label in _get_pairs(f['selected'], 'trap', 'label'):
            traps[trap].selected.add(label)
        for trap, tp, time in _get_pairs(f['modified'], 'trap', 'tp', 'time'):
            traps[int(trap)].modified[int(tp)] = time
        for trap, tp, error in get_json(f, 'errors'):
            traps[trap].errors[tp] = error

        labels, p = f['bud_probs/labels'][()], f['bud_probs/p'][()]
        for trap, tp, n in _get_pairs(f['bud_probs'], 'trap', 'tp', 'n_cells'):
            traps[trap].bud_probs[tp] = BudProbs(labels[:n],
                                                 p[:n * n].reshape(n, n))
            labels, p = labels[n:], p[n * n:]

        return Position(
            name=f.attrs['name'],
            image_shape=tuple(f.attrs['image_shape'].tolist()),
            trap_shape=tuple(f.attrs['trap_shape'].tolist()),
            centres=centres,
            processed=f['frames/processed'][()],
            to_process=f['frames/to_process'][()],
            traps=traps,
            has_traps=bool(f.attrs['has_traps']),
            files=get_json(f, 'files'),
            transform=_get_transform(f),
            legacy=get_tree(f['legacy']) if 'legacy' in f else {})


# Experiments

_SETTINGS = ('positions', 'channels', 'creator', 'pixel_size', 'source',
             'has_traps', 'trap_channel', 'segmentation', 'selection',
             'extraction', 'groups')
_STATUS = ('traps_tracked', 'segmented', 'tracked')


def save_experiment(experiment):
    with atomic_write(experiment.folder / 'experiment.h5', 'experiment') as f:
        f.attrs['id'] = experiment.id
        put_json(f, 'settings',
                 {name: getattr(experiment, name) for name in _SETTINGS})
        put_json(f, 'metadata', experiment.metadata)
        _put_transform(f, experiment.transform)
        put(f, 'to_process', experiment.to_process, 'int32')
        for name in _STATUS:
            put(f, 'status/' + name, getattr(experiment, name), bool)
        if experiment.times is not None:
            put(f, 'times', experiment.times)
        for name in ('trap_templates', 'negative_trap_templates'):
            for i, image in enumerate(getattr(experiment, name)):
                put(f, '{}/{}'.format(name, i), image)
        marks = f.create_group('marks')
        for name, values in experiment.marks.items():
            _put_pairs(marks, name, values, ('position', 'trap', 'tp'))
        if experiment.legacy:
            put_tree(f, 'legacy', experiment.legacy)


def load_experiment(folder):
    folder = Path(folder)
    with open_read(folder / 'experiment.h5', 'experiment') as f:
        def images(name):
            group = f.get(name, {})
            return [group[str(i)][()] for i in range(len(group))]

        return Experiment(
            folder=folder,
            id=f.attrs['id'],
            metadata=get_json(f, 'metadata'),
            transform=_get_transform(f),
            to_process=f['to_process'][()],
            times=f['times'][()] if 'times' in f else None,
            trap_templates=images('trap_templates'),
            negative_trap_templates=images('negative_trap_templates'),
            marks={name: set(_get_pairs(group, 'position', 'trap', 'tp'))
                   for name, group in f['marks'].items()},
            legacy=get_tree(f['legacy']) if 'legacy' in f else {},
            **{name: f['status'][name][()] for name in _STATUS},
            **get_json(f, 'settings'))
