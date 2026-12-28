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
"""Growth rates of cells and their daughters, from their volumes

The results are saved in the same form as by the class `grData` in Matlab, so
that they can also be used with :py:mod:`baby.postprocessing`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import h5py
import numpy as np
from scipy import linalg, optimize, signal

from baby.errors import BadParam, MissingDependency

from ..model.extracted import COORDINATES

VOLUMES = {
    'conical': 'Conical', 'conical-corrected': 'Conical + area',
    'fromarea': 'Sphere of the same area', 'ellipsoid': 'Ellipsoid',
    'rod': 'Rod', 'length': 'Length, not volume', 'area': 'Area, not volume'}
METHODS = {'spline': 'Smoothing spline', 'savgol': 'Savitzky-Golay filter',
           'gp': 'Gaussian process (slow)'}
BIRTHS = ('none', 'split', 'cumulative')


# Smoothing. These functions return the smoothed values, and their first and
# second derivatives.

def _hermite(t, knots):
    """Matrices for a cubic spline and its first two derivatives

    The coefficients are the values at each knot, then the slopes.
    """
    n, step = len(knots), np.diff(knots)
    i = np.clip(np.searchsorted(knots, t, side='right') - 1, 0, n - 2)
    h = step[i]
    x = (t - knots[i]) / h
    parts = [
        [2 * x**3 - 3 * x**2 + 1, 3 * x**2 - 2 * x**3,
         (x**3 - 2 * x**2 + x) * h, (x**3 - x**2) * h],
        [(6 * x**2 - 6 * x) / h, (6 * x - 6 * x**2) / h,
         3 * x**2 - 4 * x + 1, 3 * x**2 - 2 * x],
        [(12 * x - 6) / h**2, (6 - 12 * x) / h**2,
         (6 * x - 4) / h, (6 * x - 2) / h]]
    matrices = np.zeros((3, len(t), 2 * n))
    rows = np.arange(len(t))
    for matrix, values in zip(matrices, parts):
        for column, value in zip((i, i + 1, n + i, n + i + 1), values):
            matrix[rows, column] = value
    return matrices


def _least_squares(matrix, target, constraints):
    """Minimise |matrix x - target|, with constraints @ x >= 0"""
    q, r = np.linalg.qr(matrix)
    unconstrained = q.T @ target
    # Now find the least distance (Lawson and Hanson, 1974, chapter 23)
    g = linalg.solve_triangular(r, constraints.T, trans='T').T
    h = -g @ unconstrained
    if (h <= 0).all():
        return linalg.solve_triangular(r, unconstrained)
    system = np.vstack([g.T, h])
    last = np.zeros(len(system))
    last[-1] = 1
    dual, _ = optimize.nnls(system, last)
    residual = system @ dual - last
    return linalg.solve_triangular(
        r, unconstrained - residual[:-1] / residual[-1])


def smooth_spline(times, values, width, increasing=False):
    """Fit a cubic spline with equally spaced knots

    This is equivalent to `slmengine` from SLMtools, with natural ends and its
    default regularisation.

    Args:
        times, values: Data, possibly with NaNs.
        width: Average number of frames between knots.
        increasing: Never allow the spline to decrease.
    """
    result = np.full((3, len(values)), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) < 2:
        return result
    first, last = valid[0], valid[-1]
    n = max(int(np.floor((last - first + 1) / width + .5)), 2)
    knots = np.linspace(times[first], times[last], n)
    step = np.diff(knots)
    offset = values[valid].min()
    scale = np.ptp(values[valid]) or 1.

    design = _hermite(times[valid], knots)[0]
    # Second derivatives at each knot, including from the left
    curvature = _hermite(knots, knots)[2]
    # Penalise the integral of the squared second derivative
    penalty = (np.diag(np.r_[step, 0] + np.r_[0, step]) / 3
               + np.diag(step, 1) / 6 + np.diag(step, -1) / 6)
    penalty = np.linalg.cholesky(penalty).T @ curvature
    penalty *= 1e-4 / np.abs(penalty).sum(axis=0).max()
    # It must have a continuous second derivative, that is zero at the ends
    left = np.zeros((n - 2, 2 * n))
    for i, h in enumerate(step[:-1]):
        left[i, [i, i + 1, n + i, n + i + 1]] = (6 / h**2, -6 / h**2, 2 / h,
                                                 4 / h)
    continuous = np.vstack([left - curvature[1:-1], curvature[[0, -1]]])
    continuous /= np.abs(continuous).sum(axis=1, keepdims=True)
    free = linalg.null_space(continuous)

    matrix = np.vstack([design, penalty]) @ free
    target = np.r_[(values[valid] - offset) / scale, np.zeros(n)]
    if increasing:
        constraints = []
        for i, h in enumerate(step):
            for rise, a, b in ((1, 0, 0), (0, 1, 0), (0, 0, 1),
                               (3, h, -h), (3, -h, h), (9, -h, -2 * h),
                               (9, -2 * h, -h)):
                row = np.zeros(2 * n)
                row[[i, i + 1, n + i, n + i + 1]] = -rise, rise, a, b
                constraints.append(row / np.abs(row).sum())
        solution = _least_squares(matrix, target, np.array(constraints)
                                  @ free)
    else:
        solution = np.linalg.lstsq(matrix, target, rcond=None)[0]
    span = slice(first, last + 1)
    result[:, span] = scale * (_hermite(times[span], knots) @ free @ solution)
    result[0] += offset
    return result


def smooth_savgol(times, values, width, order=3):
    """Use a Savitzky-Golay filter, or fit a line if there are few values

    Gaps are first filled by linear interpolation.
    """
    result = np.full((3, len(values)), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) < 2:
        return result
    span = slice(valid[0], valid[-1] + 1)
    filled = np.interp(np.arange(span.start, span.stop), valid, values[valid])
    t, width = times[span], width + 1 - width % 2
    if len(filled) >= width:
        order = min(order, width - 1)
        result[:, span] = [signal.savgol_filter(
            filled, width, order, deriv=i, delta=np.diff(t).mean())
            for i in range(3)]
    else:
        slope, intercept = np.polyfit(t, filled, 1)
        result[:, span] = (intercept + slope * t, np.full(len(t), slope),
                           np.zeros(len(t)))
    return result


def smooth_gp(times, values, log=False):
    """Fit a Gaussian process, as for `baby-fit-grs`"""
    try:
        from gaussianprocessderivatives import maternGP
    except ImportError:
        raise MissingDependency(
            'To use Gaussian processes, first install the Python package '
            'gaussianprocessderivatives') from None
    result = np.full((3, len(values)), np.nan)
    valid = np.isfinite(values)
    if valid.sum() < 3:
        return result
    process = maternGP({0: (-2, 1), 1: (-2, 2), 2: (-4, -2)} if log else
                       {0: (-2, 3), 1: (-2, 0), 2: (0, 3)},
                       times[valid], values[valid])
    process.findhyperparameters(noruns=5)
    process.predict(times[valid], derivs=2)
    result[:, valid] = process.f, process.df, process.ddf
    return result


# Volumes

def get_volumes(fields, kind, pixel_size, daughters=False):
    """Volume in cubic micrometres, or the equivalent for `kind`

    Args:
        fields: Dict of extracted fields.
        kind: One of `VOLUMES`.
        pixel_size: Size in micrometres.
        daughters: Use the fields for the current daughter.
    """
    def get(name):
        if daughters:
            name = 'daughter' + name[0].upper() + name[1:]
        if name not in fields:
            raise BadParam('"{}" was not extracted'.format(name))
        return fields[name].astype(float)

    if kind == 'conical':
        volumes = get('volume')
    elif kind == 'conical-corrected':
        volumes = get('volume') + get('area')
    elif kind == 'fromarea':
        volumes = 4 / 3 * np.pi * np.sqrt(get('area') / np.pi)**3
    elif kind == 'area':
        return get('area') * pixel_size**2
    elif kind == 'length':
        return get('ellipseMajor') * pixel_size
    elif kind in ('ellipsoid', 'rod'):
        major, minor = get('ellipseMajor'), get('ellipseMinor')
        volumes = (np.pi / 6 * major * minor**2 if kind == 'ellipsoid'
                   else np.pi * (minor / 2)**2 * (major - minor)
                   + 4 / 3 * np.pi * (minor / 2)**3)
    else:
        raise BadParam('Unknown type of volume: {}'.format(kind))
    return volumes * pixel_size**3


# Results

@dataclass
class Growth:
    """Growth rates and other fields for cells, and for each daughter

    Attributes:
        cells: Dict of arrays with shape (cells, frames), or with a value for
            each cell. Among these are `vol`, `svol` (smoothed), `grs` (its
            rate of change per hour) and `d2v` (that of `grs`). For log
            volumes, `svol` and its derivatives are of the logarithm.
        daughters: Likewise, a dict for the daughters of each cell.
    """
    cells: dict[str, np.ndarray]
    daughters: list[dict[str, np.ndarray]] = field(default_factory=list)
    args: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def save(self, path, daughters=True):
        """Save to an HDF5 file, with time first as for Matlab

        Args:
            path: Path to the file, which is replaced.
            daughters: Include the separate fields for each daughter.
        """
        def put(group, name, values):
            values = np.atleast_2d(np.asarray(values)).T
            if values.dtype == bool:
                values = values.astype('uint8')
            if values.size:
                group.create_dataset(
                    name, data=values, compression='gzip',
                    chunks=tuple(min(n, 50) for n in values.shape))

        with h5py.File(path, 'w') as f:
            for name in ('args', 'meta'):
                put(f, name, np.array([ord(c) for c in json.dumps(
                    getattr(self, name), default=str)], dtype='uint16'))
            for name, values in self.cells.items():
                put(f.require_group('M'), name, values)
            f.require_group('D')
            for i, fields in enumerate(self.daughters if daughters else ()):
                if len(fields.get('vol', ())):
                    for name, values in fields.items():
                        # Keep a separate row for each daughter
                        values = np.asarray(values)
                        put(f.require_group('D/{}'.format(i + 1)), name,
                            values if values.ndim > 1 else values[:, None])

    @classmethod
    def load(cls, path):
        """Load results saved by this class, or by Matlab"""
        def get(values):
            values = values[()].T
            if values.dtype == np.uint8 and values.max(initial=0) <= 1:
                values = values.astype(bool)
            return values

        with h5py.File(path, 'r') as f:
            text = {}
            for name in ('args', 'meta'):
                value = f[name][()] if name in f else f.attrs.get(name, '{}')
                if isinstance(value, np.ndarray):
                    value = (''.join(map(chr, value.ravel()))
                             if value.dtype.kind in 'ui' else value.flat[0])
                text[name] = json.loads(value)
            cells = {name: get(values) for name, values in f['M'].items()}
            n = len(cells['vol'])
            cells = {name: (values.ravel() if min(values.shape) == 1
                            and values.shape != cells['vol'].shape
                            else values) for name, values in cells.items()}
            daughters = [{name: get(values) for name, values
                          in f['D'][str(i + 1)].items()}
                         if str(i + 1) in f.get('D', {}) else {}
                         for i in range(n)]
            return cls(cells, daughters, **text)

    def merge_daughters(self, name='vol', min_frames=5):
        """A field for the daughters of each cell, as a single time series

        Later daughters replace earlier ones where they overlap.
        """
        merged = np.full(self.cells['vol'].shape, np.nan)
        for row, fields in zip(merged, self.daughters):
            for values in fields.get(name, ()):
                valid = np.isfinite(values)
                if valid.sum() >= min_frames:
                    row[valid] = values[valid]
        return merged

    @property
    def mothers(self):
        """Index of the mother for each cell, or -1 if there is none"""
        index = {key: i for i, key in enumerate(self._keys('cellNum'))}
        return np.array([index.get(key, -1) for key in self._keys('mothers')])

    def _keys(self, name):
        columns = (np.nan_to_num(self.cells[c]).astype(int).tolist()
                   for c in ('posNum', 'trapNum', name))
        return list(zip(*columns))

    def expand_lineages(self):
        """Precede each cell with the history of its mother, and so on

        Returns:
            A dict of all fields over time, with births and the added field
            `sisterLabel`. This is the other cell from the last division:
            either the current daughter, or before the first, the mother or
            its cell that divided from this one.
        """
        shape = self.cells['vol'].shape
        present = np.isfinite(self.cells['vol'])
        mothers, labels = self.mothers, self.cells['cellNum']
        fields = {name: values for name, values in self.cells.items()
                  if np.shape(values) == shape}
        fields['sisterLabel'] = fields['daughterLabel']
        expanded = {name: np.full(
            shape, np.nan if values.dtype.kind == 'f' else 0,
            dtype=values.dtype) for name, values in fields.items()}
        for row in range(shape[0]):
            lineage, cell = [], row
            while cell >= 0 and cell not in lineage:
                lineage.append(cell)
                cell = mothers[cell]
            if cell >= 0:  # a cell cannot be its own ancestor
                continue
            for generation, cell in enumerate(lineage[::-1]):
                if not present[cell].any():
                    continue
                start = present[cell].argmax()
                for name, values in fields.items():
                    expanded[name][row, start:] = values[cell, start:]
                if generation:
                    expanded['births'][row, start] = True
                    births = np.flatnonzero(self.cells['births'][cell])
                    last = np.flatnonzero(present[cell])[-1] + 1
                    stop = min(births[0] if len(births) else last, last)
                    expanded['sisterLabel'][row, start:stop] = labels[
                        mothers[cell]]
        return expanded


def _span(values):
    """First and last frame with a value, for each row"""
    present = np.isfinite(values)
    return (present.argmax(axis=1),
            values.shape[1] - 1 - present[:, ::-1].argmax(axis=1))


def _filter_daughters(volumes, times, small_volume, small_growth, join_volume,
                      min_frames):
    """Choose daughters to keep, joining any that were mistakenly split

    Args:
        volumes: Array with shape (daughters, frames).
        times: Time in hours for each frame.

    Returns:
        List of tuples with the rows to join for each daughter kept, in order
        of time. The last of these is the one to keep.
    """
    rows = np.flatnonzero(np.isfinite(volumes).any(axis=1))
    if not len(rows):
        return []
    starts, _ = _span(volumes[rows])
    rows = rows[np.argsort(starts, kind='stable')]
    v = volumes[rows]
    starts, ends = _span(v)
    with np.errstate(divide='ignore', invalid='ignore'):
        rates = (np.sign(np.nanargmax(v, axis=1) - np.nanargmin(v, axis=1))
                 * (np.nanmax(v, axis=1) - np.nanmin(v, axis=1))
                 / (times[ends] - times[starts]))
    keep = ~((np.nanmax(v, axis=1) < small_volume) & (rates < small_growth))
    rows, v, rates = rows[keep], v[keep], rates[keep]
    starts, ends = starts[keep], ends[keep]

    pairs = []
    for i in range(len(rows)):
        for j in np.flatnonzero(ends == starts[i] - 1):
            dt = times[starts[i]] - times[ends[j]]
            before, after = v[j, ends[j]], v[i, starts[i]]
            errors = (abs(before + rates[j] * dt - after),
                      abs(after - rates[i] * dt - before))
            error = np.nanmin(errors) if np.isfinite(errors).any() else np.inf
            if error < join_volume:
                pairs.append((error, j, i))
    following = {}
    for _, j, i in sorted(pairs):
        if j not in following and i not in following.values():
            following[j] = i
    chains = {}  # by last row
    for i in range(len(rows)):  # in order of time
        chain = chains.pop(next((j for j, k in following.items() if k == i),
                                None), ()) + (i,)
        chains[i] = chain
    found = []
    for chain in sorted(chains.values()):
        if np.isfinite(v[list(chain)]).any(axis=0).sum() >= min_frames:
            found.append(tuple(rows[list(chain)].tolist()))
    return found


def _cumulative(volumes, births, log):
    """Add back the volume lost at each birth

    Args:
        volumes: Volume (or its logarithm) of the mother.
        births: List of (frame, volume of the daughter).
        log: Whether volumes are logarithms.
    """
    valid = np.flatnonzero(np.isfinite(volumes))
    if not len(valid):
        return volumes
    first, last = valid[0], valid[-1]
    with np.errstate(divide='ignore'):
        linear = np.exp(volumes) if log else volumes.copy()
        for frame, volume in births:
            if first < frame <= last:
                linear[frame] += volume
        combined = np.log(linear) if log else linear
    changes = combined[first + 1:last + 1] - volumes[first:last]
    result = np.full(len(volumes), np.nan)
    result[first] = volumes[first]
    # Volumes do not change where they are not known
    result[first + 1:last + 1] = volumes[first] + np.cumsum(
        np.nan_to_num(changes))
    return result


def growth_rates(extracted, times, pixel_size, volume='conical',
                 method='spline', births='none', log=False,
                 full_daughters=True, filters=True, min_cell_frames=1,
                 width=None, daughter_width=None, small_volume=7.,
                 small_growth=10., join_volume=7., min_frames=5,
                 cells=None, messages=None):
    """Calculate growth rates for all cells

    Args:
        extracted: The `Extracted` data for one or more positions.
        times: Time in minutes with shape (positions, frames).
        pixel_size: Size in micrometres.
        volume: Type of volume, as one of `VOLUMES`.
        method: How to smooth volumes, as one of `METHODS`.
        births: How to treat the volume of mothers at births: 'none' ignores
            these, 'split' fits each cycle separately, and 'cumulative' adds
            the initial volume of each daughter.
        log: Use the logarithm of volumes, giving specific growth rates.
        full_daughters: Use all data for each daughter, which must also be
            selected. If False, use only that until the next birth.
        filters: Remove small or brief daughters and join those with
            interrupted tracks. Only applies with `full_daughters`.
        min_cell_frames: Leave out cells present for fewer frames, except as
            daughters.
        width: Number of frames for smoothing. By default, 7 for 'spline' and
            11 for 'savgol'.
        daughter_width: As for `width`. By default, 5 for 'spline'.
        small_volume, small_growth: Daughters are removed if both the maximum
            volume and average growth rate (per hour) are lower than these.
        join_volume: Largest difference in volume to join two daughters.
        min_frames: Daughters are removed if present in fewer frames.
        cells: Boolean for each cell, to choose which to include.
        messages: Optional list, to which any problems are added.

    Yields:
        The number of cells done.

    Returns:
        A `Growth`, as the value of the generator.
    """
    if method not in METHODS or births not in BIRTHS:
        raise BadParam('Unknown method for growth rates')
    if not pixel_size:
        raise BadParam('The pixel size is required')
    args = {'vol_type': volume, 'gr_method': method, 'birthHandling': births,
            'log_gr': log, 'full_daughters': full_daughters,
            'usefilters': filters, 'mW': width, 'dW': daughter_width,
            'smallVolThresh': small_volume,
            'smallGrowthThresh': small_growth, 'joinVolThresh': join_volume,
            'shortTPthresh': min_frames, 'pixel_size': pixel_size}
    messages = [] if messages is None else messages
    table = extracted.cells
    index, general = table.index, table.fields['']
    n_frames = extracted.n_frames
    all_times = np.full((len(table), n_frames), np.nan)
    known = np.asarray(times, dtype=float)[index['position'], :n_frames]
    all_times[:, :known.shape[1]] = known
    all_times /= 60
    all_volumes = get_volumes(general, volume, pixel_size)
    present = np.isfinite(general['area'])
    if np.isnan(all_times[present]).any():
        raise BadParam('Times are not known for all time points')
    chosen = present.sum(axis=1) >= min_cell_frames
    if cells is not None:
        chosen &= cells
    chosen = np.flatnonzero(chosen)
    if not len(chosen):
        raise BadParam('No cells were present for long enough')
    if not full_daughters:
        daughter_volumes = get_volumes(general, volume, pixel_size, True)

    # Any other fields, using the names from Matlab
    fields = {}
    for channel, found in table.fields.items():
        key = ''.join(c for c in channel if c.isascii()
                      and (c.isalnum() or c == '_'))
        for name, values in found.items():
            if name not in ('births', 'daughterLabel') and values.ndim == 2:
                fields['{}_{}'.format(key, name) if key else name] = (
                    values + (name in COORDINATES))

    def smooth(t, values, frames, order, increasing=False):
        if method == 'gp':
            return smooth_gp(t, values, log)
        if method == 'savgol':
            return smooth_savgol(t, values, frames or 11, order)
        return smooth_spline(t, values, frames or (5 if increasing else 7),
                             increasing)

    rows = {key: i for i, key in enumerate(zip(*(
        index[name].tolist() for name in ('position', 'trap', 'label'))))}
    result = {
        'times': all_times[chosen], 'vol': all_volumes[chosen],
        'births': general['births'][chosen].copy(),
        'daughterLabel': np.where(general['daughterLabel'][chosen] > 0,
                                  general['daughterLabel'][chosen], np.nan),
        'posNum': index['position'][chosen] + 1,
        'trapNum': index['trap'][chosen] + 1,
        'cellNum': index['label'][chosen],
        'mothers': np.where(index['mother'][chosen] > 0,
                            index['mother'][chosen], np.nan),
        **{name: values[chosen] for name, values in fields.items()},
        **{name: np.full((len(chosen), n_frames), np.nan)
           for name in ('svol', 'grs', 'd2v')}}
    all_daughters = []
    n_missing = 0
    for row, cell in enumerate(chosen):
        t, born = all_times[cell], np.flatnonzero(general['births'][cell])
        labels = general['daughterLabel'][cell]
        found = {}
        if full_daughters:
            place = index['position'][cell], index['trap'][cell]
            unique = dict.fromkeys(labels[labels > 0].tolist())
            sources = [rows[(*place, label)] for label in unique
                       if (*place, label) in rows]
            n_missing += len(unique) - len(sources)
            chains = [(i,) for i in range(len(sources))]
            if filters and sources:
                chains = _filter_daughters(
                    all_volumes[sources], t, small_volume, small_growth,
                    join_volume, min_frames)
            kept = [sources[chain[-1]] for chain in chains]

            def join(values):
                joined = values[kept]
                for new, chain in zip(joined, chains):
                    for i in chain[:-1]:
                        frames = np.isfinite(all_volumes[sources[i]])
                        new[frames] = values[sources[i], frames]
                return joined

            if kept:
                found = {'times': np.tile(t, (len(kept), 1)),
                         'vol': join(all_volumes),
                         **{name: join(values)
                            for name, values in fields.items()}}
            if filters:
                result['births'][row] = False
                result['daughterLabel'][row] = np.nan
                if kept:
                    starts, ends = _span(found['vol'])
                    result['births'][row, starts] = True
                    for i, source in enumerate(kept):
                        stop = (ends[i] if i == len(kept) - 1
                                else min(ends[i], starts[i + 1]))
                        result['daughterLabel'][
                            row, starts[i]:stop + 1] = index['label'][source]
        elif len(born):
            stops = np.r_[born[1:], n_frames]
            inside = ((np.arange(n_frames) >= born[:, None])
                      & (np.arange(n_frames) < stops[:, None]))
            found = {name: np.where(inside, values[cell], np.nan)
                     for name, values in (('times', all_times),
                                          ('vol', daughter_volumes))}

        with np.errstate(divide='ignore'):
            values = np.log(all_volumes[cell]) if log else all_volumes[cell]
            daughters = found.get('vol', np.zeros((0, n_frames)))
            daughters = np.log(daughters) if log else daughters
        parts = [slice(0, n_frames)]
        if births == 'split':
            edges = np.r_[0, np.flatnonzero(result['births'][row]), n_frames]
            parts = [slice(a, b) for a, b in zip(edges, edges[1:])]
        elif births == 'cumulative' and found:
            first, _ = _span(found['vol'])
            values = _cumulative(values, [
                (frame, volumes[frame]) for frame, volumes
                in zip(first, found['vol']) if np.isfinite(volumes[frame])],
                log)
        for part in parts:
            smoothed = smooth(t[part], values[part], width, 3)
            for name, new in zip(('svol', 'grs', 'd2v'), smoothed):
                result[name][row, part] = new
        if found:
            smoothed = np.stack([smooth(t, v, daughter_width, 4, True)
                                 for v in daughters], axis=1)
            found.update(zip(('svol', 'grs', 'd2v'), smoothed))
        all_daughters.append(found)
        yield row + 1
    if n_missing:
        messages.append('{} daughters were left out as they were not '
                        'selected'.format(n_missing))
    return Growth(result, all_daughters, args, {
        'extraction': extracted.settings})
