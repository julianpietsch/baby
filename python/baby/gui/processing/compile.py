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
"""Results for groups of positions, combined from what was extracted"""
import csv
import re

import numpy as np

from baby.errors import BadParam

from ..model.extracted import COORDINATES, Extracted, combine
from .growth import growth_rates
from .log import protocol


def load_extracted(experiment, indices):
    """Combine the extracted data of several positions"""
    items = []
    for i in indices:
        path = experiment.position_file(experiment.positions[i], 'extracted')
        if not path.is_file():
            raise BadParam('First extract data for {}'.format(
                experiment.positions[i]))
        items.append(Extracted.load(path, i))
    return combine(items)


def _file_name(name):
    return re.sub(r'[^\w.-]+', '_', name)


def save_tables(experiment, extracted, folder, cells=None):
    """Save each field to a CSV file

    Rows are for cells and columns for time points. These, traps and
    coordinates are all numbered from 1.

    Args:
        experiment: The `Experiment`.
        extracted: The `Extracted` data.
        folder: Where to save, created if necessary.
        cells: Boolean for each cell, to choose which to include.
    """
    folder.mkdir(parents=True, exist_ok=True)
    table = extracted.cells
    if cells is not None:
        table = table.select(cells)
    index = table.index
    rows = [(experiment.positions[p], t + 1, label, mother or '')
            for p, t, label, mother in zip(*(
                index[name].tolist()
                for name in ('position', 'trap', 'label', 'mother')))]
    for channel, fields in table.fields.items():
        for name, values in fields.items():
            if values.ndim != 2:
                continue
            if name in COORDINATES:
                values = values + 1
            if values.dtype == bool:
                values = values.astype(int)
            path = folder / (_file_name('{}.{}'.format(channel, name)
                                        if channel else name) + '.csv')
            with open(path, 'w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(['position', 'trap', 'cell', 'mother',
                                 *range(1, values.shape[1] + 1)])
                for row, found in zip(rows, values.tolist()):
                    writer.writerow([*row, *(
                        '' if value != value else value for value in found)])


def compile_groups(experiment, groups, times=None, growth=True, tables=False,
                   min_cell_frames=1, save_daughters=True, pixel_size=None,
                   **options):
    """Save the results for each group of positions

    This saves `compiled.h5` for all of these positions together, and for each
    group, `chamberResults_<group>.h5` with growth rates.

    Args:
        experiment: The `Experiment`.
        groups: Dict with a list of position indices for each group.
        times: Time in minutes with shape (positions, frames). By default,
            those of the experiment.
        growth: Whether to calculate growth rates.
        tables: Whether to also save CSV files, to `tables/<group>`.
        min_cell_frames: Leave out cells that are present for fewer frames.
        save_daughters: Whether to save separate fields for each daughter.
        pixel_size: Size in micrometres, if not that of the experiment.
        options: See :py:func:`growth_rates`.

    Yields:
        Fraction of all cells done.
    """
    times = experiment.times if times is None else times
    if growth and times is None:
        raise BadParam('The time interval is required')
    pixel_size = pixel_size or experiment.pixel_size
    if growth and not pixel_size:
        raise BadParam('The pixel size is required')
    if not groups or not all(groups.values()):
        raise BadParam('Choose at least one group, each with positions')
    names = [_file_name(name) for name in groups]
    if len(set(map(str.lower, names))) < len(names):
        raise BadParam('Names of groups are too similar')
    with protocol(experiment, 'compiling cell information',
                  groups=', '.join(groups), min_time_points=min_cell_frames,
                  **options) as log:
        indices = sorted(set().union(*groups.values()))
        everything = load_extracted(experiment, indices)
        everything.save(experiment.folder / 'compiled.h5')
        total = sum(np.isin(everything.cells.index['position'], group).sum()
                    for group in groups.values())
        done = 0
        yield 0.
        for (group, positions), name in zip(groups.items(), names):
            extracted = combine([Extracted(
                everything.cells.select(np.isin(
                    everything.cells.index['position'], positions)),
                settings=everything.settings)])
            present = np.isfinite(extracted.cells.fields['']['area'])
            if tables:
                save_tables(experiment, extracted,
                            experiment.folder / 'tables' / name,
                            present.sum(axis=1) >= min_cell_frames)
            if growth:
                log.message('Calculating growth rates for {}'.format(group))
                messages = []
                steps = growth_rates(
                    extracted, times, pixel_size,
                    min_cell_frames=min_cell_frames, messages=messages,
                    **options)
                while True:
                    try:
                        n = next(steps)
                    except StopIteration as stop:
                        result = stop.value
                        break
                    yield (done + n) / total
                result.meta['group'] = group
                result.save(experiment.folder / (
                    'chamberResults_{}.h5'.format(name)), save_daughters)
                for message in messages:
                    log.message(message)
            done += len(extracted.cells)
            yield done / total
