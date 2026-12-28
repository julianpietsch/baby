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
"""Tests for extraction of data, growth rates and exports in the GUI"""
import csv
import os
from importlib.util import find_spec
from pathlib import Path

import h5py
import numpy as np
import pytest

from baby.errors import BadParam, MissingDependency
from baby.gui.convert import cli
from baby.gui.images.readers import open_images
from baby.gui.model import Cell, Experiment, Trap
from baby.gui.model.extracted import (COORDINATES, FRAME_FIELDS, TRAP_FIELDS,
                                      Extracted, Table, combine)
from baby.gui.processing.compile import compile_groups, load_extracted
from baby.gui.processing.export import export_training
from baby.gui.processing.extract import extract, extract_position
from baby.gui.processing.growth import (Growth, _cumulative,
                                        _filter_daughters, get_volumes,
                                        growth_rates, smooth_savgol,
                                        smooth_spline)
from baby.gui.processing.lineage import (assign_mothers, current_daughters,
                                         select_by_presence, select_cells)
from baby.gui.processing.measures import (Shape, _find_nucleus,
                                          _nuclear_background)
from baby.io import TrainValPairs, load_paired_images

import matlab_experiment
import measured_cells
from synthetic_experiment import make_experiment

REFERENCE = np.load(Path(__file__).parent / 'gui-data/matlab-extracted.npz')
MACHINE = {
    'experiment_background': [210, 220], 'shift_model': 'quadratic',
    'shift_coefs': [[[1.3, .001, 0, 0, 1e-5, 0], [-.7, 0, .002, 1e-5, 0, 0]],
                    [[.2, 0, 0, 0, 0, 0], [2.4, 0, 0, 0, 0, 0]]]}

needs_qt = pytest.mark.skipif(
    not os.environ.get('QT_API') and not (
        find_spec('qtpy') and find_spec('pyqtgraph')
        and any(map(find_spec, ('PySide6', 'PyQt6')))),
    reason='no Qt binding installed')


def finish(steps):
    """Value of a generator"""
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value


def reference(prefix):
    return {name[len(prefix) + 1:]: REFERENCE[name]
            for name in REFERENCE.files if name.startswith(prefix + '/')}


# Comparison to Matlab

@pytest.mark.parametrize('method, projection, options', [
    ('standard', 'max', {}), ('dilated', 'mean', {}),
    ('nuclear marker', 'max', {'nuclear_channel': 'b'}),
    ('nuclear', 'std', {}), ('peaks', 'max', {}),
    ('mother machine', 'max', MACHINE)])
def test_measures(method, projection, options):
    position, images = measured_cells.make_position(
        method == 'mother machine')
    found = finish(extract_position(
        position, lambda channel, frame: images['ab'.index(channel)][frame],
        ['a', 'b'], method, projection, pixel_size=.08, **options))
    expected = reference(method)
    assert len(expected) > 20
    for name, values in expected.items():
        channel, name = int(name[0]), name[2:]
        table = (found.traps if name in TRAP_FIELDS else
                 found.frames if name in FRAME_FIELDS else found.cells)
        fields = table.fields['ab'[channel]]
        actual = fields[name] if name in fields else table.fields[''][name]
        actual = np.nan_to_num(actual + (name in COORDINATES))
        assert np.allclose(np.squeeze(actual), np.squeeze(values),
                           rtol=1e-6, atol=1e-6), name


@pytest.mark.parametrize('job, options', list(enumerate([
    {}, {'log': True, 'births': 'split'}, {'births': 'cumulative'},
    {'method': 'savgol', 'filters': False},
    {'method': 'savgol', 'filters': False, 'births': 'cumulative',
     'log': True},
    {'births': 'cumulative', 'full_daughters': False}])))
def test_growth_rates(job, options):
    extracted, times = volumes()
    found = finish(growth_rates(
        extracted, times, 1, cells=extracted.cells.index['mother'] == 0,
        **options))
    for name, expected in reference('growth/j{}'.format(job + 1)).items():
        if name.startswith('c'):
            row, name = name.split('/')
            actual = found.daughters[int(row[1:]) - 1][name]
        else:
            actual = found.cells[name]
            if job == 4 and name in ('svol', 'grs', 'd2v'):
                # Matlab ignored one of two daughters born together
                actual, expected = actual[[0, 2]], expected[[0, 2]]
            if job == 1 and name in ('svol', 'grs', 'd2v'):
                # Matlab left out the last time point, so the fit differs
                births = np.flatnonzero(found.cells['births'].any(axis=0))
                assert np.isfinite(actual[:, -1]).all()
                stop = births[-1]
                actual, expected = actual[:, :stop], expected[:, :stop]
        assert np.allclose(actual, expected, atol=1e-5, rtol=1e-6,
                           equal_nan=True), name


def test_assign_mothers():
    for trap, expected in zip(measured_cells.bud_probabilities(),
                              REFERENCE['mothers']):
        trap.mothers = {99: 1}
        assign_mothers(trap)
        assert trap.mothers == {i + 1: mother for i, mother
                                in enumerate(expected.tolist()) if mother}


def test_lineage():
    position, _ = measured_cells.make_position()
    for trap in position.traps:
        trap.selected, trap.mothers = {1, 2, 3}, {2: 1, 3: 1}
    found = finish(extract_position(position, None, [], 'shape'))
    assert found.cells.index['mother'].tolist() == [0, 1, 1] * 4
    for name, expected in reference('lineage').items():
        actual = np.nan_to_num(found.cells.fields[''][name])
        assert np.allclose(actual, expected.clip(0)), name


# Measures

def volumes():
    """Extracted data and times for all of the cells"""
    cells = measured_cells.volumes()
    volume = np.array([cell[3] for cell in cells])
    births = np.zeros(volume.shape, bool)
    labels, daughter = np.zeros(volume.shape, int), np.full(volume.shape,
                                                            np.nan)
    for trap_index in range(3):
        rows = [i for i, cell in enumerate(cells) if cell[0] == trap_index]
        trap = Trap(mothers={cells[i][1]: cells[i][2] for i in rows[1:]})
        for f in range(volume.shape[1]):
            trap.cells[f] = {cells[i][1]: None for i in rows
                             if np.isfinite(volume[i, f])}
        current, born = current_daughters(trap, 1, range(volume.shape[1]))
        births[rows[0], born] = True
        for f, label in current.items():
            if label in trap.cells[f]:
                labels[rows[0], f] = label
                daughter[rows[0], f] = volume[rows[label - 1], f]
    index = {name: np.array([cell[i] for cell in cells])
             for i, name in enumerate(('trap', 'label', 'mother'))}
    index['position'] = np.zeros(len(cells), int)
    return Extracted(Table(index, {'': {
        'area': volume * 3, 'volume': volume, 'daughterVolume': daughter,
        'births': births, 'daughterLabel': labels}})), (
            5. * np.arange(volume.shape[1])[None])


def run_method(method, **options):
    position, images = measured_cells.make_position(
        method == 'mother machine')
    return finish(extract_position(
        position, lambda channel, frame: images[0][frame], ['a'], method,
        **options))


def test_nuclear_variants():
    """These could not run in Matlab"""
    found = run_method('nuclear variants', pixel_size=.1, zx_ratio=.2)
    fields = {name: values[0] for name, values
              in found.cells.fields['a'].items()}
    assert np.isfinite(list(fields.values())).all()
    assert np.allclose(fields['alphaRadiusArea'],
                       np.pi * fields['alphaRadius']**2)
    assert (abs(fields['ksOptBgdQuantile'] - .5) < .5).all()
    assert np.allclose(fields['nucEstConvDW'], fields['nucEstConv'],
                       rtol=.1)
    assert (fields['nucEstConv3'] > 0).all()
    # Without the distance between z sections, this is not possible
    found = run_method('nuclear variants', pixel_size=.1)
    assert np.isnan(found.cells.fields['a']['nucEstConv3']).all()


def test_nuclear_background():
    rng, phi = np.random.default_rng(0), np.arange(8) * np.pi / 4
    shape = Shape(Cell(np.array([40., 40.]), np.full(8, 20.), phi), (81, 81))
    rows, columns = np.indices(shape.mask.shape) + shape.start[:, None, None]
    image = (200 + 300 * shape.mask + 900 * np.exp(
        -((rows - 42)**2 + (columns - 37)**2) / (2 * 2.5**2))
        + rng.normal(0, 10, shape.mask.shape))
    _, peak = _find_nucleus(image, shape)
    assert (abs(peak + shape.start - (42, 37)) <= 1).all()
    background, quantile, radius = _nuclear_background(image, shape, peak)
    assert abs(background - 500) < 3 and .3 < quantile < .5
    # This contains 95% of a Gaussian with an s.d. of 2.5 pixels
    assert abs(radius - 2.5 * 2.45) < 1


def test_mother_machine_background():
    """Only pixels in cells of the same trap are left out"""
    found = run_method('mother machine', pixel_size=.08)
    traps = found.traps.fields
    assert found.traps.index['trap'].tolist() == [0, 1, 2, 3]
    assert np.allclose(traps['a']['trapBgdMedian'], 200, atol=15)
    position, _ = measured_cells.make_position(True)
    assert traps['']['trapNCells'].tolist() == [
        [len(trap.cells[f]) for f in range(3)] for trap in position.traps]
    assert (traps['a']['trapBgdArea'] > 61 * 31).all()


def test_cells_at_edges():
    """Tiny cells at the edge of a trap, which is itself partly outside"""
    position, images = measured_cells.make_position()
    position.centres[:, 0] = (2, 3)
    trap = position.traps[0]
    phi = np.arange(4) * np.pi / 2
    trap.cells[0] = {1: Cell(np.array([0., 0.]), np.full(4, 1.), phi),
                     2: Cell(np.array([60., 60.]), np.full(4, .4), phi)}
    for method in ('standard', 'nuclear marker', 'dilated', 'peaks',
                   'nuclear variants', 'mother machine'):
        found = finish(extract_position(
            position, lambda channel, frame: images[0][frame], ['a'],
            method, nuclear_channel='a' if method == 'nuclear marker'
            else None, pixel_size=.1, zx_ratio=.2))
        assert np.isfinite(found.cells.fields['a']['mean'][:2, 0]).all()


# Growth

def test_spline_constraints():
    rng = np.random.default_rng(0)
    times = np.arange(40.) / 12
    values = 20 + np.sin(times * 3) * 5 + rng.normal(0, .5, 40)
    free, up = (smooth_spline(times, values, 5, increasing)
                for increasing in (False, True))
    assert free[1].min() < -1 and up[1].min() > -1e-9
    # Derivatives are consistent, and natural at each end
    for result in (free, up):
        assert np.allclose(np.gradient(result[0], times)[1:-1],
                           result[1, 1:-1], atol=.5)
        assert np.allclose(result[2, [0, -1]], 0, atol=1e-9)
    # Constant and minimal data
    assert np.allclose(smooth_spline(times, np.full(40, 3.), 5, True)[0], 3)
    assert np.isnan(smooth_spline(times, np.full(40, np.nan), 5)).all()
    pair = np.full(40, np.nan)
    pair[[3, 5]] = 1, 2
    for smooth in (smooth_spline, smooth_savgol):
        assert np.allclose(smooth(times, pair, 5)[0, 3:6], (1, 1.5, 2))


def test_filter_daughters():
    times = np.arange(40) / 12
    track = np.full((5, 40), np.nan)
    growing = 5 + .5 * np.arange(40)
    # Three parts of one track, in the wrong order, then two other cells
    track[2, 5:12], track[0, 12:20], track[1, 20:30] = (
        growing[5:12], growing[12:20], growing[20:30])
    track[3, 2:20] = 3   # debris
    track[4, 31:34] = 9  # brief
    chains = _filter_daughters(track, times, 7, 10, 7, 5)
    assert chains == [(2, 0, 1)]
    assert _filter_daughters(track, times, 0, 0, 0, 1) == [
        (3,), (2,), (0,), (1,), (4,)]
    assert _filter_daughters(track[:0], times, 7, 10, 7, 5) == []


def test_cumulative():
    values = np.array([np.nan, 10, 11, 7, 8, np.nan, 9])
    found = _cumulative(values, [(3, 5), (3, 1), (1, 50)], False)
    assert np.allclose(found[1:5], (10, 11, 13, 14))
    logs = _cumulative(np.log(values), [(3, 6)], True)
    assert np.allclose(np.exp(logs[1:5]), (10, 11, 13, 13 * 8 / 7))


def test_volumes():
    fields = {'area': np.array([[100.]]), 'volume': np.array([[500.]]),
              'ellipseMajor': np.array([[14.]]),
              'ellipseMinor': np.array([[10.]])}
    for kind, expected in (
            ('conical', 500 / 8), ('conical-corrected', 600 / 8),
            ('fromarea', 4 / 3 * np.pi * (100 / np.pi)**1.5 / 8),
            ('ellipsoid', np.pi / 6 * 1400 / 8), ('length', 7),
            ('area', 25),
            ('rod', (100 * np.pi + 4 / 3 * np.pi * 125) / 8)):
        assert np.isclose(get_volumes(fields, kind, .5), expected), kind
    with pytest.raises(BadParam):
        get_volumes(fields, 'conical', .5, True)


def test_gaussian_process():
    extracted, times = volumes()
    steps = growth_rates(extracted, times, 1, method='gp',
                         cells=extracted.cells.index['label'] == 2)
    if not find_spec('gaussianprocessderivatives'):
        with pytest.raises(MissingDependency):
            finish(steps)
        return
    found = finish(steps)
    present = np.isfinite(found.cells['vol'])
    # Volumes increase by 1.6 for each five minutes
    assert np.allclose(np.nanmean(found.cells['grs'], axis=1), 1.6 * 12,
                       rtol=.2)
    assert np.array_equal(np.isfinite(found.cells['svol']), present)


def test_expand_lineages(tmp_path):
    n = 6
    nan = np.nan
    vol = np.array([[1, 2, 3, 2, 3, 4], [nan, nan, nan, 1, 2, 2],
                    [nan, nan, nan, nan, nan, 1]])
    growth = Growth({
        'vol': vol, 'posNum': np.ones(3), 'trapNum': np.ones(3),
        'cellNum': np.array([1, 2, 3]), 'mothers': np.array([nan, 1, 2]),
        'births': np.array([[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1],
                            [0] * n], bool),
        'daughterLabel': np.array([[nan] * 3 + [2.] * 3,
                                   [nan] * 5 + [3], [nan] * n])},
        [{'vol': vol[[1]]}, {'vol': vol[[2]]}, {}], {'a': 1}, {'µ': 'x'})
    growth.save(tmp_path / 'a.h5')
    loaded = Growth.load(tmp_path / 'a.h5')
    assert loaded.args == {'a': 1} and loaded.meta == {'µ': 'x'}
    assert loaded.daughters[2] == {}
    for item in (growth, loaded):
        assert item.mothers.tolist() == [-1, 0, 1]
        found = item.expand_lineages()
        assert found['vol'].tolist() == [
            [1, 2, 3, 2, 3, 4], [1, 2, 3, 1, 2, 2], [1, 2, 3, 1, 2, 1]]
        assert found['births'].astype(int).tolist() == [
            [0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 0, 1]]
        assert np.nan_to_num(found['sisterLabel']).tolist() == [
            [0, 0, 0, 2, 2, 2], [0, 0, 0, 1, 1, 3], [0, 0, 0, 1, 1, 2]]
        merged = item.merge_daughters(min_frames=1)
        assert np.array_equal(merged[:2], vol[1:], equal_nan=True)


# Selection

def make_trap(*spans):
    trap = Trap()
    for label, (start, stop) in enumerate(spans, 1):
        for frame in range(start, stop):
            trap.cells.setdefault(frame, {})[label] = None
    return trap


def test_selection():
    trap = make_trap((0, 10), (2, 4), (6, 10), (0, 6))
    trap.mothers = {2: 1, 3: 4}

    def select(*args, **options):
        n = select_by_presence(trap, range(10), *args, **options)
        return n, trap.selected

    assert select() == (2, {1, 4})
    assert select(.4, 9) == (3, {1, 3, 4})
    assert select(daughters=True) == (2, {1, 2, 3, 4})
    assert select(after=8) == (1, {1})
    assert select(.1, 9, by=1) == (2, {1, 4})
    assert select(max_cells=1, daughters=True) == (1, {1, 2})


def test_simultaneous_births():
    trap = make_trap((0, 10), (2, 9), (2, 9), (5, 6))
    trap.mothers = {2: 1, 3: 1, 4: 1}
    current, births = current_daughters(trap, 1, range(10))
    assert births == [2, 3, 5]
    assert current == {2: 2, 3: 3, 4: 3, 5: 4, 6: 4, 7: 4, 8: 4, 9: 4}


# Whole experiments

@pytest.fixture
def experiment(tmp_path):
    experiment = make_experiment(tmp_path / 'expt', 8, 2)
    experiment.segmented[:] = experiment.tracked[:] = True
    experiment.groups = {'wild type': [0], 'µ/mutant': [0, 1]}
    experiment.save()
    return experiment


def run_all(experiment, **options):
    with open_images(experiment) as reader:
        finish(select_cells(experiment, [0, 1], 'all'))
        return finish(extract(experiment, reader, [experiment.channels[-1]],
                              **options))


def test_extract(experiment):
    channel = experiment.channels[-1]
    run_all(experiment, sections=[[0]])
    saved = Experiment.load(experiment.folder)
    assert saved.extraction == {
        'method': 'standard', 'channels': [channel], 'projection': 'max',
        'sections': [[0]]}
    assert saved.selection == {'how': 'all'}
    text = (experiment.folder / 'log.txt').read_text(encoding='utf-8')
    assert 'Successfully completed extracting cell information' in text
    found = Extracted.load(experiment.position_file('pos002', 'extracted'))
    position = experiment.load_position('pos002')
    assert len(found.cells) == sum(len(t.labels) for t in position.traps)
    assert set(found.cells.index['position']) == {1}
    row = 3
    trap, label = (found.cells.index[name][row] for name in ('trap', 'label'))
    frame = np.flatnonzero(np.isfinite(
        found.cells.fields['']['area'][row]))[0]
    mask = position.traps[trap].cells[frame][label].mask(position.trap_shape)
    with open_images(experiment) as reader:
        image = reader.read(1, channel, frame)[..., 0]
    start = position.centres[frame, trap].astype(int) - 30
    rows, columns = np.argwhere(mask).T + start[:, None]
    assert np.isclose(found.cells.fields[channel]['mean'][row, frame],
                      image[rows, columns].mean())
    assert found.settings == saved.extraction


def test_extract_errors(experiment):
    with open_images(experiment) as reader:
        for options in (
                {'channels': ()}, {'channels': ['x']}, {'method': 'x'},
                {'projection': 'x'}, {'sections': [None, None]},
                {'sections': [[4]]}, {'reassign_mothers': True}):
            finish(select_cells(experiment, [0, 1], 'all'))
            with pytest.raises(BadParam):
                finish(extract(experiment, reader, **{
                    'channels': experiment.channels[-1:], **options}))
    # Images are not required for shapes
    finish(extract(experiment, None, method='shape'))


def test_corrections(experiment):
    channel = experiment.channels[-1]
    shape = experiment.load_position('pos001').image_shape
    run_all(experiment)
    path = experiment.position_file('pos001', 'extracted')
    before = Extracted.load(path).cells.fields[channel]['mean']
    run_all(experiment, corrections={channel: {
        'dark_field': np.full(shape, 10.), 'flat_field': np.full(shape, 2.)}})
    after = Extracted.load(path).cells.fields[channel]['mean']
    assert np.allclose(after, (before - 10) / 2, equal_nan=True)


def test_compile(experiment):
    with pytest.raises(BadParam):  # nothing extracted
        finish(compile_groups(experiment, experiment.groups))
    run_all(experiment)
    steps = list(compile_groups(experiment, experiment.groups, tables=True))
    assert steps[0] == 0 and steps[-1] == 1 and steps == sorted(steps)
    both = Extracted.load(experiment.folder / 'compiled.h5')
    assert set(both.cells.index['position']) == {0, 1}
    folder = experiment.folder / 'tables'
    names = sorted(path.name for path in folder.iterdir())
    assert names == ['wild_type', 'µ_mutant']
    with open(folder / 'µ_mutant' / 'xloc.csv', encoding='utf-8') as file:
        rows = list(csv.reader(file))
    assert len(rows) == len(both.cells) + 1
    assert rows[0][:5] == ['position', 'trap', 'cell', 'mother', '1']
    assert rows[1][:2] == ['pos001', '1'] and rows[-1][0] == 'pos002'
    values = both.cells.fields['']['xloc'] + 1
    assert np.allclose([float(row[4]) if row[4] else np.nan
                        for row in rows[1:]], values[:, 0], equal_nan=True)

    path = experiment.folder / 'chamberResults_wild_type.h5'
    with h5py.File(path) as f:  # as for Matlab
        n = len(load_extracted(experiment, [0]).cells)
        assert f['M/vol'].shape == (8, n)
        assert f['M/births'].dtype == 'uint8'
        assert f['M/trapNum'].shape == (1, n) or f['M/trapNum'].shape == (
            n, 1)
        assert f['M/trapNum'][()].min() == 1
        assert ''.join(map(chr, f['args'][()].ravel())).startswith('{')
    found = Growth.load(path)
    assert found.meta['group'] == 'wild type'
    assert len(found.daughters) == n


def test_compile_errors(experiment):
    run_all(experiment)
    with pytest.raises(BadParam):
        finish(compile_groups(experiment, {}))
    with pytest.raises(BadParam):
        finish(compile_groups(experiment, {'a b': [0], 'A/b': [1]}))
    with pytest.raises(BadParam):
        finish(compile_groups(experiment, {'a': [0]}, min_cell_frames=99))
    experiment.times = None
    with pytest.raises(BadParam):
        finish(compile_groups(experiment, {'a': [0]}))
    finish(compile_groups(experiment, {'a': [0]}, growth=False))
    with open_images(experiment) as reader:  # different settings
        finish(extract(experiment, reader, experiment.channels[-1:],
                       'dilated', [1]))
    with pytest.raises(BadParam):
        load_extracted(experiment, [0, 1])


def test_combine():
    def make(n_frames, position):
        return Extracted(Table(
            {'position': np.array([position]), 'trap': np.array([0]),
             'label': np.array([1])},
            {'': {'area': np.ones((1, n_frames)),
                  'births': np.ones((1, n_frames), bool)}}), settings={'a': 1})

    found = combine([make(3, 0), Extracted(), make(5, 2)])
    assert found.cells.index['position'].tolist() == [0, 2]
    fields = found.cells.fields['']
    assert np.isnan(fields['area'][0]).tolist() == [False] * 3 + [True] * 2
    assert fields['births'].sum() == 8 and fields['births'].dtype == bool
    with pytest.raises(BadParam):
        combine([Extracted()])


def test_postprocessing(experiment):
    """The program baby-fit-grs can be used with the results"""
    pytest.importorskip('gaussianprocessderivatives')
    from baby.postprocessing import fit_gr_data
    run_all(experiment)
    finish(compile_groups(experiment, {'a': [0]}))
    path = experiment.folder / 'chamberResults_a.h5'
    before = Growth.load(path)
    fit_gr_data(str(path))
    after = Growth.load(path)
    assert after.cells['grs_std'].shape == before.cells['grs'].shape
    assert not np.allclose(after.cells['grs'], before.cells['grs'],
                           equal_nan=True)


def test_from_matlab(tmp_path):
    matlab_experiment.write_plain(tmp_path)
    cli.convert(tmp_path, plain=True)
    experiment = Experiment.load(tmp_path / 'baby-gui')
    found = load_extracted(experiment, [0])
    assert found.cells.index['label'].tolist() == [1, 1]
    assert found.cells.index['trap'].tolist() == [0, 1]
    area = found.cells.fields['']['area']
    assert np.isnan(area[0, 0]) and area[1].tolist() == [4, 5, 6, 7]


# Images for training

def test_export_training(experiment, tmp_path):
    folder = tmp_path / 'out'
    folder.mkdir()
    position = experiment.load_position('pos002')
    trap = position.traps[1]
    trap.mothers = {2: 1}
    experiment.save_position(position)
    experiment.marks = {'isCurated': {(1, 1, frame) for frame in range(8)}
                        | {(0, 2, 3)}}
    channel = experiment.channels[0]
    with open_images(experiment) as reader:
        paths = list(export_training(experiment, reader, folder, [channel],
                                     pixel_size=.263, weight=2))
        image = reader.read(1, channel, 4)
    assert len(paths) == 9 and len(list(folder.iterdir())) == 18
    pairs = load_paired_images(folder.glob('*.png'), typeA=channel)
    assert len(pairs) == 9
    found = pairs['pos002_trap002_tp0005']
    pixels, info = found[channel]
    start = position.centres[4, 1].astype(int) - 30
    part = tuple(slice(i, i + 61) for i in start)
    assert np.array_equal(pixels, image[part]) and pixels.dtype == image.dtype
    assert [info[key] for key in ('position', 'trap', 'tp', 'pixel_size')] == [
        2, 2, 5, .263]
    outlines, info = found['segoutlines']
    cells = trap.cells[4]
    assert info['cellLabels'] == list(cells) and info['weight'] == 2
    assert info['experimentID'] == 'synthetic-1'
    assert info['buds'] == [2 if label == 1 and 2 in cells else 0
                            for label in cells]
    for i, cell in enumerate(cells.values()):
        assert np.array_equal(outlines[..., i] > 0, cell.mask(
            position.trap_shape, fill=False))

    data = TrainValPairs()
    data.add_from(folder, img_suffix=channel)
    assert sum(data.ncells) == sum(
        len(t.cells[f]) for p, t, f in (
            [(1, trap, f) for f in range(8)]
            + [(0, experiment.load_position('pos001').traps[2], 3)]))


def test_export_choices(experiment, tmp_path):
    folder = tmp_path / 'out'
    folder.mkdir()

    def export(channels=(), **options):
        return [Path(path).name for path in export_training(
            experiment, None, folder, channels, **options)]

    assert export(mark=None, traps=[0], frames=[1, 2], indices=[1]) == [
        'pos002_trap001_tp0002_', 'pos002_trap001_tp0003_']
    assert export(items=[(0, 1, 2)]) == ['pos001_trap002_tp0003_']
    for options in ({'mark': 'x'}, {'channels': ['x']},
                    {'mark': None, 'focus': True}):
        with pytest.raises(BadParam):
            export(**options)
    channel = experiment.channels[0]
    experiment.transform.flat_fields[0] = np.full((150, 200), 2.)
    with pytest.raises(BadParam):
        export([channel], items=[(0, 1, 2)])


# Windows

@pytest.fixture
def show(experiment, monkeypatch):
    """Function to make dialogs, and a list of any messages that they show"""
    pytest.importorskip('qtpy')
    from baby.gui import qt  # noqa: F401
    from qtpy.QtWidgets import QApplication, QMessageBox

    app = QApplication.instance() or QApplication([])
    messages, dialogs = [], []

    def message(parent, title, text, *args):
        messages.append(text)
        return QMessageBox.StandardButton.Yes

    for name in ('critical', 'warning'):
        monkeypatch.setattr(QMessageBox, name, message)
    with open_images(experiment) as reader:
        def show(kind, reader=reader):
            from baby.gui.ui import extract as module
            dialog = getattr(module, kind)(None, experiment, reader)
            dialog.show()
            dialogs.append(dialog)
            return dialog

        show.messages, show.app = messages, app
        yield show
        for dialog in dialogs:
            dialog.close()


@needs_qt
def test_windows(show, experiment, tmp_path):
    dialog = show('ExtractDialog')
    assert [use.isChecked() for use, _, _ in dialog.channels] == [
        name != 'Brightfield' for name in experiment.channels]
    for name in ('CompileDialog', 'ExtractDialog'):
        dialog = show(name)
        if name == 'ExtractDialog':
            position = experiment.load_position('pos001')
            finish(select_cells(experiment, [0, 1], 'none'))
        assert not dialog.run()
        assert 'First' in show.messages.pop()

    dialog = show('SelectDialog')
    dialog.duration.setText('2')
    dialog.by.setText('1')
    dialog.daughters.setChecked(True)
    assert dialog.run() and 'replace' in show.messages.pop()
    assert experiment.selection == {
        'how': 'presence', 'fraction': .8, 'duration': 2, 'by': 0,
        'daughters': True}
    position = experiment.load_position('pos001')
    for trap in position.traps:
        assert set(trap.cells[0]) <= trap.selected

    dialog = show('ExtractDialog')
    dialog.method.setCurrentText('Spots')
    assert dialog.options['peaks'].isVisible()
    assert dialog.options['z'].isVisible()
    assert not dialog.options['mother machine'].isVisible()
    dialog.spacing.setText('0.5')
    _, projection, sections = dialog.channels[-1]
    projection.setCurrentText('mean')
    sections.setText('1')
    assert dialog.run() and not show.messages
    assert experiment.extraction['method'] == 'peaks'
    assert experiment.extraction['z_spacing'] == .5
    dialog = show('ExtractDialog')  # keeps settings
    assert dialog.method.currentText() == 'Spots'
    assert dialog.channels[-1][1].currentText() == 'mean'
    assert dialog.channels[-1][2].text() == '1'

    dialog = show('CompileDialog')
    assert dialog.by_group.isChecked() and not dialog.name.isEnabled()
    dialog.tables.setChecked(True)
    dialog.filters.setChecked(False)
    assert not dialog.filter_options.isEnabled()
    assert dialog.run() and not show.messages
    found = Growth.load(experiment.folder / 'chamberResults_wild_type.h5')
    assert found.args['vol_type'] == 'conical'
    assert not found.args['usefilters']
    experiment.times = None
    dialog = show('CompileDialog')
    dialog.by_group.setChecked(False)
    dialog.name.setText('every one')
    assert not dialog.run() and 'interval' in show.messages.pop()
    dialog.interval.setText('5')
    assert dialog.run() and not show.messages
    found = Growth.load(experiment.folder / 'chamberResults_every_one.h5')
    assert np.allclose(np.diff(found.cells['times']), 5 / 60)

    folder = tmp_path / 'images'
    folder.mkdir()
    dialog = show('ExportDialog')
    assert not dialog.run() and 'folder' in show.messages.pop()
    dialog.folder.setText(str(folder))
    dialog.traps.setText('2')
    dialog.times.setText('1-3')
    assert dialog.run() and not show.messages
    assert len(list(folder.iterdir())) == 12


@needs_qt
def test_missing_images(show, experiment):
    from baby.gui.images.readers import MissingReader
    finish(select_cells(experiment, [0, 1], 'all'))
    reader = MissingReader.__new__(MissingReader)
    dialog = show('ExtractDialog', reader)
    assert not dialog.run() and 'not found' in show.messages.pop()
    dialog.method.setCurrentText('Shape only')
    assert dialog.run() and not show.messages


@needs_qt
def test_process_tab(experiment, monkeypatch):
    pytest.importorskip('qtpy')
    from baby.gui import qt  # noqa: F401
    from qtpy.QtWidgets import QApplication
    from baby.gui.ui import create
    app = QApplication.instance() or QApplication([])
    shown = []
    monkeypatch.setattr(create.ExperimentWindow, 'process', lambda self, kind,
                        *_: shown.append(kind.__name__))
    window = create.ExperimentWindow(experiment, open_images(experiment))
    for name in ('select', 'extract', 'compile', 'export'):
        widget = getattr(window, name + '_button')
        assert widget.isEnabled()
        widget.click()
        assert shown.pop() == name.capitalize() + 'Dialog'
    window.close()
    del app
