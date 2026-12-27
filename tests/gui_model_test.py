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
"""Tests of the GUI data model, its storage and conversion from Matlab"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip('h5py')

from baby.errors import BadFile
from baby.gui.convert import cli
from baby.gui.convert.plain_to_h5 import (get_source, load_plain, parse_id,
                                          relative_to)
from baby.gui.model import (BudProbs, Cell, Experiment, Position, Transform,
                            Trap)
from baby.gui.model.outlines import rasterise, to_mask
from baby.gui.model.store import load_position, save_position

import matlab_experiment


@pytest.mark.parametrize('kind', ['radial', 'cartesian'])
def test_outlines_match_matlab(kind):
    for outline in matlab_experiment.reference_outlines():
        shape = outline[kind].shape
        pixels = rasterise(outline['centre'], outline['radii'],
                           outline['angles'], shape, kind == 'cartesian')
        assert np.array_equal(to_mask(pixels, shape), outline[kind])


def test_invalid_outlines():
    for radii, angles in (([], []), ([5, 5], [0, 1]),
                          ([5, np.nan, 5], [0, 1, 2]), ([0] * 4, range(4))):
        with pytest.raises(ValueError):
            rasterise((5, 5), radii, angles, (10, 10))


def assert_same(a, b):
    """Compare nested data, treating NaNs as equal"""
    if isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    elif isinstance(a, (Cell, Trap, Position, Transform)):
        assert_same(vars(a), vars(b))
    else:
        np.testing.assert_array_equal(a, b)


def make_position():
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    cell = Cell(np.array([20.123456789, 19.5]), np.full(6, 7 + 1 / 3), angles,
                autogen=True, modified=1.7e9, focus=1.5, volume=10.,
                ellipse=(4., 3.))
    odd = Cell(np.array([5., 6.]), pixels=np.array([3, 8, 9]))
    blank = Cell(np.array([5., 6.]), np.ones(4), np.arange(4.),
                 cartesian=True, pixels=np.zeros(0, dtype=int))
    probs = BudProbs(np.array([3, 1]), np.array([[0, .5], [.25, 0]]))
    return Position(
        name='a/b \N{GREEK SMALL LETTER MU}', image_shape=(200, 300),
        trap_shape=(41, 39), centres=np.full((5, 3, 2), 7.5),
        processed=np.array([True] * 4 + [False]), to_process=np.arange(4),
        traps=[Trap(cells={0: {3: cell, 1: odd}, 2: {1: blank}},
                    original={2: {}, 3: {1: cell}},
                    modified={2: 1.7e9 + .5}, errors={1: 'oh no'},
                    bud_probs={0: probs}, mothers={3: 1}, selected={1, 3}),
               Trap(), Trap(cells={1: {1: cell}}, bud_probs={1: probs})],
        files=[['a.png', 'b.png'], []],
        transform=Transform(raw_shape=(200, 300), rotation=-90.,
                            flat_fields={1: np.ones((20, 30))},
                            flat_field_offsets={1: 5.}),
        legacy={'x/y': 1, 'z': [None, 'text', {'w': np.arange(3)}]})


def test_position_round_trip(tmp_path):
    position = make_position()
    save_position(position, tmp_path / 'p.h5')
    loaded = load_position(tmp_path / 'p.h5')
    position.legacy['x|y'] = position.legacy.pop('x/y')
    position.legacy = dict(sorted(position.legacy.items()))
    assert_same(position, loaded)
    assert list(loaded.traps[0].cells[0]) == [3, 1]  # order is retained

    empty = Position('empty', (10, 10), (10, 10), np.zeros((0, 0, 2)),
                     np.zeros(0, dtype=bool), np.zeros(0, dtype=int), [])
    save_position(empty, tmp_path / 'e.h5')
    assert_same(empty, load_position(tmp_path / 'e.h5'))


def test_interrupted_save(tmp_path, monkeypatch):
    path = tmp_path / 'p.h5'
    position = make_position()
    save_position(position, path)
    before = path.read_bytes()
    position.traps[0].selected = {'invalid'}
    with pytest.raises(ValueError):
        save_position(position, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_newer_version(tmp_path):
    path = tmp_path / 'p.h5'
    save_position(make_position(), path)
    with h5py.File(path, 'a') as f:
        f.attrs['version'] = 1000
    with pytest.raises(BadFile, match='newer version'):
        load_position(path)


def test_experiment_round_trip(tmp_path):
    experiment = Experiment(
        tmp_path, ['a/b', 'c'], ['GFP'], id='x', pixel_size=.1,
        metadata={'when': np.arange(2), 'nothing': None},
        times=np.array([[0., np.nan]] * 2), trap_templates=[np.eye(3)],
        groups={'all': [0, 1]}, marks={'isCurated': {(0, 2, 5)}, 'none': set()},
        tracked=np.array([True, False]))
    experiment.save()
    loaded = Experiment.load(tmp_path)
    experiment.metadata['when'] = [0, 1]
    assert loaded.marks == experiment.marks
    del loaded.marks, experiment.marks
    assert_same(vars(experiment), vars(loaded))
    position = make_position()
    experiment.save_position(position)
    assert loaded.load_position(position.name).name == position.name


def check_converted(folder, report):
    assert report.matches, str(report)
    assert report.before['cells'] == 2 * 8
    assert report.before['tracks'] == 2 * 4
    assert report.before['marks'] == 2

    experiment = Experiment.load(folder)
    assert experiment.id == 'Ada_Robin_2016_Mar_07_growth00'
    assert experiment.creator == 'ada'
    assert experiment.positions == ['pos1', 'pos2']
    assert experiment.channels == ['Brightfield', 'GFP']
    assert experiment.trap_channel == 0
    assert experiment.segmented.tolist() == [True, False]
    assert experiment.groups == {'wildtype': [0, 1], 'mutant': [1]}
    # Marks use raw frames, whereas those of Matlab skip unprocessed frames
    assert experiment.marks == {'forCuration': {(0, 0, 1), (0, 1, 3)}}
    assert experiment.times[:, 0].tolist() == [0, 1]
    assert experiment.source['folders'] == {'pos1': 'pos1', 'pos2': 'pos1'}
    assert experiment.segmentation == {'modelset': 'yeast-model',
                                       'zoom': '60x', 'zstacks': [0, 2, 4]}
    assert experiment.extraction == {
        'function': 'extractCellDataStandardParfor',
        'parameters': {'type': 'max', 'channels': 'all'}}
    assert (experiment.metadata['acq']['channels']['names']
            == ['Brightfield', 'GFP'])
    assert experiment.legacy == {}

    transform = experiment.transform
    assert transform.rotation == 90
    assert transform.offsets.tolist() == [[0, 0], [-2, 3]]
    assert list(transform.flat_fields) == [1]
    assert transform.flat_field_offsets == {1: 100}

    position = experiment.load_position('pos1')
    assert position.transform is None
    assert position.legacy == {}
    assert position.trap_shape == matlab_experiment.SHAPE
    assert position.image_shape == (400, 300)
    assert position.frames.tolist() == [1, 2, 3]
    assert position.centres[0].tolist() == [[49, 99], [149, 199]]
    assert position.files[2] == ['growth_000003_BF.png']

    first, second = position.traps
    assert first.mothers == {2: 1, 3: 1}
    assert (first.selected, second.selected) == (set(), {1})
    assert list(first.cells) == [1, 2, 3]
    assert list(first.cells[1]) == [2, 1]
    assert first.cells[1][2].ellipse == (9, 8)
    assert first.cells[1][1].volume == 200
    assert first.bud_probs[1].labels.tolist() == [2, 1]
    edited = first.cells[2]
    assert edited[1].autogen and not edited[2].autogen
    assert edited[2].cartesian and not edited[3].cartesian
    assert np.isnan(edited[1].ellipse).all()
    assert (np.datetime64(int(edited[1].modified), 's')
            == np.datetime64('2016-03-07T12:00:00'))
    assert list(first.original) == [2] and list(first.original[2]) == [2]
    assert second.original == {3: {}} and 3 not in second.cells
    assert second.cells[2][1].focus == 1.5

    # Every outline is the same as in Matlab
    source = matlab_experiment.timelapse()['cTimepoint']['trapInfo'][0]
    for tp, traps in enumerate(source):
        for trap, info in zip(position.traps, traps[0]):
            cells = trap.cells.get(tp, {}).values()
            for cell, expected in zip(cells, info['cell']['segmented'][0]):
                assert np.array_equal(
                    cell.mask(position.trap_shape, fill=False),
                    expected.toarray())
    kept = [cell.pixels is not None for cells in first.cells.values()
            for cell in cells.values()]
    assert kept == [False] * 5 + [True] * 2

    with h5py.File(experiment.position_file('pos1', 'extracted')) as f:
        assert f['index/trap'][()].tolist() == [0, 1]
        assert f['index/label'][()].tolist() == [1, 1]
        assert np.array_equal(f['channels/0/area'],
                              np.arange(8).reshape(2, 4))


def test_convert_plain(tmp_path):
    matlab_experiment.write_plain(tmp_path)
    (tmp_path / 'cExperiment_log_.txt').write_text('hello')
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    report = cli.convert(tmp_path, plain=True)
    check_converted(tmp_path / 'baby-gui', report)
    assert (tmp_path / 'baby-gui' / 'log.txt').read_text() == 'hello'
    assert before == {p: p.read_bytes() for p in before}
    with pytest.raises(BadFile, match='already contains'):
        cli.convert(tmp_path, plain=True)


@pytest.mark.skipif(shutil.which('uv') is None, reason='requires uv')
@pytest.mark.parametrize('version', ['v7', 'v7.3'])
def test_convert_objects(tmp_path, version):
    subprocess.run(['uv', 'run', '--no-project', '--script',
                    str(Path(__file__).with_name('matlab_experiment.py')),
                    str(tmp_path), version], check=True)
    report = cli.convert(tmp_path, tmp_path / 'out')
    check_converted(tmp_path / 'out', report)
    assert not list((tmp_path / 'out').glob('tmp-*'))


def test_convert_disco(tmp_path):
    matlab_experiment.write_plain(tmp_path, disco=True)
    report = cli.convert(tmp_path, plain=True)
    check_converted(tmp_path / 'baby-gui', report)
    assert not [note for note in report.messages if 'Dropped trap' in note]
    experiment = Experiment.load(tmp_path / 'baby-gui')
    assert experiment.source['type'] == 'folder'
    assert [image.mean() for image in experiment.trap_templates] == [1, 0]


@pytest.mark.parametrize('stacked', [False, True])
def test_multidimensional_source(tmp_path, stacked):
    cell_array = matlab_experiment.cell_array
    files = cell_array(['a.nd2', 'b.nd2'])
    source = {'posImgFiles': cell_array([files] * 2) if stacked else files,
              'posImgIndices': np.array([[1., 2.]])}
    if stacked:
        source['stackingArgs'] = {'StackAlong': 'T', 'PosesPerStack': 0.}
    matlab_experiment.savemat(tmp_path / 'a.mat', {'cExperiment': source})
    source, _ = load_plain(tmp_path / 'a.mat', 'cExperiment')
    source = get_source(source, 'bioformats', ['pos001', 'pos002'])
    assert source['files'] == ['a.nd2', 'b.nd2']
    assert source['series'] == [0, 1]
    assert source['stack_along'] == ('T' if stacked else None)
    assert source['positions_per_stack'] is None


def test_missing_files(tmp_path):
    with pytest.raises(BadFile, match='found 0'):
        cli.convert(tmp_path)
    matlab_experiment.write_plain(tmp_path)
    (tmp_path / 'pos2cTimelapse.mat').unlink()
    report = cli.convert(tmp_path, plain=True)
    assert 'No file for position pos2' in report.messages


def test_model_does_not_import_qt():
    code = ('import sys, baby.gui.model, baby.gui.convert.cli\n'
            'assert not {"qtpy", "tensorflow"} & set(sys.modules)')
    subprocess.run([sys.executable, '-c', code], check=True)


def test_paths():
    assert relative_to('D:\\a\\b\\c', 'D:\\a') == 'b/c'
    assert relative_to('/a/b', '/a/') == 'b'
    assert relative_to('/x/b', '/a') == '/x/b'
    assert parse_id('/some/file.txt') == '/some/file.txt'
    old = '/Swain Lab/Ada/RAW DATA/{}/Jan/01-Jan/expt/fileAcq.txt'
    assert parse_id(old.format(2014)) == 'Ada_Batman_2014_Jan_01_expt'
    assert parse_id(old.format(2016)) == old.format(2016)
