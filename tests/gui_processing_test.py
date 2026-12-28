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
"""Tests for creating experiments, finding traps and tracking drift"""
import re

import numpy as np
import pytest

pytest.importorskip('h5py')
tifffile = pytest.importorskip('tifffile')

from baby.errors import BadFile, BadParam
from baby.gui.images import ImageCache, open_images
from baby.gui.model import Experiment, Position
from baby.gui.processing import create, maintain, traps
from baby.gui.processing.log import protocol

import matlab_experiment
from synthetic_experiment import make_experiment
from trap_images import (cut, detection_cases, draw_traps, drifting_series,
                         write_images)

REFERENCE = np.load(matlab_experiment.DATA / 'matlab-traps.npz')


# Comparison to the output of the Matlab functions run in Octave

@pytest.mark.parametrize('i', range(6))
def test_detection(i):
    image, templates, negative, shape, points = list(detection_cases())[i]
    match = traps.correlation(image, templates, negative)
    assert match.shape == image.shape
    assert np.allclose(match[::9, ::9], REFERENCE['match%d' % i], atol=1e-9)
    original = match.copy()
    assert np.array_equal(traps.find_traps(match, shape),
                          REFERENCE['centres%d' % i])
    assert np.array_equal(match, original)
    assert np.array_equal(
        [traps.snap_to_trap(match, point, shape) for point in points],
        REFERENCE['moved%d' % i])


def blank_position(n_frames, image_shape, trap_shape, centres):
    position = Position('pos001', image_shape, trap_shape, None, None,
                        np.arange(n_frames), [])
    position.processed = np.zeros(n_frames, bool)
    traps.set_traps(position, 0, centres)
    return position


@pytest.mark.parametrize('i', range(4))
def test_tracking(i):
    images, _, shape, points = drifting_series(i)
    position = blank_position(len(images), images.shape[1:], shape, points)
    steps = list(traps.track_traps(position, images.__getitem__))
    assert steps == list(range(1, len(images) + 1))
    assert np.array_equal(position.centres, REFERENCE['tracked%d' % i])


# Other checks

def test_finds_known_traps():
    image, centres = draw_traps(np.random.default_rng(8), (300, 300))
    centres = centres[((centres > 20) & (centres < 280)).all(axis=1)]
    # With some other templates it stops too soon, as Matlab does, because
    # traps so similar to each other leave little room for variation
    template = cut(image, centres[24], (27, 27))
    found = traps.find_traps(traps.correlation(image, [template]), (27, 27))
    distances = abs(found[:, None] - centres).max(axis=2)
    assert len(centres) == 40 and (distances.min(axis=0) <= 2).all()


def test_no_traps():
    assert traps.find_traps(np.zeros((50, 60)), (11, 11)).shape == (0, 2)
    with pytest.raises(BadParam):
        traps.correlation(np.zeros((50, 60)), [])


def test_even_template():
    image, centres = draw_traps(np.random.default_rng(8), (300, 300))
    r, c = centres[len(centres) // 2]
    template = image[r - 13:r + 13, c - 14:c + 14]
    assert traps.odd_shape(template) == (27, 29)
    match = traps.correlation(image, [template])
    assert match.shape == image.shape
    assert np.unravel_index(match.argmax(), match.shape) == (r, c)


def test_drift_is_followed():
    images, path, shape, _ = drifting_series(0)
    drift = list(traps.track_drift(images, shape))
    assert np.array_equal(drift, path)
    # A large movement for a single frame is ignored
    images, path, shape, _ = drifting_series(2)
    path[15] = path[14]
    assert np.array_equal(list(traps.track_drift(images, shape)), path)


def test_missing_images():
    images, path, shape, _ = drifting_series(1)
    images[[0, 7, 30]] = 0
    drift = np.array(list(traps.track_drift(images, shape)))
    path = path - path[1]
    path[[0, 7, 30]] = path[[1, 6, 29]]
    assert np.array_equal(drift, path)


def test_traps_return_to_the_image():
    # Even if the reference image changes while they are outside
    moves = np.r_[np.arange(0, 40), np.arange(40, -1, -1)]
    big, _ = draw_traps(np.random.default_rng(1), (260, 280))
    images = np.stack([big[60 - n:180 - n, 60:190] for n in moves])
    position = blank_position(len(images), (120, 130), (27, 23),
                              [(110, 50), (20, 50)])
    list(traps.track_traps(position, images.__getitem__))
    assert position.centres[40].tolist() == [[119, 50], [60, 50]]
    assert position.centres[-1].tolist() == [[110, 50], [20, 50]]


def test_keep_tracked_frames():
    images, path, shape, points = drifting_series(1)
    points = np.clip(points, 10, 80)
    position = blank_position(len(images), images.shape[1:], shape, points)
    list(traps.track_traps(position, images.__getitem__, range(20)))
    assert np.isnan(position.centres[20:]).all()
    assert traps.total_drift(position, range(20)) == tuple(path[19])
    position.centres[10] += 1
    position.traps[0].cells[3] = {1: 'cell'}
    before = position.centres[:20].copy()
    list(traps.track_traps(position, images.__getitem__, keep=True))
    assert np.array_equal(position.centres[:20], before)
    assert position.traps[0].cells
    assert np.array_equal(position.centres[-1], points + path[-1])
    list(traps.track_traps(position, images.__getitem__))
    assert not position.traps[0].cells


def test_track_before_selection():
    position = blank_position(3, (30, 40), (11, 9), [(10, 10)])
    with pytest.raises(BadParam, match='time point 2 of position "pos001"'):
        list(traps.track_traps(position, None, [1, 2]))


def test_margins():
    centres = [(9, 50), (10, 50), (88, 50), (89, 50), (50, 7), (50, 8),
               (50, 110), (50, 111)]
    margins = traps.Margins.around((27, 21))
    assert margins == (9, 9, 7, 7)
    # As in Matlab, those on the boundary are also excluded
    assert margins.exclude(centres, (99, 119)).tolist() == [
        True, False, False, True, True, False, False, True]
    assert traps.Margins.around((27, 21), (-5, 12)) == (14, 9, 7, 19)
    assert margins.exclude([], (99, 119)).shape == (0,)


# Creation

@pytest.fixture(scope='module')
def images(tmp_path_factory):
    folder = tmp_path_factory.mktemp('2026_03_04_images')
    centres = write_images(folder / 'a.ome.tif', TimeIncrement=300.,
                           TimeIncrementUnit='s')
    write_images(folder / 'b.ome.tif', 2, 4)
    write_images(folder / 'other.ome.tif', 2, 4, PhysicalSizeX=.1)
    write_images(folder / 'flat.ome.tif', 1, 4, 1)
    return folder, centres


def make(folder, files, stacking=(), **kwargs):
    reader, source = create.open_files(files, *stacking)
    with reader:
        return create.create_experiment(folder, reader, source, **kwargs)


def test_create_with_traps(images, tmp_path):
    folder, centres = images
    path = folder / 'a.ome.tif'
    flipped = np.rot90(tifffile.imread(path, series=0)[0, 0, 1, ::-1])
    middle = centres[0][abs(centres[0] - 100).sum(axis=1).argmin()]
    # The same trap after flipping then rotating
    middle = 229 - middle[1], 199 - middle[0]
    template = cut(flipped, middle, (31, 27))
    make(tmp_path / 'new', [path], flipud=True, rotation=90,
         templates=[template], trap_channel=('Phase', 1),
         position_labels={1: 'mutant', 0: ''}, groups={'wt': [0]},
         channel_labels={'Phase': 'Brightfield'}, creator='somebody')

    experiment = Experiment.load(tmp_path / 'new')
    assert experiment.positions == ['pos001', 'mutant']
    assert experiment.channels == [
        'GFP', 'Brightfield', 'GFP_001', 'GFP_002', 'GFP_003',
        'Brightfield_001', 'Brightfield_002', 'Brightfield_003']
    assert experiment.trap_channel == 6 and experiment.has_traps
    assert experiment.pixel_size == pytest.approx(.263)
    assert experiment.metadata['date'] == '2026-03-04'
    assert experiment.metadata['originalPosNames'] == ['XY1', 'XY2']
    assert np.allclose(experiment.times, 5 * np.arange(6))
    assert experiment.id == str(path) and experiment.creator == 'somebody'
    assert experiment.groups == {'wt': [0]}
    log = (tmp_path / 'new' / 'log.txt').read_text()
    assert 'Start creating new experiment using parameters:' in log
    assert 'Trap template channel: Brightfield_002\n' in log
    assert 'Successfully completed creating new experiment in 0 secs' in log

    position = experiment.load_position('mutant')
    assert position.image_shape == (230, 200)
    assert position.trap_shape == (31, 27)
    assert position.centres.shape == (6, 0, 2) and position.traps == []
    with open_images(experiment) as reader:
        cache = ImageCache(experiment, reader)
        position = experiment.load_position('pos001')
        image = cache.image(position, 'Brightfield_002', 0)
        assert np.array_equal(image, flipped)

        # Then select and track
        match = traps.correlation(image, experiment.trap_templates)
        found = traps.find_traps(match, position.trap_shape)
        assert middle in map(tuple, found)
        traps.set_traps(position, 0, found)
        experiment.save_position(position)
        steps = list(maintain.track_all_traps(experiment, reader, [0]))
        assert steps == [1, 2, 3, 4, 5, 6]
    assert experiment.traps_tracked.tolist() == [True, False]
    position = Experiment.load(experiment.folder).load_position('pos001')
    assert traps.total_drift(position) == (10, -5)
    assert np.isfinite(position.centres).all()
    log = (tmp_path / 'new' / 'log.txt').read_text()
    assert 'Processing position 1 (pos001)' in log


def test_create_without_traps(images, tmp_path):
    experiment = make(tmp_path, [images[0] / 'a.ome.tif',
                                 images[0] / 'flat.ome.tif'],
                      time_interval=2.5, pixel_size=.5, date=' 2025-12-01 ')
    assert experiment.positions == ['pos001', 'pos002', 'pos003']
    assert experiment.pixel_size == .5
    assert experiment.metadata['date'] == '2025-12-01'
    assert not experiment.has_traps and experiment.trap_channel is None
    assert experiment.times[0].tolist() == [0, 2.5, 5, 7.5, 10, 12.5]
    assert np.isnan(experiment.times[2, 4:]).all()
    position = experiment.load_position('pos003')
    assert position.n_frames == 4 and len(position.traps) == 1
    assert position.trap_shape == position.image_shape == (200, 230)
    with open_images(experiment) as reader:
        assert reader.shape(2).z == 1
        list(maintain.track_all_traps(experiment, reader))
    assert experiment.traps_tracked.all()


@pytest.mark.parametrize('along, frames, z', [('T', 10, 3), ('Z', 4, 6)])
def test_create_stacked(images, tmp_path, along, frames, z):
    files = [images[0] / name for name in ('a.ome.tif', 'b.ome.tif')]
    if along == 'Z':
        files[0] = files[1]
        # The same file cannot be stacked onto itself once reopened
        files[1] = tmp_path / 'copy.ome.tif'
        files[1].write_bytes(files[0].read_bytes())
    experiment = make(tmp_path / 'new', files, [along])
    assert experiment.positions == ['pos001', 'pos002']
    experiment = Experiment.load(experiment.folder)
    with open_images(experiment) as reader:
        assert reader.shape(1)[:3] == (frames, 2, z)
        assert experiment.load_position('pos002').n_frames == frames
        assert 'Phase_%03d' % z in experiment.channels


def test_create_from_stacked_positions(images, tmp_path):
    experiment = make(tmp_path, [images[0] / 'a.ome.tif'], ['T', 2])
    with open_images(Experiment.load(tmp_path)) as reader:
        assert reader.shape(0).frames == 12
    assert experiment.positions == ['pos001']


def test_create_from_folder(tmp_path):
    for name in 'AB':
        (tmp_path / 'in' / name).mkdir(parents=True)
        for t in range(3):
            tifffile.imwrite(tmp_path / 'in' / name / 'x_{}_BF_.tif'.format(
                t + 1), np.full((20, 30), 10 * t + ord(name), 'uint16'))
    reader, source = create.open_folder(tmp_path / 'in', ext='tif')
    with pytest.raises(BadParam, match='pixel size'):
        create.create_experiment(tmp_path / 'out', reader, source)
    create.create_experiment(
        tmp_path / 'out', reader, source, '2026-01-02', .2,
        position_labels={0: 'first'}, channel_labels={'BF': 'Brightfield'})
    experiment = Experiment.load(tmp_path / 'out')
    assert experiment.positions == ['first', 'B']
    assert experiment.channels == ['Brightfield']
    assert experiment.times is None
    with open_images(experiment) as reader:
        assert reader.read(0, 'Brightfield', 2).max() == 85


def test_create_errors(images, tmp_path):
    folder, _ = images
    a = folder / 'a.ome.tif'
    with pytest.raises(BadParam, match='A valid image'):
        create.open_files([])
    with pytest.raises(BadFile, match='Pixel sizes must not differ'):
        create.open_files([a, folder / 'other.ome.tif'])
    for kwargs, message in (
            ({'pixel_size': 0}, 'invalid pixel size'),
            ({'date': '2026-02-30'}, 'yyyy-MM-dd'),
            ({'position_labels': {0: 'POS002'}}, 'Each position'),
            ({'channel_labels': {'GFP': 'Phase'}}, 'Each channel'),
            ({'templates': [np.eye(5)]}, 'channel for traps')):
        with pytest.raises(BadParam, match=message):
            make(tmp_path, [a], **kwargs)
    assert not list(tmp_path.iterdir())
    make(tmp_path, [a])
    with pytest.raises(BadParam, match='already contains'):
        make(tmp_path, [a])


def test_find_date():
    for path, date in {
            '/data/20260304/a.nd2': '2026-03-04',
            '/data/2026-03-04_x/a.nd2': '2026-03-04',
            '/data/20269999/2025_12_31/a.nd2': '2025-12-31',
            '20260304.nd2': '2026-03-04',
            '/data/120260304/a.nd2': None, '/data/a.nd2': None}.items():
        assert create.find_date(path) == date


# Maintenance

@pytest.fixture
def experiment(tmp_path):
    return make_experiment(tmp_path / 'expt', 4, 2, (100, 120))


def test_set_frames(experiment):
    cells = experiment.load_position('pos001').traps[0].cells
    assert list(maintain.set_frames(experiment, 1, 2)) == [0, 1]
    experiment = Experiment.load(experiment.folder)
    position = experiment.load_position('pos001')
    assert experiment.to_process.tolist() == [1, 2]
    assert position.frames.tolist() == [1, 2]
    assert position.traps[0].cells.keys() == cells.keys()
    list(maintain.set_frames(experiment, 0, 0, discard=True))
    position = experiment.load_position('pos002')
    for trap in position.traps:
        assert set(trap.cells) == {0}
        assert not trap.mothers and trap.selected <= set(trap.labels)
    with pytest.raises(BadParam):
        list(maintain.set_frames(experiment, 3, 1))


def test_clear_and_copy(experiment, tmp_path):
    experiment.segmented[:] = True
    centres = experiment.load_position('pos001').centres
    copy = maintain.copy_experiment(experiment, tmp_path / 'copy')
    list(maintain.clear_segmentation(experiment, [0]))
    assert experiment.segmented.tolist() == [False, True]
    position = experiment.load_position('pos001')
    assert not traps.has_cells(position) and not position.processed.any()
    assert np.array_equal(position.centres, centres)
    assert traps.has_cells(experiment.load_position('pos002'))
    copy = Experiment.load(copy)
    assert copy.folder == tmp_path / 'copy'
    assert traps.has_cells(copy.load_position('pos001'))
    with open_images(copy) as reader:
        assert reader.shape(0).frames == 4
    for folder in (tmp_path / 'copy', experiment.folder / 'inside'):
        with pytest.raises(BadParam):
            maintain.copy_experiment(experiment, folder)


def test_set_transform(experiment):
    offsets = np.zeros((5, 2))
    offsets[4] = 3, -2
    position = experiment.load_position('pos001')
    with open_images(experiment) as reader:
        raw = reader.read(0, 'GFP', 0)[..., 0].astype(float)
        list(maintain.set_offsets(experiment, offsets))
        cache = ImageCache(experiment, reader)
        image = cache.image(position, 'GFP', 0)
        assert np.array_equal(image[:-3, 2:], raw[3:, :-2])
        list(maintain.set_offsets(experiment, 0 * offsets))
        list(maintain.set_flat_field(experiment, 'GFP',
                                     np.full(raw.shape, 2.), 100))
        experiment = Experiment.load(experiment.folder)
        cache = ImageCache(experiment, reader)
        image = cache.image(position, 'GFP', 0)
        assert np.allclose(image, 100 + 2 * (raw - 100))
        list(maintain.set_flat_field(experiment, 'GFP', None))
        assert np.allclose(cache.image(position, 'GFP', 0), raw)
    with pytest.raises(BadParam):
        maintain.set_offsets(experiment, offsets[:2])


def test_cancel_tracking(experiment):
    log = experiment.folder / 'log.txt'
    experiment.trap_channel = 0
    with open_images(experiment) as reader:
        steps = maintain.track_all_traps(experiment, reader)
        for _ in range(6):  # part way through the second position
            next(steps)
        steps.close()
    assert 'tracking traps in time was cancelled by user' in log.read_text()
    assert experiment.traps_tracked.tolist() == [True, False]
    assert not traps.has_cells(experiment.load_position('pos001'))
    assert traps.has_cells(experiment.load_position('pos002'))


def test_log_errors(experiment):
    with pytest.raises(ZeroDivisionError):
        with protocol(experiment, 'testing', Is_test=True) as log:
            log.message('Something')
            1 / 0
    text = (experiment.folder / 'log.txt').read_text()
    assert re.search(r'\d\d-\w{3}-\d{4} \d\d:\d\d:\d\d\tStart testing using '
                     r'parameters:\nIs test: yes\n', text)
    assert 'ZeroDivisionError' in text
    assert 'testing terminated with an error after 0 secs.\n---' in text
