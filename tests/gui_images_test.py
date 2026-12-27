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
"""Tests of reading, transforming and caching images for the GUI"""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from imageio import v3 as iio

pytest.importorskip('h5py')
tifffile = pytest.importorskip('tifffile')

from baby.errors import BadFile, BadParam
from baby.gui.convert import cli
from baby.gui.images import (ImageCache, crop, open_file, open_images,
                             transform_image)
from baby.gui.images.readers import (FileSeriesReader, ND2Reader,
                                     StackedReader)
from baby.gui.model import Experiment, Position, Transform, Trap

import matlab_experiment

REFERENCE = np.load(matlab_experiment.DATA / 'matlab-images.npz')
#: Images with dimensions (positions, frames, channels, z, rows, columns)
IMAGES = np.random.default_rng(1).integers(
    0, 5000, (2, 3, 2, 4, 30, 40), dtype='uint16')


# Transformation, compared to output of the Matlab functions run in Octave

def reference_transform(i):
    flip, rotation, dx, dy, flat, offset = REFERENCE['cases'][i]
    return Transform(
        raw_shape=(41, 60), scaled_shape=(41, 60), flipud=bool(flip),
        rotation=rotation, offsets=np.array([[dy, dx]]),
        flat_fields={0: REFERENCE['flat']} if flat else {},
        flat_field_offsets={0: offset} if offset else {})


@pytest.mark.parametrize('i', range(len(REFERENCE['cases'])))
def test_transform_matches_matlab(i):
    raw = REFERENCE['raw'].max(axis=2, keepdims=True)
    image = transform_image(raw, reference_transform(i))[..., 0]
    assert image.shape == REFERENCE['max{}'.format(i)].shape
    assert np.allclose(image, REFERENCE['max{}'.format(i)], atol=.01)
    crops = crop(image, REFERENCE['centres'], (15, 19))
    assert np.allclose(crops, REFERENCE['traps{}'.format(i)], atol=.01)


def test_transform_stack():
    image = transform_image(REFERENCE['raw'], reference_transform(6))
    assert np.allclose(image, REFERENCE['stack6'], atol=.01)
    # The size saved by Matlab takes priority, and keeps the same centre
    smaller = transform_image(REFERENCE['raw'], reference_transform(6),
                              shape=(45, 63))
    assert np.allclose(smaller[3:-3, 3:-3], image[4:-4, 4:-4])


def test_scale():
    transform = Transform(raw_shape=(30, 40), scaled_shape=(60, 80))
    image = transform_image(IMAGES[0, 0, 0, 0][..., None], transform)
    assert image.shape == (60, 80, 1)


def test_crop_untracked_trap():
    crops = crop(np.ones((9, 9)), [(np.nan, np.nan), (4, 4)], (3, 3), fill=0)
    assert crops.sum(axis=(1, 2)).tolist() == [0, 9]


# Readers

def write_series(folder, name, start=1, skip=()):
    for index in np.ndindex(IMAGES.shape[:4]):
        if index in skip:
            continue
        p, t, c, z = index
        path = folder / name.format(p='AB'[p], t=t + start,
                                    c=['BF', 'my_GFP'][c], z=z + start,
                                    n=c + start)
        path.parent.mkdir(exist_ok=True)
        iio.imwrite(path, IMAGES[index])


def check_images(reader, names=('BF', 'my_GFP')):
    for p in range(2):
        assert reader.shape(p) == (3, 2, 4, 30, 40)
        assert reader.channels(p) == list(names)
        for t, (c, name) in ((0, (0, names[0])), (2, (1, names[1]))):
            image = reader.read(p, name, t)
            assert image.dtype == 'uint16'
            assert np.array_equal(image, np.moveaxis(IMAGES[p, t, c], 0, -1))
            assert np.array_equal(reader.read(p, name + '_003', t),
                                  image[..., 2:3])
    for error, args in ((BadParam, (0, 'missing', 0)),
                        (BadParam, (0, names[0] + '_005', 0)),
                        (IndexError, (0, names[0], 3))):
        with pytest.raises(error):
            reader.read(*args)


@pytest.mark.parametrize('name, options, names', [
    ('{p}/x_{t:06d}_{c}_{z:03d}.png', {}, ['BF', 'my_GFP']),
    ('{p}/x_{t:06d}_{c}_{z:03d}.TIF', {'ext': 'tif'}, ['BF', 'my_GFP']),
    ('{p}z{z}_t{t:03d}_c{n}.png', {'template': 'prefixed'},
     ['channel01', 'channel02']),
    ('{c} {p} (z{z}, t{t}).png',
     {'template': '<channel> <pos> (z<z>*t<t>)'}, ['BF', 'my_GFP'])])
@pytest.mark.parametrize('start', [0, 1])
def test_file_series(tmp_path, name, options, names, start):
    write_series(tmp_path, name, start)
    (tmp_path / 'other.png').write_bytes(b'')
    reader = FileSeriesReader(tmp_path, time_interval=5, **options)
    assert reader.positions == ['A', 'B']
    assert reader.times(1).tolist() == [0, 5, 10]
    check_images(reader, names)


def test_file_series_missing(tmp_path):
    with pytest.raises(BadFile):
        FileSeriesReader(tmp_path)
    write_series(tmp_path, '{p}/x_{t:06d}_{c}_{z:03d}.png',
                 skip=[(0, 1, 0, 2)])
    reader = FileSeriesReader(tmp_path)
    assert reader.read(0, 'BF', 1).any(axis=(0, 1)).tolist() == [
        True, True, False, True]
    assert np.isnan(reader.times(0)).all()


def write_ome(path, positions=(0, 1), frames=slice(None), names='AB'):
    with tifffile.TiffWriter(path) as f:
        for p in positions:
            data = IMAGES[p][frames]
            f.write(data, metadata={
                'axes': 'TCZYX', 'Name': names[p],
                'Channel': {'Name': ['BF', 'my_GFP']},
                'PhysicalSizeX': 182., 'PhysicalSizeXUnit': 'nm',
                'Plane': {'DeltaT': [300. * t for t in range(len(data))
                                     for _ in range(8)]}})


def test_ome_tiff(tmp_path):
    write_ome(tmp_path / 'a.ome.tif')
    with open_file(tmp_path / 'a.ome.tif') as reader:
        assert reader.positions == ['A', 'B']
        assert reader.pixel_size == pytest.approx(.182)
        assert reader.times(1).tolist() == [0, 5, 10]
        check_images(reader)


@pytest.mark.parametrize('compression', [None, 'zlib'])
def test_imagej_tiff(tmp_path, compression):
    data = IMAGES[0].transpose(0, 2, 1, 3, 4)
    tifffile.imwrite(tmp_path / 'a.tif', data, imagej=True,
                     compression=compression, resolution=(5, 5),
                     metadata={'axes': 'TZCYX', 'finterval': 120.,
                               'unit': 'um'})
    with open_file(tmp_path / 'a.tif') as reader:
        assert reader.pixel_size == pytest.approx(.2)
        assert reader.times(0).tolist() == [0, 2, 4]
        assert np.array_equal(reader.read(0, 'channel2', 2),
                              np.moveaxis(IMAGES[0, 2, 1], 0, -1))


def test_unsupported_tiff(tmp_path):
    tifffile.imwrite(tmp_path / 'a.tif', np.zeros((30, 40, 3), 'uint8'),
                     photometric='rgb')
    with pytest.raises(BadFile):
        open_file(tmp_path / 'a.tif')


class FakeND2:
    """Imitates a file with frames in the order T, P, Z, and one missing"""
    sizes = {'T': 3, 'P': 2, 'Z': 4, 'C': 2, 'Y': 30, 'X': 40}
    is_rgb = False
    loop_indices = [dict(zip('TPZ', i)) for i in np.ndindex(3, 2, 4)][:-1]
    experiment = [
        NS(type='TimeLoop'),
        NS(type='XYPosLoop', parameters=NS(
            points=[NS(name='A'), NS(name='B')]))]
    metadata = NS(channels=[NS(channel=NS(name='BF'))] * 2)

    def __init__(self, path):
        pass

    def voxel_size(self):
        return NS(x=.1, y=.1, z=1.)

    def frame_metadata(self, i):
        return NS(channels=[NS(time=NS(
            relativeTimeMs=60000. * i,
            absoluteJulianDayNumber=2460000 + i / 1440))])

    def read_frame(self, i):
        t, p, z = (self.loop_indices[i][axis] for axis in 'TPZ')
        return IMAGES[p, t, :, z]

    def close(self):
        pass


def test_nd2(monkeypatch):
    monkeypatch.setattr(pytest.importorskip('nd2'), 'ND2File', FakeND2)
    reader = ND2Reader('a.nd2')
    assert reader.positions == ['A', 'B']
    assert reader.channels(0) == ['BF', 'BF (2)']
    assert reader.times(1).tolist() == [4, 12, 20]
    assert reader.start_time(1) == pytest.approx(2460000 * 1440)
    assert np.array_equal(reader.read(1, 'BF (2)', 1),
                          np.moveaxis(IMAGES[1, 1, 1], 0, -1))
    last = reader.read(1, 'BF', 2)
    assert last[..., 2].any() and not last[..., 3].any()


def test_stacked(tmp_path):
    write_ome(tmp_path / 'a.ome.tif', frames=slice(0, 1))
    write_ome(tmp_path / 'b.ome.tif', frames=slice(1, 3))
    files = [open_file(tmp_path / '{}.ome.tif'.format(n)) for n in 'ab']
    with StackedReader(files, 'T') as reader:
        check_images(reader)
        # The time between files is not known
        assert np.isnan(reader.times(0)).tolist() == [False, True, True]
        starts = {id(files[0]): 100., id(files[1]): 105.}
        for file in files:
            file.start_time = lambda p, file=file: starts[id(file)]
        assert reader.times(0).tolist() == [0, 5, 10]
    with pytest.raises(BadFile):
        StackedReader([open_file(tmp_path / 'a.ome.tif'),
                       open_file(tmp_path / 'b.ome.tif')], 'Z')


def test_stacked_positions(tmp_path):
    write_ome(tmp_path / 'a.ome.tif')
    with StackedReader([open_file(tmp_path / 'a.ome.tif')], 'Z', 2) as reader:
        assert reader.positions == ['A']
        assert reader.shape(0).z == 8
        assert np.array_equal(reader.read(0, 'BF', 1)[..., 6],
                              IMAGES[1, 1, 0, 2])
    with StackedReader([open_file(tmp_path / 'a.ome.tif')], 'C', 2) as reader:
        assert reader.channels(0) == ['BF', 'my_GFP', 'BF (2)', 'my_GFP (2)']
        assert np.array_equal(reader.read(0, 'my_GFP (2)', 1)[..., 0],
                              IMAGES[1, 1, 1, 0])


# Images for experiments

def make_experiment(folder, source, positions=('pos001', 'pos002')):
    return Experiment(folder=folder, positions=list(positions),
                      channels=['BF', 'my_GFP', 'BF_002'], id='test',
                      source=source)


def test_open_images(tmp_path):
    write_ome(tmp_path / 'a.ome.tif')
    path = str(tmp_path / 'a.ome.tif')
    source = {'type': 'bioformats', 'files': [path, path], 'series': [1, 0]}
    with open_images(make_experiment(tmp_path, source)) as reader:
        assert reader.positions == ['pos001', 'pos002']
        assert np.array_equal(reader.read(0, 'BF', 0)[..., 0],
                              IMAGES[1, 0, 0, 0])

    write_ome(tmp_path / 'b.ome.tif')
    source = {'type': 'bioformats', 'series': [0, 1], 'stack_along': 'T',
              'files': [path, str(tmp_path / 'b.ome.tif')]}
    with open_images(make_experiment(tmp_path, source)) as reader:
        assert reader.shape(1).frames == 6

    (tmp_path / 'series').mkdir()
    write_series(tmp_path / 'series', '{p}/x_{t:06d}_{c}_{z:03d}.png')
    source = {'type': 'fileseries', 'root': str(tmp_path / 'series'),
              'reader': {'timeInterval': 5., 'pixelSize': None}}
    with open_images(make_experiment(tmp_path, source, 'BA')) as reader:
        assert reader.times(0).tolist() == [0, 5, 10]
        assert np.array_equal(reader.read(0, 'BF', 0)[..., 0],
                              IMAGES[1, 0, 0, 0])
    with pytest.raises(BadFile):
        open_images(make_experiment(tmp_path, source, 'BC'))
    with pytest.raises(BadParam):
        open_images(make_experiment(tmp_path, {'type': 'omero'}))


def test_converted_folder(tmp_path):
    """Images of an experiment that Matlab made from folders"""
    matlab_experiment.write_plain(tmp_path)
    cli.convert(tmp_path, plain=True)
    experiment = Experiment.load(tmp_path / 'baby-gui')
    position = experiment.load_position('pos1')
    (tmp_path / 'pos1').mkdir()
    for i, names in enumerate(position.files):
        for name in names:
            iio.imwrite(tmp_path / 'pos1' / name, IMAGES[0, i % 3, 0, 0])
    experiment.source['root'] = str(tmp_path)  # as if moved from elsewhere
    experiment.channels[0] = 'BF'  # to match the names of files
    reader = open_images(experiment)
    channel = experiment.channels[0]
    assert reader.shape(0).frames == position.n_frames
    assert np.array_equal(reader.read(0, channel, 1)[..., 0],
                          IMAGES[0, 1, 0, 0])
    (tmp_path / 'pos1' / position.files[1][0]).unlink()
    with pytest.raises(FileNotFoundError):
        reader.read(0, channel, 1)


# Cache

@pytest.fixture
def cache(tmp_path):
    write_ome(tmp_path / 'a.ome.tif')
    path = str(tmp_path / 'a.ome.tif')
    experiment = make_experiment(tmp_path, {
        'type': 'bioformats', 'files': [path, path], 'series': [0, 1]})
    with open_images(experiment) as reader:
        yield ImageCache(experiment, reader)


def make_position(name='pos001', has_traps=True):
    centres = np.array([(10, 10), (5, 38)] if has_traps else [(14.5, 19.5)])
    return Position(name, (30, 40), (11, 9) if has_traps else (30, 40),
                    np.tile(centres, (3, 1, 1)), np.ones(3, dtype=bool),
                    np.arange(3), [Trap() for _ in centres], has_traps)


def no_reading(*args):
    raise AssertionError('should not read from the source')


def test_cache(cache):
    position = make_position()
    images = cache.trap(position, 'my_GFP', 0, [0, 2])
    expected = IMAGES[0, [0, 2], 1].max(axis=1)[:, 5:16, 6:15]
    assert np.array_equal(images, expected)
    assert cache.limits(position, 'my_GFP', 0) == (expected.min(),
                                                   expected.max())
    assert np.array_equal(cache.trap(position, 'BF_002', 0, [1])[0],
                          IMAGES[0, 1, 0, 1, 5:16, 6:15])
    assert cache.frame(position, 'BF', 1).shape == (2, 11, 9)

    cache.reader.read = no_reading
    cache.trap(position, 'my_GFP', 1, [2, 0])
    cache.clear(make_position('pos002'))
    cache.trap(position, 'my_GFP', 1, [2, 0])
    cache.clear(position)
    assert cache.n_bytes == 0
    with pytest.raises(AssertionError):
        cache.trap(position, 'my_GFP', 1, [2, 0])


def test_cache_without_traps(cache):
    position = make_position(has_traps=False)
    assert np.array_equal(cache.trap(position, 'BF', 0, [1])[0],
                          IMAGES[0, 1, 0].max(axis=0))
    assert cache.image(position, 'BF', 1, None).shape == (30, 40, 4)
    assert np.array_equal(cache.image(position, 'BF', 1, 'sum'),
                          IMAGES[0, 1, 0].sum(axis=0))


def test_cache_memory_limit(cache):
    position = make_position()
    cache.max_bytes = 2 * cache.frame(position, 'BF', 0).nbytes
    first = cache.trap(position, 'BF', 0, [0])
    limits = cache.limits(position, 'BF', 0)
    assert list(cache.preload(position, 'BF')) == [1, 2, 3]
    assert cache.n_bytes == cache.max_bytes
    # Limits widen but never narrow, so that brightness is stable
    assert cache.limits(position, 'BF', 0)[1] >= limits[1]
    assert np.array_equal(cache.trap(position, 'BF', 0, [0]), first)
    assert cache.n_bytes == cache.max_bytes


def test_cache_on_disk(cache):
    position = make_position()
    expected = cache.trap(position, 'BF', 1, range(3))
    unfinished = cache.save(position, 'BF')
    next(unfinished)
    unfinished.close()
    assert not cache._path(position, 'BF').exists()
    assert list(cache.save(position, 'BF')) == [1, 2, 3]

    read, cache.reader.read = cache.reader.read, no_reading
    cache.clear()
    assert np.array_equal(cache.trap(position, 'BF', 1, range(3)), expected)
    with pytest.raises(AssertionError):
        cache.trap(position, 'my_GFP', 1, [0])

    # Saved images are ignored if they were made with different settings
    cache.reader.read = read
    position.centres = position.centres + 1
    cache.clear(position)
    assert not np.array_equal(cache.trap(position, 'BF', 0, [0]), expected[:1])
    cache.clear()
    cache.experiment.transform = Transform(flipud=True)
    cache.trap(make_position(), 'BF', 0, [0])
    assert not cache._saved['pos001', 'BF']
