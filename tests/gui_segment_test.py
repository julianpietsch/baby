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
"""Tests for segmentation and tracking of cells in the GUI"""
import gc
import os
import shutil
import threading
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from requests import ConnectionError

import baby.crawler
from baby import modelsets
from baby.errors import BadParam
from baby.gui.images.readers import open_images
from baby.gui.model import Experiment
from baby.gui.processing.mm_retrack import (mean_intensities,
                                            track_mother_machine)
from baby.gui.processing.models import (Input, Model, check_inputs,
                                        count_sections, default_model,
                                        filter_models, get_models,
                                        match_channels)
from baby.gui.processing.create import create_experiment, open_files
from baby.gui.processing.segment import load_input, segment
from baby.gui.processing.tracking import (relabel, retrack, track_divisions,
                                          track_overlap)
from baby.gui.processing.traps import set_traps

import tracked_cells
from trap_images import write_images

REFERENCE = np.load(Path(__file__).parent / 'gui-data/matlab-tracks.npz')
MODELS = [
    Model('yeast-brightfield-EMCCD-60x-3z', 'EMCCD', 60, ('brightfield',),
          (3,), .263),
    Model('ecoli-mothermachine-phase-sCMOS-100x-1z', 'sCMOS', 100,
          ('phase',), (1,), .065),
    Model('yeast-phase-sCMOS-60x-3z', 'sCMOS', 60, ('phase',), (3,), .182),
    Model('two-channels', 'sCMOS', 60, ('phase', 'gfp'), (1, 3), .182),
    Model('large', 'sCMOS', 60, ('phase',), (5,), .182)]

needs_qt = pytest.mark.skipif(
    not os.environ.get('QT_API') and not (
        find_spec('qtpy') and find_spec('pyqtgraph')
        and any(map(find_spec, ('PySide6', 'PyQt6')))),
    reason='no Qt binding installed')


# Comparison to Matlab

def check(name, cells, mappings, mothers=None):
    """Compare to the reference, up to where Matlab first repeats a label"""
    labels, start = REFERENCE[name], 0
    for found, mapping in zip(cells, mappings):
        assert list(mapping) == list(found)
        expected = labels[start:start + len(found)].tolist()
        start += len(found)
        if len(set(expected)) < len(expected):
            return
        assert list(mapping.values()) == expected
    if mothers is not None:
        expected = REFERENCE[name + '_mothers']
        assert mothers == {i + 1: int(mother) for i, mother
                           in enumerate(expected) if mother}


@pytest.mark.parametrize('case', range(12))
def test_mother_machine(case):
    shape, frames = tracked_cells.mother_machine(case, case % 2)
    cells = tracked_cells.to_cells(
        frames, shape, tracked_cells.first_labels(case, len(frames[0])))
    options = {}
    if case % 4 == 3:
        images = tracked_cells.phase_images(case, shape, len(frames))
        options = {'phase_threshold': .72, 'intensities': [
            mean_intensities(found, images[..., t])
            for t, found in enumerate(cells)]}
    check('machine{}'.format(case), cells, *track_mother_machine(
        cells, shape, overwrite_first=case % 3 == 0,
        inverted=bool(case % 2), pixel_size=.08, **options))


@pytest.mark.parametrize('case', range(12, 18))
def test_overlap(case):
    shape, frames = tracked_cells.dividing(case - 12)
    cells = tracked_cells.to_cells(
        frames, shape, tracked_cells.first_labels(case, len(frames[0])))
    check('overlap{}'.format(case), cells, track_overlap(cells, shape))
    mappings, mothers = track_divisions(cells, shape, keep_first=False)
    check('divisions{}'.format(case), cells, mappings,
          None if case in (14, 15) else mothers)
    assert all(len(set(found.values())) == len(found) for found in mappings)


# Models

def test_model_choice():
    available = {'Phase': 3, 'GFP': 3, 'Extra_TL': 1}
    found = filter_models(MODELS, available)
    assert MODELS[4] not in found and len(found) == 4
    # Prefers the first with the same number of sections
    assert default_model(found, available) == MODELS[1]
    assert match_channels(MODELS[1], available) == ['Extra_TL']
    assert match_channels(MODELS[3], available) == ['Extra_TL', 'GFP']
    assert match_channels(MODELS[0], available) == [None]
    assert default_model(found[:1], available) is None
    assert filter_models(MODELS, available, 'scmos', 60) == MODELS[2:4]
    assert filter_models(MODELS, available, name='MOTHER') == MODELS[1:2]


@pytest.mark.parametrize('sections, message', [
    (None, 'specify which'), ((0, 1), '2'), ((3,), 'from 1 to 3')])
def test_check_inputs(sections, message):
    with pytest.raises(BadParam, match=message):
        check_inputs(MODELS[1], [Input('Phase', sections)], {'Phase': 3})
    check_inputs(MODELS[1], [Input('Phase', (2,))], {'Phase': 3})


def test_get_models(monkeypatch):
    meta = {'a': dict(camera='x', optical_zoom=60, channel='phase+gfp',
                      z_sections=3, pixel_size=.2)}

    def get(local=False):
        if not local:
            raise ConnectionError
        return meta

    monkeypatch.setattr(modelsets, 'meta', get)
    assert get_models() == [
        Model('a', 'x', 60, ('phase', 'gfp'), (3, 3), .2)]


# Segmentation

class Crawler:
    """Takes the place of BABY, giving two cells in each trap

    The second is a bud of the first, except in the last trap, which only has
    cells until the third time point and then an error.
    """
    batches, options, fail_at = [], [], None

    def __init__(self, brain):
        self.n = 0

    def step(self, batch, assign_mothers, return_baprobs, **options):
        self.n += 1
        if self.n == self.fail_at:
            raise RuntimeError('failed')
        self.batches.append(batch)
        self.options.append(options)
        outputs = []
        for i in range(len(batch)):
            output = {'centres': [[13., 12.], [6., 9.5]],
                      'radii': [[5.] * 4, [2.5 + .1 * self.n] * 4],
                      'angles': [(np.arange(4) * np.pi / 2).tolist()] * 2,
                      'cell_label': [1, 2], 'volumes': [100., 20.]}
            if return_baprobs:
                output['p_bud_assign'] = [[0., .9], [.1, 0.]]
            if assign_mothers:
                output['mother_assign'] = [0, 1]
            if i == len(batch) - 1 and self.n > 2:
                output = dict.fromkeys(output, [])
                output['error'] = 'Clogged'
            elif i == 0:  # an outline that cannot be drawn
                output['radii'][1] = [np.nan] * 4
            outputs.append(output)
        return outputs


class Brain:
    depth = 3

    class morph_segmenter:
        class params:
            cartesian_spline = False


@pytest.fixture
def crawler(monkeypatch):
    class Fake(Crawler):
        batches, options = [], []

    monkeypatch.setattr(baby.crawler, 'BabyCrawler', Fake)
    monkeypatch.setattr(modelsets, 'get', lambda *args, **kwargs: Brain)
    return Fake


@pytest.fixture(scope='module')
def tracked_experiment(tmp_path_factory):
    """Two positions with 6 frames and 3 z sections"""
    folder = tmp_path_factory.mktemp('segment')
    centres = write_images(folder / 'a.ome.tif')
    (folder / 'experiment').mkdir()
    reader, source = open_files([str(folder / 'a.ome.tif')])
    experiment = create_experiment(
        folder / 'experiment', reader, source, '2026-03-04', .263, 5.,
        False, 0, [np.zeros((27, 23))], ('Phase', 0), {}, {}, {})
    for i, name in enumerate(experiment.positions):
        position = experiment.load_position(name)
        inside = [c for c in centres[i] if 14 < c[0] < 180][:3]
        set_traps(position, 0, inside)
        position.centres[:] = np.array(inside) + np.arange(6)[
            :, None, None] * (1, -2)
        experiment.save_position(position)
    experiment.traps_tracked[:] = True
    experiment.save()
    reader.close()
    return experiment.folder


@pytest.fixture
def experiment(tracked_experiment, tmp_path):
    shutil.copytree(tracked_experiment, tmp_path / 'experiment')
    return Experiment.load(tmp_path / 'experiment')


@pytest.fixture
def reader(experiment):
    with open_images(experiment) as reader:
        yield reader


def test_input(experiment, reader):
    from baby.gui.images import ImageCache
    position = experiment.load_position(experiment.positions[0])
    position.centres[2, 0] = 0, 0
    cache = ImageCache(experiment, reader)
    images, whole = load_input(cache, position, 2, [Input('Phase', (2, 0))])
    raw = reader.read(0, 'Phase', 2)
    assert images.shape == (3, 27, 23, 2) and images.dtype == raw.dtype
    np.testing.assert_array_equal(whole, raw[..., 0])
    np.testing.assert_array_equal(images[0, 13:, 11:, 0], raw[:14, :12, 2])
    # The mean of each section, rather than all of them
    for i, z in enumerate((2, 0)):
        assert (images[0, :13, :, i] == round(raw[..., z].mean())).all()
    row, column = position.centres[2, 1].astype(int)
    np.testing.assert_array_equal(
        images[1, ..., 1], raw[row - 13:row + 14, column - 11:column + 12, 0])


def test_sections(experiment, reader):
    assert 'Phase_001' in experiment.channels
    assert count_sections(experiment, reader) == {'Phase': 3, 'GFP': 3}
    experiment.channels = ['GFP', 'Phase_002']
    assert count_sections(experiment, reader) == {'GFP': 3, 'Phase_002': 1}


def test_segment(experiment, reader, crawler):
    steps = list(segment(experiment, reader, 'm', [Input('Phase')],
                         bud_probs=True))
    assert steps[0] is None and len(steps) == 13
    assert [s.frame for s in steps[1:7]] == list(range(6))
    assert steps[7].position == experiment.positions[1]
    assert len(steps[1].rows) > 50
    assert crawler.batches[0].shape == (3, 27, 23, 3)
    assert crawler.options[0]['pixel_size'] == .263
    assert crawler.options[0]['with_volumes']

    saved = Experiment.load(experiment.folder)
    assert saved.segmented.all() and saved.tracked.all()
    assert saved.segmentation['modelset'] == 'm'
    position = saved.load_position(saved.positions[0])
    assert position.processed.all()
    first, second, last = position.traps
    assert first.labels == [1] and not first.mothers
    assert second.labels == [1, 2] and second.mothers == {2: 1}
    assert not second.original and not second.modified
    cell = second.cell(5, 2)
    assert cell.volume == 20 and cell.area((27, 23)) > 20
    np.testing.assert_allclose(cell.radii, 3.1)
    np.testing.assert_allclose(second.bud_probs[3].p, [[0, .9], [.1, 0]])
    assert set(last.cells) == {0, 1}
    assert last.errors == dict.fromkeys(range(2, 6), 'Clogged')
    log = (saved.folder / 'log.txt').read_text()
    assert 'Errors at time point 3 in traps 3' in log
    assert 'Successfully completed segmenting cells' in log


def test_segment_some_frames(experiment, reader, crawler):
    list(segment(experiment, reader, 'm', [Input('Phase')], [0]))
    list(segment(experiment, reader, 'm', [Input('Phase')], [0], [1, 2]))
    assert experiment.segmented.tolist() == [True, False]
    trap = experiment.load_position(experiment.positions[0]).traps[1]
    # Labels in the other frames are not used again
    assert [sorted(trap.cells[f]) for f in range(4)] == [
        [1, 2], [3, 4], [3, 4], [1, 2]]
    assert trap.mothers == {2: 1, 4: 3}


@pytest.mark.parametrize('how', ['error', 'cancel'])
def test_segment_stopped(experiment, reader, crawler, how):
    name = experiment.positions[0]
    before = experiment.position_file(name).read_bytes()
    steps = segment(experiment, reader, 'm', [Input('Phase')])
    if how == 'error':
        crawler.fail_at = 3
        with pytest.raises(RuntimeError):
            list(steps)
    else:
        for _ in range(3):
            next(steps)
        steps.close()
    assert experiment.position_file(name).read_bytes() == before
    assert not experiment.segmented.any()
    log = (experiment.folder / 'log.txt').read_text()
    assert ('terminated with an error' if how == 'error'
            else 'cancelled by user') in log


def test_segment_untracked(experiment, reader, crawler):
    position = experiment.load_position(experiment.positions[0])
    position.centres[4] = np.nan
    experiment.save_position(position)
    with pytest.raises(BadParam, match='not been tracked'):
        list(segment(experiment, reader, 'm', [Input('Phase')]))
    with pytest.raises(BadParam, match='needs 3 z sections, not 1'):
        list(segment(experiment, reader, 'm', [Input('Phase', (1,))]))


# Tracking again

@pytest.fixture
def segmented(experiment, reader, crawler):
    list(segment(experiment, reader, 'm', [Input('Phase')], bud_probs=True))
    return experiment


def test_relabel(segmented):
    trap = segmented.load_position(segmented.positions[0]).traps[1]
    trap.selected = {1}
    trap.original[3] = {**trap.cells[3], 7: trap.cells[3][1]}
    cells = {f: dict(found) for f, found in trap.cells.items()}
    relabel(trap, {f: {1: 5, 2: 1} for f in range(2, 6)}, {1: 5})
    assert trap.cells[1] == cells[1]
    assert trap.cells[3] == {5: cells[3][1], 1: cells[3][2]}
    # Another label for the cell that had been removed
    assert set(trap.original[3]) == {5, 1, 6}
    assert trap.selected == {1, 5}
    assert trap.mothers == {2: 1, 1: 5}
    assert trap.bud_probs[3].labels.tolist() == [5, 1]
    assert trap.bud_probs[1].labels.tolist() == [1, 2]


@pytest.mark.parametrize('method', ['overlap', 'divisions',
                                    'mother machine'])
def test_retrack(segmented, method):
    name = segmented.positions[1]
    before = segmented.load_position(name)
    n = len(list(retrack(segmented, method, [1], range(2, 6), traps=[1])))
    assert n == 1
    position = segmented.load_position(name)
    for a, b in zip(before.traps, position.traps):
        assert a.cells.keys() == b.cells.keys()
        for frame in a.cells:
            assert len(a.cells[frame]) == len(b.cells[frame])
    assert position.traps[0].labels == before.traps[0].labels
    trap = position.traps[1]
    assert sorted(trap.cells[1]) == [1, 2]
    if method == 'overlap':
        assert [sorted(trap.cells[f]) for f in (2, 5)] == [[3, 4]] * 2
    else:  # these keep the first labels
        assert [sorted(trap.cells[f]) for f in (2, 5)] == [[1, 2]] * 2


@pytest.mark.parametrize('threshold, n', [(1e6, 2), (0, 12)])
def test_retrack_by_intensity(segmented, reader, threshold, n):
    list(retrack(segmented, 'mother machine', [0], reader=reader, min_area=0,
                 phase_threshold=threshold, phase_channel='GFP'))
    trap = segmented.load_position(segmented.positions[0]).traps[1]
    # As in Matlab, all labels are new if there is only debris
    assert len(trap.labels) == n and not trap.mothers


# Windows

@pytest.fixture
def window(experiment, monkeypatch):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from baby.gui import qt  # noqa: F401
    from qtpy.QtWidgets import QApplication, QMessageBox

    from baby.gui.ui import segment as ui
    from baby.gui.ui.create import ExperimentWindow

    app = QApplication.instance() or QApplication([])
    found = []

    def show(parent, title, text, *args):
        found.append(text)
        return QMessageBox.StandardButton.Yes

    for name in ('critical', 'warning'):
        monkeypatch.setattr(QMessageBox, name, show)
    monkeypatch.setattr(ExperimentWindow, '_available',
                        lambda self: (1600, 1000))
    monkeypatch.setattr(ui, 'get_models', lambda: MODELS)
    window = ExperimentWindow(experiment, open_images(experiment))
    window.messages = found
    window.show()
    yield window
    window.close()
    app.processEvents()


def run(monkeypatch, window, button, action):
    """Click a button, then use a function in place of showing its dialog"""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    from baby.gui.ui.process import ProcessDialog

    results = []

    def show(self):
        self.show()
        results.append(action(self))

    monkeypatch.setattr(ProcessDialog, 'exec', show)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    return results[0]


@needs_qt
def test_segment_dialog(window, crawler, monkeypatch):
    from baby.gui.ui.progress import PreviewProgress

    items = []
    original = PreviewProgress.show_item

    def show(self, item):
        items.append(item)
        original(self, item)

    monkeypatch.setattr(PreviewProgress, 'show_item', show)

    def action(dialog):
        assert dialog.available == {'Phase': 3, 'GFP': 3}
        assert dialog.model.count() == 4
        assert dialog.chosen == MODELS[2]
        assert dialog.channels[0].currentText() == 'Phase'
        assert dialog.refine.isChecked()
        dialog.camera.setCurrentText('EMCCD')
        assert dialog.model.count() == 1 and dialog.chosen is None
        assert not dialog.run_button.isEnabled()
        dialog.camera.setCurrentText('sCMOS')
        dialog.zoom.setCurrentText('100x')
        dialog.model.setCurrentText(MODELS[1].id)
        assert not dialog.refine.isChecked()
        assert dialog.sections[0].placeholderText() == 'choose 1 of 3'
        assert not dialog.run()
        assert 'specify which' in window.messages.pop()
        dialog.sections[0].setText('3-2')
        assert not dialog.run()
        assert 'like this' in window.messages.pop()
        dialog.zoom.setCurrentText('60x')
        dialog.model.setCurrentText(MODELS[2].id)
        dialog.sections[0].setText('1-3')
        dialog.positions.item(0).setSelected(False)
        return dialog.run()

    assert run(monkeypatch, window, window.segment_button, action)
    assert not window.messages
    experiment = Experiment.load(window.experiment.folder)
    assert experiment.segmented.tolist() == [False, True]
    assert items

    def again(dialog):
        assert dialog.camera.currentText() == 'sCMOS'
        assert dialog.chosen == MODELS[2]
        assert dialog.sections[0].text() == '1, 2, 3'
        crawler.fail_at = 2
        return dialog.run()

    assert not run(monkeypatch, window, window.segment_button, again)
    assert 'replace the cells' in window.messages.pop(0)
    assert window.messages == ['failed']


@needs_qt
def test_cancel(window, crawler, monkeypatch):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    from baby.gui.ui.progress import PreviewProgress

    monkeypatch.setattr(PreviewProgress, 'show_item', lambda self, item: (
        QTest.mouseClick(self.cancel_button, Qt.MouseButton.LeftButton)))
    step = Crawler.step

    def slow(*args, **kwargs):
        time.sleep(.1)
        return step(*args, **kwargs)

    monkeypatch.setattr(crawler, 'step', slow)
    assert not run(monkeypatch, window, window.segment_button,
                   lambda dialog: dialog.run())
    assert not window.messages
    assert not window.experiment.segmented.any()


@needs_qt
def test_retrack_dialog(window, crawler, reader, monkeypatch):
    def refuse(dialog):
        return dialog.run()

    assert not run(monkeypatch, window, window.retrack_button, refuse)
    assert 'not been segmented' in window.messages.pop()
    list(segment(window.experiment, reader, 'm', [Input('Phase')]))

    def machine(dialog):
        dialog.top.setText('x')
        assert not dialog.run()
        assert 'rows' in window.messages.pop()
        dialog.top.setText('')
        dialog.phase.setText('0')
        dialog.phase_channel.setCurrentText('GFP')
        dialog.inverted.setChecked(True)
        dialog.traps.setText('2')
        return dialog.run()

    assert run(monkeypatch, window, window.retrack_button, machine)
    window.messages.clear()

    def overlap(dialog):
        dialog.method.setCurrentText('Overlap')
        dialog.threshold.setText('.3')
        dialog.first.setValue(3)
        return dialog.run()

    assert run(monkeypatch, window, window.retrack_button, overlap)
    experiment = window.experiment
    trap = experiment.load_position(experiment.positions[0]).traps[1]
    assert sorted(trap.cells[0]) == [1, 2]
    # Those of the second time point are already 3 and 4, as all were debris
    assert sorted(trap.cells[2]) == sorted(trap.cells[5]) == [5, 6]


@needs_qt
def test_worker(window):
    """Errors and results come from another thread"""
    from baby.gui.ui.progress import run_steps

    threads = []

    def steps(error=None):
        threads.append(threading.current_thread())
        yield 1
        if error:
            raise error

    assert run_steps(window, 'Test', steps(), 1)
    assert threads[0] is not threading.main_thread()
    assert not run_steps(window, 'Test', steps(BadParam('no')), 1)
    assert window.messages.pop() == 'no'
    with pytest.raises(ZeroDivisionError):
        run_steps(window, 'Test', steps(ZeroDivisionError()), 1)


@needs_qt
def test_collects_garbage_in_main_thread(window):
    """PyQt can otherwise crash while windows are being deleted"""
    from baby.gui.ui.progress import run_steps
    threads = []

    def record(phase, info):
        threads.append(threading.current_thread())

    def steps():
        end = time.monotonic() + .4
        while time.monotonic() < end:
            cycle = []
            cycle.append(cycle)
        yield

    limits = gc.get_threshold()
    gc.set_threshold(50, 5, 5)
    gc.callbacks.append(record)
    try:
        assert run_steps(window, 'Test', steps(), 1)
    finally:
        gc.callbacks.remove(record)
        gc.set_threshold(*limits)
    assert set(threads) == {threading.main_thread()}
    assert gc.isenabled()
