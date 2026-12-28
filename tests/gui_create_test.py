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
"""Tests for the windows that create experiments and select traps"""
import os
from importlib.util import find_spec

import numpy as np
import pytest

if not os.environ.get('QT_API'):  # if set, then never skip
    pytest.importorskip('qtpy')
    pytest.importorskip('pyqtgraph')
    if not any(map(find_spec, ('PySide6', 'PyQt6'))):
        pytest.skip('no Qt binding installed', allow_module_level=True)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import tifffile

from baby.gui import qt  # noqa: F401
from qtpy.QtCore import QPoint, QSize, Qt, QTimer
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (QApplication, QCheckBox, QDialog, QFileDialog,
                            QMessageBox, QSpinBox)

from baby.gui.model import Experiment
from baby.gui.processing.traps import has_cells
from baby.gui.ui import create, main
from baby.gui.ui.create import ExperimentWindow
from baby.gui.ui.preview import ZOOMS, brighten, largest_zoom
from baby.gui.ui.traps import TrapsDialog, TrapSelector

from synthetic_experiment import make_experiment
from trap_images import cut, write_images

LEFT, RIGHT = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
NONE, CTRL = (Qt.KeyboardModifier.NoModifier,
              Qt.KeyboardModifier.ControlModifier)


@pytest.fixture(scope='module', autouse=True)
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(scope='module')
def images(tmp_path_factory):
    folder = tmp_path_factory.mktemp('2026-03-04_images')
    centres = write_images(folder / 'a.ome.tif', TimeIncrement=300.,
                           TimeIncrementUnit='s')
    write_images(folder / 'b.ome.tif', 2, 4)
    write_images(folder / 'other.ome.tif', 2, 4, PhysicalSizeX=.1)
    return folder, centres


@pytest.fixture(autouse=True)
def errors(monkeypatch):
    """Messages of dialogs, which are otherwise closed at once

    Tests should remove those that they expect.
    """
    def show(parent, title, text, *args):
        show.found.append(text)
        return show.answer

    show.answer, show.found = QMessageBox.StandardButton.No, []
    for name in ('critical', 'question', 'warning', 'information'):
        monkeypatch.setattr(QMessageBox, name, show)
    monkeypatch.setattr(ExperimentWindow, '_available',
                        lambda self: (1600, 1000))
    yield show
    assert not show.found


@pytest.fixture
def window(images, tmp_path):
    window = ExperimentWindow()
    window.show()
    window.add_files([str(images[0] / 'a.ome.tif')])
    window.set_folder(tmp_path)
    yield window
    window.close()


@pytest.fixture
def dialogs(monkeypatch):
    """Functions to call, in order, in place of showing each dialog"""
    actions = []

    def replace(kind):
        def run(self):
            self.show()
            result = actions.pop(0)(self)
            self.done(result)
            return result
        monkeypatch.setattr(kind, 'exec', run)

    for kind in (TrapsDialog, TrapSelector, create.FolderDialog):
        replace(kind)
    yield actions
    assert not actions


def click(widget, button=LEFT, modifier=NONE):
    assert widget.isEnabled()
    # Only the box and text of a checkbox respond, not the space beside them
    where = (QPoint(8, widget.height() // 2) if isinstance(widget, QCheckBox)
             else QPoint())
    QTest.mouseClick(widget, button, modifier, where)


def click_image(canvas, point, button=LEFT, modifier=NONE):
    y, x = (int((n + .5) * canvas.zoom) for n in point)
    QTest.mouseClick(canvas, button, modifier, QPoint(x, y))


def drag(canvas, start, end):
    points = [QPoint(*(int((n + .5) * canvas.zoom) for n in point[::-1]))
              for point in (start, end)]
    QTest.mousePress(canvas, LEFT, NONE, points[0])
    QTest.mouseMove(canvas, (points[0] + points[1]) / 2)
    QTest.mouseMove(canvas, points[1])
    QTest.mouseRelease(canvas, LEFT, NONE, points[1])


def shown(canvas):
    """The displayed image as an array"""
    image = canvas.image
    return np.array([[image.pixelColor(x, y).red()
                      for x in range(image.width())]
                     for y in range(image.height())])


def expected(image):
    image = image.astype(float) - image.min()
    return np.rint(image * 255 / image.max())


# Parts

def test_largest_zoom():
    assert ZOOMS[largest_zoom((100, 200), (500, 500))] == 1
    assert ZOOMS[largest_zoom((100, 600), (599, 500))] == 1 / 2
    assert ZOOMS[largest_zoom((1100, 600), (900, 500))] == 1 / 3
    assert ZOOMS[largest_zoom((9000, 600), (900, 500))] == 1 / 4


def test_brighten():
    image = brighten(np.ones((10, 12)), [(1, 2), (8, 11), (np.nan, 3)],
                     (5, 3))
    assert (image[:4, 1:4] == 1.5).all() and (image[6:, 10:] == 1.5).all()
    assert (image == 1.5).sum() == 12 + 8


# Creation window

def test_preview(window, images):
    data = tifffile.imread(images[0] / 'a.ome.tif', series=0)
    assert window.channel.currentText() == 'Phase'
    assert window.width() == 230 + 332 and window.preview.canvas.zoom == 1
    assert np.array_equal(shown(window.canvas), expected(data[0, 0, 0]))
    window.section.setCurrentIndex(2)
    window.time_slider.setValue(4)
    assert window.time.currentText() == '5'
    assert np.array_equal(shown(window.canvas), expected(data[4, 0, 2]))
    window.time.setCurrentIndex(1)
    assert window.time_slider.value() == 1
    window.flip.setChecked(True)
    window.rotation.setCurrentIndex(1)
    assert np.array_equal(shown(window.canvas),
                          expected(np.rot90(data[1, 0, 2, ::-1])))
    window.channel.setCurrentIndex(1)
    window.position_menu.setCurrentIndex(1)
    assert window.channel.currentText() == 'GFP'
    assert window.section.currentText() == '3'
    assert window.time.currentText() == '1'
    window.zoom.setCurrentIndex(ZOOMS.index(4))
    assert window.canvas.size() == QSize(800, 920)


def test_scrolling(window):
    window.zoom.setCurrentIndex(ZOOMS.index(4))
    window.resize(700, 540)
    QTest.qWait(1)
    preview = window.preview
    assert preview.x_slider.isEnabled() and preview.y_slider.isEnabled()
    preview.y_slider.setValue(preview.y_slider.maximum())
    assert window.canvas.y() == (preview.area.viewport().height()
                                 - window.canvas.height())
    preview.x_slider.setValue(37)
    assert window.canvas.x() == -37


def test_metadata_from_images(window, errors):
    assert window.date.text() == '2026-03-04'
    assert window.pixel_size.text() == '0.263'
    assert window.interval.placeholderText().startswith('5 minutes')
    assert [window.position_table.item(1, i).text() for i in range(3)] == [
        'pos002', 'XY2', '']
    window.date.setText('4/3/2026')
    window.date.editingFinished.emit()
    assert 'yyyy-MM-dd' in window.statusBar().currentMessage()


def test_file_list(window, images, errors):
    window.position_table.item(1, 2).setText('mutant')
    window.add_files([str(images[0] / 'b.ome.tif')])
    assert window.position_menu.count() == 4 and window.file_list.count() == 2
    assert window.position_table.item(1, 2).text() == 'mutant'
    window.add_files([str(images[0] / 'other.ome.tif')])
    assert 'Pixel sizes must not differ' in errors.found.pop()
    assert window.file_list.count() == 2 and window.position_menu.count() == 4

    # Stacking
    click(window.stacking)
    assert window.position_menu.count() == 2 and window.time.count() == 10
    assert window.per_stack.count() == 1
    window.axis.setCurrentIndex(1)  # these differ in the number of frames
    assert 'differ in size' in errors.found.pop()
    assert not window.stacking.isChecked() and window.time.count() == 6
    window.axis.setCurrentIndex(0)

    window.file_list.setCurrentRow(0)
    click(window.remove_file)
    assert window.file_list.count() == 1 and window.time.count() == 4
    click(window.stacking)
    assert window.per_stack.itemText(1) == '2 in stack'
    window.per_stack.setCurrentIndex(1)
    assert window.per_stack.currentText() == '2 in stack'
    assert window.position_menu.count() == 1 and window.time.count() == 8
    click(window.remove_file)
    assert window.position_menu.currentText() == 'None'
    assert window.reader is None and not window.remove_file.isEnabled()
    assert not window.stacking.isChecked()


def test_draw_trap(window, images):
    data = tifffile.imread(images[0] / 'a.ome.tif', series=0)
    assert not window.draw_trap.isEnabled()
    click(window.use_traps)
    window.section.setCurrentIndex(1)
    drag(window.canvas, (10, 10), (40, 40))
    assert window.template is None
    click(window.draw_trap)
    drag(window.canvas, (50, 60), (76, 90))
    assert np.array_equal(window.template, data[0, 0, 1, 50:77, 60:91])
    # Try again, in the other direction and past the edge
    drag(window.canvas, (30, 40), (-20, 12))
    assert np.array_equal(window.template, data[0, 0, 1, :31, 12:41])
    assert window.trap_channel == ('Phase', 1)
    click(window.draw_done)
    drag(window.canvas, (50, 60), (76, 90))
    assert window.template.shape == (31, 29)
    assert window.template_view.image.width() == 29
    window.flip.setChecked(True)
    assert window.template is None
    # Too close to the edge for the usual size
    click(window.draw_trap)
    drag(window.canvas, (170, 200), (220, 250))
    assert window.template.shape == (29, 29)
    click(window.use_traps)
    assert window.template is None and not window.draw_done.isEnabled()


def test_groups(window):
    click(window.add_group)
    assert not window.groups
    window.position_table.selectRow(1)
    click(window.add_group)
    window.position_table.selectAll()
    click(window.add_group)
    assert window.groups == {'group1': [1], 'group2': [0, 1]}
    window.group_table.item(0, 0).setText('mutant')
    assert window.groups == {'mutant': [1], 'group2': [0, 1]}
    window.group_table.item(0, 0).setText('group2')
    assert window.group_table.item(0, 0).text() == 'mutant'
    assert window.group_table.item(1, 1).text() == 'pos001, pos002'
    window.group_table.selectRow(1)
    click(window.remove_group)
    assert window.groups == {'mutant': [1]}


def test_checks_before_creating(window, errors, tmp_path):
    for widget, text, message in (
            (window.pixel_size, 'x', 'invalid pixel size'),
            (window.pixel_size, '', 'pixel size needs'),
            (window.interval, '-1', 'invalid time interval'),
            (window.date, 'today', 'yyyy-MM-dd')):
        before = widget.text()
        widget.setText(text)
        window.create()
        assert message in errors.found.pop()
        widget.setText(before)
    click(window.use_traps)
    window.create()
    assert 'Draw a trap' in errors.found.pop()
    window.folder = tmp_path / 'missing'
    window.create()
    assert 'valid save folder' in errors.found.pop()
    click(window.remove_file)
    window.create()
    assert 'valid image' in errors.found.pop()
    assert not list(tmp_path.iterdir()) and window.experiment is None


def test_create_then_select_and_track(window, images, dialogs, errors,
                                      tmp_path, monkeypatch):
    """The entire workflow until experiments are ready to be segmented"""
    centres = images[1][0]
    middle = centres[abs(centres - 100).sum(axis=1).argmin()]
    window.section.setCurrentIndex(1)
    click(window.use_traps)
    click(window.draw_trap)
    drag(window.canvas, middle - (15, 13), middle + (15, 13))
    click(window.draw_done)
    window.channel_table.item(1, 1).setText('Brightfield')
    window.position_table.item(1, 2).setText('mutant')
    window.tabs.setCurrentIndex(4)
    click(window.create_button)

    experiment = window.experiment
    assert experiment.positions == ['pos001', 'mutant']
    assert (tmp_path / 'experiment.h5').exists()
    assert window.windowTitle() == str(tmp_path)
    assert not window.create_button.isEnabled()
    assert not window.add_file.isEnabled() and window.flip.isChecked() is False
    template = experiment.trap_templates[0]
    assert template.shape == (31, 27)
    click(window.curate_button)
    assert '"pos001" has no traps' in errors.found.pop()

    counts = []

    def select_first(selector):
        """Check the traps that were found, then edit them"""
        canvas = selector.canvas
        found = selector.centres.copy()
        assert tuple(middle) in map(tuple, found)
        inside = (((found > (10, 9)) & (found < (189, 220))).all(axis=1))
        assert inside.all() and len(canvas.boxes) == 4
        assert np.array_equal(
            shown(canvas), expected(brighten(selector.image, found,
                                             (31, 27)).astype(float)))
        click_image(canvas, middle + (3, -4), RIGHT)
        assert len(selector.centres) == len(found) - 1
        assert tuple(middle) not in map(tuple, selector.centres)
        click_image(canvas, middle + (3, -4))  # moves to the best location
        assert tuple(selector.centres[-1]) == tuple(middle)
        click_image(canvas, middle, LEFT, CTRL)
        assert len(selector.centres) == len(found) - 1
        click(selector.detect_button)
        assert np.array_equal(selector.centres, found)
        QTest.keyClick(selector, Qt.Key.Key_H)
        assert 'Right click' in errors.found.pop()
        counts.append(len(found))
        return 1

    def select_second(selector):
        assert '(2 of 2)' in selector.windowTitle()
        counts.append(len(selector.centres))
        return 1

    def run(dialog):
        assert dialog.channel.currentText() == 'Brightfield_002'
        dialog.last.setValue(5)
        click(dialog.run_button)
        return dialog.result()

    dialogs += [run, select_first, select_second]
    click(window.traps_button)
    saved = Experiment.load(tmp_path)
    assert saved.traps_tracked.tolist() == [True, True]
    for name, count in zip(saved.positions, counts):
        position = saved.load_position(name)
        assert position.centres.shape == (6, count, 2)
        assert np.array_equal(position.centres[4] - position.centres[0],
                              np.tile([4, -8], (count, 1)))
        assert np.isnan(position.centres[5]).all()
    text = (tmp_path / 'log.txt').read_text()
    for name in ('creating new experiment', 'selecting traps',
                 'tracking traps in time'):
        assert 'Successfully completed ' + name in text

    # The traps are shown on the image
    window.time_slider.setValue(4)
    position = saved.load_position('pos001')
    image = window.cache.whole(position, window.channel.currentText(), 4)
    assert np.array_equal(shown(window.canvas), expected(brighten(
        image, position.centres[4], (31, 27))))

    # Track the last frame without selecting again
    def track_more(dialog):
        dialog.last.setValue(6)
        click(dialog.select)
        click(dialog.keep)
        click(dialog.run_button)
        return dialog.result()

    dialogs.append(track_more)
    click(window.traps_button)
    position = saved.load_position('mutant')
    assert np.array_equal(position.centres[5] - position.centres[0],
                          np.tile([5, -10], (counts[1], 1)))

    # Then open for curation, although there are not yet any cells
    window.position_menu.setCurrentIndex(1)
    click(window.curate_button)
    assert window.curation.position.name == 'mutant'
    assert window.curation.controls.traps.count() == counts[1]
    window.close()
    assert not window.curation.isVisible()


def test_create_without_traps(window, tmp_path):
    click(window.create_button)
    experiment = Experiment.load(tmp_path)
    assert not experiment.has_traps
    assert np.allclose(experiment.times[1], 5 * np.arange(6))
    click(window.curate_button)
    assert window.curation.controls.traps.count() == 1


def test_add_folder(window, tmp_path, dialogs, errors, monkeypatch):
    for name in 'AB':
        (tmp_path / 'in' / name).mkdir(parents=True)
        for t in range(3):
            tifffile.imwrite(tmp_path / 'in' / name / 'x_{}_BF.tif'.format(
                t), np.arange(600, dtype='uint16').reshape(20, 30) + t)
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: str(tmp_path / 'in'))
    click(window.add_folder)
    assert 'Remove the present images' in errors.found.pop()
    click(window.remove_file)

    def describe(dialog):
        dialog.accept()  # the usual names need a number for the z section
        assert 'match the template' in errors.found.pop()
        dialog.template.setEditText('<pos>/*_<t>_<channel>')
        dialog.accept()
        return dialog.result()

    dialogs.append(describe)
    click(window.add_folder)
    assert [window.position_menu.itemText(i) for i in range(2)] == ['A', 'B']
    assert window.time.count() == 3 and not window.stacking.isEnabled()
    window.add_files(['a.tif'])
    assert 'Remove the folder' in errors.found.pop()
    window.pixel_size.setText('.2')
    window.interval.setText('2')
    window.date.setText('2026-01-02')
    window.position_table.item(0, 2).setText('first')
    (tmp_path / 'out').mkdir()
    window.set_folder(tmp_path / 'out')
    click(window.create_button)
    experiment = Experiment.load(tmp_path / 'out')
    assert experiment.positions == ['first', 'B']
    assert experiment.times[1].tolist() == [0, 2, 4]
    window.position_menu.setCurrentIndex(1)
    assert np.array_equal(shown(window.canvas), expected(
        np.arange(600).reshape(20, 30)))


# Existing experiments

@pytest.fixture
def experiment(tmp_path):
    """Already segmented, and with a template"""
    experiment = make_experiment(tmp_path, 4, 2)
    position = experiment.load_position('pos001')
    image = tifffile.imread(
        tmp_path / 'images' / 'pos001' / position.files[0][0])
    experiment.trap_templates = [cut(image, position.centres[0, 0], (61, 61))]
    experiment.trap_channel = 0
    experiment.segmented[:] = experiment.tracked[:] = True
    experiment.marks = {'isCurated': {(0, 1, 2), (1, 0, 0)}}
    experiment.save()
    return experiment


@pytest.fixture
def opened(experiment):
    window = main.MainWindow()
    window.show()
    assert window.open(experiment.folder)
    yield window.experiment
    window.close()


def test_open_existing(opened, experiment):
    assert opened.tabs.tabText(opened.tabs.currentIndex()) == 'Process'
    assert opened.date.text() == '2026-01-01'
    assert opened.interval.text() == '5'
    assert not opened.use_traps.isEnabled()
    assert opened.template is not None
    click(opened.curate_button)
    first = opened.curation
    assert first.isVisible()
    click(opened.curate_button)  # only one at a time
    assert not first.isVisible() and opened.curation.isVisible()
    opened.position_table.selectRow(0)
    click(opened.add_group)
    assert Experiment.load(experiment.folder).groups == {'group1': [0]}


def test_protects_cells(opened, experiment, dialogs, errors):
    def saved(name='pos001'):
        return experiment.load_position(name)

    def run(dialog):
        click(dialog.run_button)
        return 0

    def track(dialog):
        click(dialog.select)
        click(dialog.run_button)
        return 0

    before = saved().centres
    # Neither by tracking, nor by selecting differently
    dialogs.append(track)
    click(opened.traps_button)
    assert 'remove all cells from: pos001, pos002' in errors.found.pop()

    def remove(selector):
        assert np.array_equal(selector.centres, before[0])
        click_image(selector.canvas, before[0, 1], RIGHT)
        return 1

    dialogs += [run, remove]
    click(opened.traps_button)
    assert 'remove all cells from: pos001.' in errors.found.pop()
    # Nothing is lost if traps are accepted as they are, or on cancelling
    dialogs += [run, lambda selector: 1, lambda selector: 0]
    click(opened.traps_button)
    assert has_cells(saved()) and has_cells(saved('pos002'))
    assert np.array_equal(saved().centres, before)
    assert 'selecting traps was cancelled' in (
        experiment.folder / 'log.txt').read_text()

    errors.answer = QMessageBox.StandardButton.Yes

    def only_first(dialog):
        dialog.positions.clearSelection()
        dialog.positions.item(0).setSelected(True)
        return run(dialog)

    dialogs += [only_first, remove]
    click(opened.traps_button)
    assert len(errors.found) == 1 and errors.found.pop()
    assert not has_cells(saved()) and has_cells(saved('pos002'))
    assert saved().centres.shape == (4, 3, 2)
    result = Experiment.load(experiment.folder)
    assert result.segmented.tolist() == [False, True]
    assert result.traps_tracked.tolist() == [True, False]
    assert result.marks == {'isCurated': {(1, 0, 0)}}


def test_exclude_traps_that_drift(window, images, dialogs, monkeypatch):
    centres = images[1][0]
    middle = centres[abs(centres - 100).sum(axis=1).argmin()]
    click(window.use_traps)
    click(window.draw_trap)
    drag(window.canvas, middle - (15, 13), middle + (15, 13))
    click(window.create_button)
    boxes, counts = [], []

    def select(selector):
        boxes.append(selector.canvas.boxes)
        counts.append(len(selector.centres))
        return 1

    def run(dialog):
        click(dialog.lost)
        click(dialog.run_button)
        return 0

    dialogs += [run, select, select]
    click(window.traps_button)
    # Traps move down by 5 and left by 10
    assert [box[2] for box in boxes[0]] == [11, 11, 200, 200]
    assert boxes[1][1] == (184, 0, 16, 230)
    assert boxes[1][2] == (0, 0, 200, 20)
    position = window.experiment.load_position('pos001')
    assert 0 < len(position.traps) <= counts[0]
    assert (position.centres[-1] > (10, 9)).all()
    assert (position.centres[-1] < (189, 220)).all()


def test_maintenance(opened, experiment, errors, monkeypatch, tmp_path):
    """Each button, with the values for any form set by a timer"""
    buttons = opened.maintenance.buttons
    errors.answer = QMessageBox.StandardButton.Yes

    def fill(*values, tick=False):
        def act():
            dialog = QApplication.activeModalWidget()
            for widget, value in zip(dialog.findChildren(QSpinBox), values):
                widget.setValue(value)
            for widget in dialog.findChildren(QCheckBox):
                widget.setChecked(tick)
            QDialog.accept(dialog)
        QTimer.singleShot(0, act)

    fill(3, -2)
    click(buttons['Channel offsets...'])
    assert opened.experiment.transform.offsets[0].tolist() == [3, -2]
    fill()
    click(buttons['Clear segmentation...'])
    assert 'pos001, pos002' in errors.found.pop()
    assert not has_cells(experiment.load_position('pos002'))
    fill(2, 3, tick=True)
    click(buttons['Time points...'])
    assert 'cannot be undone' in errors.found.pop()
    assert experiment.load_position('pos001').to_process.tolist() == [1, 2]

    field = tmp_path / 'field.tif'
    tifffile.imwrite(field, np.full((150, 200), 2, 'float32'))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName',
                        lambda *args: (str(field), ''))
    fill()  # the first channel is not yet chosen, so nothing happens
    click(buttons['Flat field...'])
    monkeypatch.setattr('baby.gui.ui.maintain.choose_items',
                        lambda *args, **kwargs: ['GFP'])
    click(buttons['Flat field...'])
    assert Experiment.load(experiment.folder).transform.flat_fields[
        4].mean() == 2
    click(buttons['Flat field...'])
    assert 'Remove the present' in errors.found.pop()
    assert not opened.experiment.transform.flat_fields
    tifffile.imwrite(field, np.ones((5, 5), 'float32'))
    click(buttons['Flat field...'])
    assert '150 rows and 200 columns' in errors.found.pop()

    copy = tmp_path / 'other' / 'copy'
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: str(copy))
    click(buttons['Copy experiment...'])
    assert 'inside the original' in errors.found.pop()
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: str(experiment.folder / 'images'))
    click(buttons['Find images...'])
    assert opened.raw.std() > 0 and not errors.found


def test_main_window(experiment, errors, tmp_path):
    window = main.MainWindow()
    window.show()
    click(window.buttons['New experiment...'])
    first = window.experiment
    assert first.isVisible() and first.experiment is None
    assert not window.open(tmp_path / 'missing')
    assert 'missing' in errors.found.pop() and not first.isVisible()
    assert window.curate(experiment.folder)
    curation = window.curation
    assert window.open(experiment.folder) and not curation.isVisible()
    assert window.curate(experiment.folder)  # shares the open experiment
    assert window.curation is curation
    assert window.experiment.curation.isVisible()

    # There is nothing to show without images
    window.experiment.close()
    source = experiment.source['root']
    experiment.source['root'] = str(tmp_path / 'elsewhere')
    experiment.save()
    assert not window.open(experiment.folder)
    assert 'elsewhere' in errors.found.pop()
    experiment.source['root'] = source
    window.close()


def test_convert(tmp_path, errors):
    window = main.MainWindow()
    click(window.buttons['Convert Matlab experiment...'])
    converter = window.converter
    converter.source.setText(str(tmp_path))
    click(converter.run_button)
    assert not converter.run_button.isEnabled()
    for _ in range(300):
        if not converter.running:
            break
        QTest.qWait(100)
    QTest.qWait(10)
    assert 'baby-gui-convert:' in converter.output.toPlainText()
    assert converter.run_button.isEnabled()
    opened = []
    window.open = opened.append
    errors.answer = QMessageBox.StandardButton.Yes
    converter.output.setPlainText('\nSaved to /some/folder')
    converter._finished()
    assert opened == ['/some/folder'] and 'check the report' in (
        errors.found.pop())
    window.close()
    assert not converter.isVisible()
