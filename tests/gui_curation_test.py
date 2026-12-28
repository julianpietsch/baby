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
"""Tests for the curation window, driven by keys and the mouse"""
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

from baby.gui import qt  # noqa: F401
from qtpy.QtCore import QPoint, QPointF, QSize, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QFileDialog, QMessageBox

from baby.gui.images import ImageCache, open_images, relocate
from baby.gui.images.readers import MissingReader
from baby.gui.model import Cell, Experiment, Position, Trap
from baby.gui.ui import curation, main, render
from baby.gui.ui.controls import MODES
from baby.gui.ui.render import FocusPicker, Geometry, Outline

from synthetic_experiment import make_experiment

Key, Button = Qt.Key, Qt.MouseButton
CTRL, SHIFT = (Qt.KeyboardModifier.ControlModifier,
               Qt.KeyboardModifier.ShiftModifier)


# Rendering

def test_jet():
    # From Matlab
    assert np.allclose(render.jet(8), [
        [0, 0, 1], [0, .5, 1], [0, 1, 1], [.5, 1, .5], [1, 1, 0], [1, .5, 0],
        [1, 0, 0], [.5, 0, 0]])
    assert render.track_colour(1) == render.track_colour(101)
    assert len({render.track_colour(i) for i in range(100)}) == 100


@pytest.mark.parametrize('zoomed', [None, 1])
def test_geometry(zoomed):
    g = Geometry((40, 50), (30, 35), 2, 2, (4, 7), zoomed, (12, 15))
    assert g.size == (3 + 38 * 5, 3 + 33 * 2)
    rng = np.random.default_rng(0)
    image = np.zeros((40, 50))
    for column in range(5):
        for row in range(2):
            point = np.array([rng.integers(10, 18), rng.integers(10, 18)])
            position = g.to_strip(point, column, row)
            assert g.locate(position) == (column, row)
            assert np.allclose(g.to_image(position, column, row), point)
            # Agrees with where that pixel is drawn
            image[:] = 0
            image[tuple(point)] = 1
            strip = g.background() * 0
            g.place(strip, g.draw(image, [], column), column, row)
            x, y = np.floor(position).astype(int)
            assert strip[y, x, 0] == strip.max() > .5
    assert g.locate((1, 10)) is None and g.locate((39, 10)) is None
    assert g.locate((190.5, 10)) is None and g.locate((-1, 10)) is None


def test_zoom_stays_within_image():
    for centre in ((0, 0), (39, 49)):
        g = Geometry((40, 50), (40, 50), 0, zoomed=0, zoom_centre=centre)
        assert g.draw(np.ones((40, 50)), [], 0).shape == (40, 50, 3)


def test_draw_outlines():
    image = np.full((4, 5), .25)
    rgb = render.draw_outlines(image, [
        Outline(np.array([0, 7]), (1, 0, .5)),
        Outline(np.array([8]), (1, 0, .5), True)], (4, 5))
    assert np.allclose(rgb[1, 2], [.75, .25, .5])
    assert np.allclose(rgb[1, 3], [.5, .175, .3375])
    assert np.allclose(rgb[2], .25)
    # Only part of the image
    part = render.draw_outlines(image[1:, 2:], [
        Outline(np.array([0, 7]), (1, 0, .5))], (4, 5), (1, 2))
    assert np.allclose(part[0, 0], [.75, .25, .5])
    assert np.allclose(part[1:], .25)


def test_focus_picker():
    g = Geometry((61, 61), (61, 61), 1, 3)
    picker = FocusPicker(g, 3)
    assert picker.fits
    strip = np.zeros((*g.size[::-1], 3))
    picks = [picker.pick(y) for y in range(g.size[1])]
    order = [p for p, last in zip(picks, [None] + picks)
             if p is not None and p != last]
    assert order == [-.5, 0, .5, 1, 1.5, 2, 2.5]
    x = g.origin(0, 0)[0] + g.tile[1] // 2 - picker.shape[1] // 2 - 2
    for focus in order:
        strip[:] = 0
        picker.draw(strip, np.zeros((3, 61, 61)), (0, 60), focus)
        green = np.flatnonzero(strip[:, x, 1] == 1)
        assert {picks[y] for y in green} == {focus}
    assert not FocusPicker(Geometry((61, 61), (20, 61), 1, 1), 3).fits


def test_overview():
    image = np.full((40, 60), .5)
    centres = np.array([(10, 10), (30, 45), (np.nan, np.nan)])
    rgb = render.draw_overview(image, centres, (11, 9), 1)
    assert np.allclose(rgb[5:16, 6:15], .5) and np.allclose(rgb[4, 6], .35)
    assert np.allclose(rgb[24, 45], [.7, .7, .35])
    cell = Cell(np.array([5., 4.]), pixels=np.array([5 * 9 + 4]))
    render.draw_overview_cells(rgb, image, {1: cell}, {1}, (11, 9),
                               centres[1])
    assert np.allclose(rgb[30, 45], [.5, np.sqrt(.5), .5])


# Window

@pytest.fixture(scope='module')
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(scope='module')
def saved(tmp_path_factory):
    folder = tmp_path_factory.mktemp('synthetic')
    make_experiment(folder)
    return folder


@pytest.fixture
def folder(saved, tmp_path):
    """A copy that can be changed, though sharing images"""
    for name in ('experiment.h5', 'positions/pos001.h5',
                 'positions/pos002.h5'):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes((saved / name).read_bytes())
    return tmp_path


@pytest.fixture
def errors(monkeypatch):
    """Messages of dialogs, which are otherwise closed at once"""
    found = []

    def show(parent, title, text, *args):
        found.append(text)
        return show.answer

    show.answer = QMessageBox.StandardButton.No
    show.found = found
    for name in ('critical', 'question', 'warning'):
        monkeypatch.setattr(QMessageBox, name, show)
    return show


@pytest.fixture
def window(app, folder, errors, monkeypatch):
    monkeypatch.setattr(curation.CurationWindow, '_available',
                        lambda self: QSize(1600, 1000))
    experiment = Experiment.load(folder)
    window = curation.CurationWindow(
        experiment, ImageCache(experiment, open_images(experiment)))
    window.show()
    window.activateWindow()
    QTest.qWait(1)
    window.errors = errors.found
    yield window
    window.unsaved_position = window.unsaved_experiment = False
    window.close()
    assert not errors.found


def press(window, key, modifier=Qt.KeyboardModifier.NoModifier):
    QTest.keyClick(QApplication.focusWidget() or window, key, modifier)


def pixel(window, position):
    """Position in the widget for a position in the strip"""
    strip = window.strip
    return strip.view.mapFromScene(
        strip.box.mapViewToScene(QPointF(*position)))


def click(window, column, label=None, point=None, row=0,
          button=Button.LeftButton,
          modifier=Qt.KeyboardModifier.NoModifier):
    """Click on a cell or a point in the image in a column"""
    if point is None:
        frame = int(window.frames[window.time + column - window.context])
        point = window.trap.cells[frame][label].centre
    position = window.geometry.to_strip(point, column, row)
    QTest.mouseClick(window.strip.view.viewport(), button, modifier,
                     pixel(window, position))


def drag(window, start, end, modifier=Qt.KeyboardModifier.NoModifier):
    """Drag from one position in the strip to another"""
    view = window.strip.view.viewport()
    start, end = pixel(window, start), pixel(window, end)
    QTest.mouseMove(view, start)
    QTest.mousePress(view, Button.LeftButton, modifier, start)
    for i in range(1, 6):
        QTest.mouseMove(view, start + QPoint(
            round((end.x() - start.x()) * i / 5),
            round((end.y() - start.y()) * i / 5)))
        QTest.qWait(12)
    QTest.mouseRelease(view, Button.LeftButton, modifier, end)
    QTest.qWait(12)


def frames_of(window, label):
    return [f for f, cells in sorted(window.trap.cells.items())
            if label in cells]


def test_shortcuts(window):
    c = window.controls
    for name, _, key in MODES:
        press(window, getattr(Key, 'Key_' + key.upper()),
              SHIFT if key.isupper() else Qt.KeyboardModifier.NoModifier)
        assert window.mode == name
    for i in (1, 2, 0):
        press(window, getattr(Key, 'Key_{}'.format(i + 1)))
        assert c.outline_mode.currentIndex() == i
    for key, modifier, i in ((Key.Key_B, SHIFT, 1), (Key.Key_R, None, 2),
                             (Key.Key_B, None, 0)):
        press(window, key, modifier or Qt.KeyboardModifier.NoModifier)
        assert c.add_mode.currentIndex() == i
    for key, checkbox in ((Key.Key_F, c.outlines), (Key.Key_L, c.arrows),
                          (Key.Key_W, c.zoom_active), (Key.Key_O, c.orphans)):
        for _ in range(2):
            before = checkbox.isChecked()
            press(window, key)
            assert checkbox.isChecked() != before
    press(window, Key.Key_M)
    assert c.track_mode.currentText() == 'Daughter areas'
    press(window, Key.Key_M)
    assert c.track_mode.currentText() == 'Standard'
    press(window, Key.Key_T, SHIFT)
    assert not c.refresh_tracks.isChecked()
    press(window, Key.Key_0)
    assert window.zoom == .5


def test_moving_in_time(window):
    c = window.controls
    # Also when a list has the focus, except for its own up and down keys
    for widget in (window.strip.view, c.traps, c.mode):
        widget.setFocus()
        for key, time in ((Key.Key_Left, 0), (Key.Key_Right, 1),
                          (Key.Key_Space, 2), (Key.Key_Left, 1),
                          (Key.Key_Left, 0)):
            press(window, key)
            assert window.time == window.slider.value() == time
    press(window, Key.Key_Down)
    assert window.mode == 'editoutline'
    window.slider.setValue(4)
    press(window, Key.Key_Right)
    assert window.time == 4
    press(window, Key.Key_R, SHIFT)
    press(window, Key.Key_Space)
    assert window.time == 3
    # The space bar uses a button only if chosen with the tab key
    QTest.mouseClick(c.arrows, Button.LeftButton)
    arrows = c.arrows.isChecked()
    press(window, Key.Key_Space)
    assert window.time == 2 and c.arrows.isChecked() == arrows
    c.arrows.setFocus(Qt.FocusReason.TabFocusReason)
    press(window, Key.Key_Space)
    assert window.time == 2 and c.arrows.isChecked() != arrows


def test_right_click_selects(window):
    window.slider.setValue(2)
    click(window, 3, 2, button=Button.RightButton)
    assert (window.label, window.shift) == (2, 1)
    assert window.mode == 'editoutline' and not window.unsaved_position
    assert window.controls.cells.currentItem().text() == 'Cell 2'
    click(window, 2, 1, modifier=CTRL)
    assert (window.label, window.shift) == (1, 0)
    for mode, after in (('removeoutline', 'addoutline'),
                        ('removecell', 'addcell'),
                        ('breaktracks', 'swaptracks'),
                        ('swaptracks', 'swaptracks'),
                        ('setdaughter', 'setdaughter')):
        window.mode = mode
        click(window, 2, 3, button=Button.RightButton)
        assert window.label == 3 and window.mode == after
        window.change_cell(1)
    click(window, 0, 1, modifier=SHIFT)  # ignored
    assert not window.unsaved_position


def test_click_through_overlays(window):
    """The arrow of a mother starts exactly from its centre"""
    window.slider.setValue(4)
    assert window.tracks.daughters[4, 1]
    window.mode = 'selectcells'
    window.trap.selected.clear()
    click(window, 2, 1)
    assert window.trap.selected == {1}


def test_morph(window):
    window.slider.setValue(1)
    window.mode = 'editoutline'
    before = window.trap.cells[2][1]
    target = before.centre + [0, 14]
    click(window, 3, point=target)
    after = window.trap.cells[2][1]
    changed = np.flatnonzero(after.radii != before.radii)
    assert changed.tolist() == [2]
    assert after.radii[2] == pytest.approx(14, abs=.5)
    assert window.trap.original[2][1] is before and window.unsaved_position
    # In a zoomed column, and a different row
    window.show_channels(['Brightfield', 'GFP'])
    window.controls.zoom_active.setChecked(True)
    click(window, 2, point=window.trap.cells[1][1].centre + [6, 0], row=1)
    assert window.trap.cells[1][1].radii[0] == pytest.approx(6, abs=.3)


def test_add_and_remove(window):
    c = window.controls
    window.slider.setValue(2)
    press(window, Key.Key_X)
    label = window.trap.nearest(2, (30, 30))
    click(window, 2, label)
    assert label not in window.trap.cells[2]
    frames = frames_of(window, label)
    window.change_cell(label)
    press(window, Key.Key_A)
    click(window, 2, point=(30, 30))
    assert set(frames_of(window, label)) == {*frames, 2}
    assert window.trap.cells[2][label].autogen
    # A new cell does not become active
    press(window, Key.Key_A, SHIFT)
    press(window, Key.Key_B, SHIFT)
    n = len(window.tracks.labels)
    click(window, 4, point=(20.2, 40.4))
    new = max(window.tracks.labels)
    assert window.trap.cells[4][new].centre.tolist() == [20, 40]
    assert window.label == label and c.cells.count() == n + 1
    # Only the active cell can be removed
    press(window, Key.Key_X, SHIFT)
    click(window, 4, new)
    assert new in window.tracks.labels
    assert 'Only the active cell' in window.statusBar().currentMessage()
    window.change_cell(new)
    click(window, 4, new)
    assert new not in window.tracks.labels
    assert window.label == max(window.tracks.labels)


def test_first_cell(window):
    trap = window.trap
    trap.cells.clear()
    window._update_cells()
    window.refresh()
    assert window.label is None and window.controls.cells.count() == 0
    for mode, _, _ in MODES:
        window.mode = mode
        if mode not in ('addoutline', 'addcell'):
            click(window, 2, point=(30, 30))
            click(window, 2, point=(30, 30), button=Button.RightButton)
    for button in (window.controls.copy_next, window.controls.reset,
                   window.controls.last_modified):
        button.click()
    window.change_knots(2)
    for i in range(3):
        window.controls.track_mode.setCurrentIndex(i)
    assert not trap.cells
    window.mode = 'addoutline'
    click(window, 2, point=(30, 30))
    assert window.label == 1 and frames_of(window, 1) == [0]


def test_tracks_and_lineages(window):
    window.slider.setValue(2)
    daughter = next(d for d, m in window.trap.mothers.items() if m == 2)
    press(window, Key.Key_D)
    click(window, 3, 2)
    new = max(window.tracks.labels)
    assert frames_of(window, 2) == [0, 1, 2]
    assert frames_of(window, new) == [3, 4]
    window.change_cell(2)
    press(window, Key.Key_Q)
    click(window, 3, new)
    assert frames_of(window, 2) == list(range(5))
    assert new not in window.tracks.labels

    press(window, Key.Key_G, SHIFT)
    window.slider.setValue(4)
    click(window, 2, daughter)
    assert daughter not in window.trap.mothers
    press(window, Key.Key_G)
    click(window, 2, daughter)
    assert window.trap.mothers[daughter] == 2
    press(window, Key.Key_Z, SHIFT)
    window.trap.selected.clear()
    click(window, 2, 2)
    assert window.trap.selected == {2, daughter}
    press(window, Key.Key_Z)
    click(window, 2, 2, button=Button.RightButton)
    assert window.trap.selected == {daughter}
    assert '[+]' in window.controls.traps.item(0).text()
    window.controls.unselect_all.click()
    assert '[+]' not in window.controls.traps.item(0).text()
    window.controls.select_lineages.click()
    assert {2, daughter} <= window.trap.selected


def test_copy_reset_and_knots(window):
    window.slider.setValue(1)
    original, following = (window.trap.cells[i][1] for i in (1, 2))
    press(window, Key.Key_C)
    assert (window.trap.cells[1][1].radii == following.radii).all()
    press(window, Key.Key_C, SHIFT)
    assert (window.trap.cells[1][1].radii
            == window.trap.cells[0][1].radii).all()
    press(window, Key.Key_6)
    assert len(window.trap.cells[1][1].radii) == 6
    assert window.controls.knots.currentText() == '6'
    window.controls.reset.click()
    assert (window.trap.cells[1][1].radii == original.radii).all()
    # Stops at either end
    window.slider.setValue(0)
    press(window, Key.Key_C, SHIFT)
    assert 'no previous' in window.statusBar().currentMessage()


def test_drag_contour(window):
    window.slider.setValue(1)
    window.show_channels(['Brightfield', 'GFP'])
    press(window, Key.Key_E)
    press(window, Key.Key_2)
    g, before = window.geometry, window.trap.cells[1][1]
    assert [len(handles) for handles in window.strip._handles] == [9, 9]
    centre = before.centre
    knot = centre + before.radii[2] * np.array([0, 1])
    drag(window, g.to_strip(knot, 2, 1), g.to_strip(knot + [0, 6], 2, 1))
    after = window.trap.cells[1][1]
    assert after.radii[2] == pytest.approx(before.radii[2] + 6, abs=.7)
    assert np.allclose(np.delete(after.radii, 2), np.delete(before.radii, 2))
    assert window._drag is None and window.unsaved_position
    # Moving the centre leaves the outline in place
    drag(window, g.to_strip(centre, 2), g.to_strip(centre + [2, 0], 2))
    moved = window.trap.cells[1][1]
    assert np.allclose(moved.centre, centre + [2, 0], atol=.7)
    assert abs(moved.area(window.shape) - after.area(window.shape)) < 12
    # Clicks in this column do nothing, unlike for the others
    click(window, 2, point=centre + [12, 12])
    assert window.trap.cells[1][1] is moved
    window.controls.outlines.setChecked(False)
    assert not window.strip._handles


def test_drag_rectangle(window, monkeypatch):
    window.slider.setValue(1)
    press(window, Key.Key_E)
    press(window, Key.Key_3)

    def handles():
        return [np.array([h.pos().x(), h.pos().y()])
                for h in window.strip._handles[0]]

    before = window.trap.cells[1][1]
    corner, opposite, handle = (handles()[i] for i in (0, 2, 4))
    drag(window, corner, corner + .3 * (corner - opposite))
    after = window.trap.cells[1][1]
    ratio = after.area(window.shape) / before.area(window.shape)
    assert ratio == pytest.approx(1.3**2, abs=.2)
    # The handle can always be reached
    size = np.array(window.geometry.size)
    for label in window.trap.cells[1]:
        window.change_cell(label)
        assert ((handles()[4] > 0) & (handles()[4] < size)).all()
    window.change_cell(1)

    # It rotates and scales around the middle
    handle, middle = handles()[4], window.geometry.to_strip(after.centre, 2)
    drag(window, handle, middle + .8 * (handle - middle))
    smaller = window.trap.cells[1][1]
    assert np.allclose(smaller.centre, after.centre)
    assert np.allclose(smaller.radii, .8 * after.radii, atol=.6)

    # With ctrl, the whole outline moves. Qt only reports this for real events
    monkeypatch.setattr(curation.QApplication, 'keyboardModifiers',
                        staticmethod(lambda: CTRL))
    handle = handles()[4]
    move = np.array([-5, 3]) if handle[0] > 180 else np.array([5, -3])
    drag(window, handle, handle + move, CTRL)
    moved = window.trap.cells[1][1]
    assert np.allclose(moved.centre - smaller.centre, move[::-1], atol=.7)
    assert np.allclose(moved.radii, smaller.radii, atol=1e-6)


def test_shaky_click(window):
    window.mode = 'selectcells'
    window.trap.selected.clear()
    at = window.geometry.to_strip(window.trap.cells[0][1].centre, 2)
    drag(window, at, at + 3)
    assert window.trap.selected == {1}


def test_layouts_and_context(window):
    c = window.controls
    sizes = []
    for layout in (1, 2, 0):
        c.layout_mode.setCurrentIndex(layout)
        for context in (0, 8, 2):
            c.context.setCurrentIndex(context)
        for zoom in (9, 4):
            c.zoom.setCurrentIndex(zoom)
        QTest.qWait(1)
        sizes.append((window.width(), window.height()))
        assert window.controls.size() == QSize(500, 370)
        assert window.width() <= 1600 and window.height() <= 1000
        for widget in (window.strip, window.plot, window.overview, c):
            assert widget.isVisible()
    assert c.scroll_overview.isChecked()  # from the large overview
    assert sizes[0][0] > sizes[2][0]


def test_cropped_strip(window):
    window.controls.zoom.setCurrentIndex(9)
    window.resize(900, 700)
    QTest.qWait(1)
    g = window.geometry
    assert g.tile[1] < g.source[1]
    window.strip.x_slider.setValue(5)
    assert window.geometry.offset[1] == 5
    window.mode = 'addcell'
    window.controls.add_mode.setCurrentIndex(1)
    row = g.offset[0] + g.tile[0] // 2
    click(window, 2, point=(row, 15))
    label = max(window.tracks.labels)
    assert window.trap.cells[0][label].centre.tolist() == [row, 15]


def test_overview_click(window):
    centre = window.position.centres[0, 3]
    window.overview.clicked.emit(tuple(centre + 5))
    assert window.trap_index == 3
    box = window.overview.box
    at = window.overview.view.mapFromScene(box.mapViewToScene(
        QPointF(*(window.position.centres[0, 1][::-1] + .5))))
    QTest.mouseClick(window.overview.view.viewport(), Button.LeftButton,
                     Qt.KeyboardModifier.NoModifier, at)
    assert window.trap_index == 1
    # As in Matlab, the first row is at the bottom
    assert at.y() > window.overview.height() / 2


def test_marks_and_jumps(window):
    c = window.controls
    c.next_curated.click()
    assert 'no later' in window.statusBar().currentMessage()
    for trap, time in ((1, 3), (0, 4), (1, 1)):
        window.jump(trap, time)
        c.mark['isCurated'][0].click()
    c.mark['forCuration'][0].click()
    assert c.traps.item(1).text().endswith('[.] [C]')
    window.jump(0, 0)
    visited = []
    for button in [c.next_curated] * 4 + [c.previous_curated] * 2:
        button.click()
        visited.append((window.trap_index, window.time))
    assert visited == [(0, 4), (1, 1), (1, 3), (1, 3), (1, 1), (0, 4)]
    c.mark['isCurated'][1].click()
    assert window.experiment.marks['isCurated'] == {(0, 1, 3), (0, 1, 1)}

    window.jump(1, 2)
    press(window, Key.Key_C)
    window.jump(0, 0)
    c.last_modified.click()
    assert (window.trap_index, window.time, window.label) == (1, 2, 1)


def test_focus_annotation(window):
    c = window.controls
    assert not c.focus_mode.isEnabled()
    window.show_channels(window.experiment.channels[1:4])
    assert c.focus_mode.isEnabled()
    c.track_size.setCurrentIndex(0)
    c.focus_mode.setChecked(True)
    window.slider.setValue(2)
    cells = window.trap.cells[2]
    for i, label in enumerate(sorted(cells)):
        assert window.label == label
        x = window.geometry.origin(1, 0)[0] + 30
        y = next(y for y in range(window.geometry.size[1])
                 if window.picker.pick(y) == i / 2)
        QTest.mouseClick(window.strip.view.viewport(), Button.LeftButton,
                         Qt.KeyboardModifier.NoModifier,
                         pixel(window, (x, y + 1)))
    assert [window.trap.cells[2][label].focus for label in sorted(cells)
            ] == [i / 2 for i in range(len(cells))]
    click(window, 2, 1)
    assert window.label == 1
    press(window, Key.Key_N)
    assert (window.time, window.label) == (0, 1)
    window.show_channels(['GFP'])
    assert not c.focus_mode.isEnabled() and not c.focus_mode.isChecked()


def test_shuffle_colours(window):
    before = window._colours()
    strip = window.strip.image.image.copy()
    QTest.mouseClick(window.controls.shuffle_colours, Button.LeftButton)
    after = window._colours()
    assert before.keys() == after.keys() and before != after
    assert len(set(after.values())) == len(after)
    assert not np.array_equal(window.strip.image.image, strip)
    window.change_trap(1)
    window.change_trap(0)
    assert window._colours() == after


def test_normalisation(window, monkeypatch):
    before = window.strip.image.image.copy()
    window.controls.auto_norm.click()
    assert (window.strip.image.image != before).any()
    window.adjust_norm()
    dialog = window.findChild(curation.NormDialog)
    dialog.sliders[1].setValue(100)
    assert window.norm['Brightfield'][1] == .1
    dialog.close()


def test_saving(window, folder, monkeypatch, errors):
    window.controls.copy_next.click()
    window.controls.mark['isCurated'][0].click()
    radii = window.trap.cells[0][1].radii
    window.controls.position.setCurrentIndex(1)
    assert window.position.name == 'pos002'
    assert not (window.unsaved_position or window.unsaved_experiment)
    saved = Experiment.load(folder)
    assert saved.marks['isCurated'] == {(0, 0, 0)}
    assert (saved.load_position('pos001').traps[0].cells[0][1].radii
            == radii).all()

    # If saving fails, then stays open and changes are kept
    def fail(position):
        raise OSError('disk is full')

    window.controls.copy_next.click()
    with monkeypatch.context() as patch:
        patch.setattr(window.experiment, 'save_position', fail)
        window.controls.position.setCurrentIndex(0)
        assert window.position.name == 'pos002' and window.unsaved_position
        assert window.controls.position.currentIndex() == 1
        assert not window.close() and window.isVisible()
        assert 'disk is full' in errors.found[-1]
    errors.found.clear()
    assert window.close()
    assert Experiment.load(folder).load_position('pos002').traps[0].modified


def test_image_cache(window, folder, tmp_path, monkeypatch, errors):
    c = window.controls
    c.preload.click()
    assert len(window.cache._frames) == 5
    c.clear.click()
    c.save_cache.click()
    assert (folder / 'cache' / 'pos001' / 'Brightfield.h5').exists()

    other = tmp_path / 'other'
    other.mkdir()
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: str(other))
    c.load_cache.click()
    assert 'does not have' in errors.found.pop()
    c.create_cache.click()
    c.save_cache.click()
    assert (other / 'pos001' / 'Brightfield.h5').exists()
    (other / curation.CACHE_LABEL).write_text('another')
    c.load_cache.click()
    assert 'different experiment' in errors.found.pop()

    # Shows cached images even without the originals
    window.cache.use_folder(folder / 'cache')
    window.cache.reader = MissingReader()
    c.clear.click()
    assert 'Cannot load' in window.statusBar().currentMessage()
    assert window.strip.image.image.std() > 20
    c.overview_from_cache.setChecked(True)
    window.refresh_overview()
    assert window._scaled[1].max() > .5
    window.show_channels(['GFP'])  # not saved, so blank


def test_save_stack(window, tmp_path):
    from baby.io import load_tiled_image
    window.controls.stack_folder.setText(str(tmp_path))
    window.jump(1, 2)
    window.controls.save_stack.click()
    path = tmp_path / 'pos001_trap002_tp0003_Brightfield.png'
    image, info = load_tiled_image(str(path))
    assert info['tp'] == 3 and info['trap'] == 2 and info['ntiles'] == 4
    assert tuple(info['layout']) == (1, 4)
    assert image.shape == (61, 61, 4) and image.dtype == 'uint16'
    expected = window.cache.trap(window.position, 'Brightfield', 1, [2])[0]
    assert (image.max(axis=2) == expected).all()


def test_mosaic(window):
    whole = window.cache.whole(window.position, 'Brightfield', 1)
    mosaic = window.cache.mosaic(window.position, 'Brightfield', 1)
    assert mosaic.shape == whole.shape
    inside = mosaic > 0
    assert (mosaic[inside] == whole[inside]).all()
    assert inside.sum() == 4 * 61 * 61


def test_without_traps(app, folder, errors, monkeypatch):
    experiment = Experiment.load(folder)
    position = experiment.load_position('pos001')
    trap = position.traps[0]
    experiment.save_position(Position(
        'pos001', position.image_shape, position.image_shape,
        np.full((5, 1, 2), 80.), position.processed, position.to_process,
        [trap], has_traps=False, files=position.files))
    window = curation.CurationWindow(
        experiment, ImageCache(experiment, open_images(experiment)))
    window.show()
    assert window.controls.traps.count() == 1
    window.refresh_overview()
    window.overview.clicked.emit((3, 3))
    window.controls.overview_from_cache.setChecked(True)
    # A position without any cells
    experiment.save_position(Position(
        'pos002', (150, 200), (61, 61), np.full((5, 1, 2), 80.),
        np.zeros(5, bool), np.arange(5), [Trap()], files=position.files))
    window.controls.position.setCurrentIndex(1)
    assert window.position.name == 'pos002' and not errors.found
    window.close()


def test_open_from_main_window(app, folder, saved, errors, monkeypatch):
    window = main.MainWindow()
    assert window.curate(folder)
    first = window.curation
    assert first.isVisible() and not errors.found
    assert not window.curate(folder / 'missing')
    assert 'missing' in errors.found.pop()

    # Images that have moved
    experiment = Experiment.load(folder)
    experiment.source['root'] = str(folder / 'elsewhere')
    experiment.save()
    assert window.curate(folder)  # answering no
    assert 'elsewhere' in errors.found.pop() and not errors.found
    assert window.curation.controls.overview_from_cache.isChecked()
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory',
                        lambda *args: str(saved / 'images'))
    errors.answer = QMessageBox.StandardButton.Yes
    assert window.curate(folder)
    assert len(errors.found) == 1
    assert Experiment.load(folder).source['root'] == str(saved / 'images')
    assert window.curation.strip.image.image.std() > 20
    window.close()
    assert not window.curation.isVisible()


def test_relocate(tmp_path):
    (tmp_path / 'a.nd2').touch()
    experiment = Experiment(tmp_path, ['p', 'q'], ['BF'], source={
        'type': 'bioformats', 'files': ['D:\\x\\a.nd2', '/y/a.nd2']})
    relocate(experiment, tmp_path)
    assert experiment.source['files'] == [str(tmp_path / 'a.nd2')] * 2
    experiment.source['files'] = ['D:\\x\\b.nd2']
    with pytest.raises(FileNotFoundError, match='b.nd2'):
        relocate(experiment, tmp_path)
    experiment.source = {'type': 'folder', 'root': '/old', 'folders': {
        'p': 'p', 'q': 'D:\\y\\q'}}
    relocate(experiment, tmp_path)
    assert experiment.source == {
        'type': 'folder', 'root': str(tmp_path),
        'folders': {'p': 'p', 'q': str(tmp_path / 'q')}}
