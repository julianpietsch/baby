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
"""Tests for curation of cells, tracks and lineages, independent of Qt"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('h5py')

from baby.gui.model import BudProbs, Cell, Trap, edits
from baby.gui.model.edits import EditError
from baby.gui.model.outlines import (bounding_rectangle, from_points,
                                     move_nearest_knot, resample,
                                     rotate_and_scale, stretch, to_points)
from baby.gui.model.tracks import Tracks

DATA = Path(__file__).parent / 'gui-data'
SHAPE = 61, 61
ANGLES = np.arange(8) * np.pi / 4


def circle(row=30., col=30., radius=8., **kwargs):
    return Cell(np.array([row, col]), np.full(8, radius), ANGLES, **kwargs)


def make_trap(tracks, mothers=(), **kwargs):
    """Trap with a circle for each label in the frames given"""
    trap = Trap(mothers=dict(mothers), **kwargs)
    for label, frames in tracks.items():
        for frame in frames:
            trap.cells.setdefault(frame, {})[label] = circle(
                10. * label, 30., 4 + .1 * frame)
    return trap


def frames_of(trap, label):
    return [f for f, cells in sorted(trap.cells.items()) if label in cells]


# Manipulation of knots

def test_points_round_trip():
    centre, radii, angles = (3., 4.), [2., 3., 4.], [.1, 2., 5.]
    points = to_points(centre, radii, angles)
    assert np.allclose(points[0], [3 + 2 * np.cos(.1), 4 + 2 * np.sin(.1)])
    for got, expected in zip(from_points(points, centre), (radii, angles)):
        assert np.allclose(got, expected)


@pytest.mark.parametrize('angle,knot', [(-.1, 0), (.1, 0), (6.2, 0),
                                        (np.pi - .3, 4), (-1.5, 6)])
def test_move_nearest_knot(angle, knot):
    # BABY gives angles from -pi to pi, which Matlab does not allow for
    for angles in (ANGLES, (ANGLES + np.pi) % (2 * np.pi) - np.pi):
        point = 5 + 12 * np.array([np.cos(angle), np.sin(angle)])
        radii = move_nearest_knot(point, (5, 5), np.full(8, 8.), angles)
        expected = np.full(8, 8.)
        expected[knot] = 12
        assert np.allclose(radii, expected)


@pytest.mark.parametrize('n', [4, 6, 8, 10, 12, 16])
@pytest.mark.parametrize('cartesian', [False, True])
def test_resample(n, cartesian):
    t = np.arange(16) * np.pi / 8
    tilt = np.deg2rad(30)
    ellipse = np.stack([16 * np.cos(t), 8 * np.sin(t)], axis=1) @ np.array(
        [[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]])
    radii, angles = from_points(ellipse, (0, 0))
    cell = Cell(np.array([30., 30.]), radii, angles, cartesian)
    radii, angles = resample(n, cell.mask(SHAPE), radii, angles, cartesian)
    assert len(radii) == len(angles) == n
    assert ((angles >= 0) & (angles < 2 * np.pi)).all()
    # Starts from the long axis and stays on the ellipse
    assert abs(np.sin(angles[0] - tilt)) < .05
    assert abs(radii[0] - 16) < .2
    expected = 1 / np.hypot(np.cos(angles - tilt) / 16,
                            np.sin(angles - tilt) / 8)
    assert np.abs(radii - expected).max() < .35
    # Knots are evenly spaced once the ellipse is made into a circle
    even = np.unwrap(np.arctan2(np.sin(angles - tilt) / 8,
                                np.cos(angles - tilt) / 16))
    assert np.allclose(np.abs(np.diff(even)), 2 * np.pi / n, atol=.07)


def test_rectangle():
    points = np.array([(0, -10), (3, 0), (0, 10), (-3, 0)]) + 20.
    corners, handle = bounding_rectangle(points)
    assert np.allclose(np.sort(np.unique(corners[:, 0].round(6))),
                       [15.5, 24.5])
    assert np.allclose(np.sort(np.unique(corners[:, 1].round(6))), [5, 35])
    assert np.allclose(handle, [20 + 3.5 * 3, 20])

    i = 0
    opposite = corners[2]
    to = opposite + 2 * (corners[0] - opposite)
    move = stretch(points, corners, i, to)
    assert np.allclose(move(corners)[0], to)
    assert np.allclose(move(corners)[2], opposite)
    assert np.allclose(np.ptp(move(points), axis=0), [12, 40])

    # A quarter turn at twice the distance
    move = rotate_and_scale(points, handle, np.array([20, 20 + 21.]))
    assert np.allclose(move(handle), [20, 41])
    assert np.allclose(np.ptp(move(points), axis=0), [40, 12])
    assert np.allclose(move(points).mean(axis=0), 20)


# Outlines

def test_edits_keep_original():
    trap = make_trap({1: [0, 1], 2: [1]})
    before = trap.cells[1][1]
    edits.morph(trap, 1, 1, (10, 44), SHAPE)
    after = trap.cells[1][1]
    assert after.radii.tolist() == [4.1, 4.1, 14] + [4.1] * 5
    assert after.modified == pytest.approx(trap.modified[1], abs=5)
    assert trap.original[1] == {1: before, 2: trap.cells[1][2]}
    assert 0 not in trap.original and 0 not in trap.modified

    edits.set_knots(trap, 1, 1, 6, SHAPE)
    edits.remove_outline(trap, 1, 1)
    assert trap.original[1][1] is before
    edits.reset_outline(trap, 1, 1)
    assert (trap.cells[1][1].radii == before.radii).all()
    with pytest.raises(EditError):
        edits.reset_outline(trap, 0, 1)
    with pytest.raises(EditError):
        edits.morph(trap, 0, 2, (1, 1), SHAPE)


def test_new_frame_has_empty_original():
    trap = make_trap({1: [0]})
    assert edits.add_outline(trap, 3, 2, (9.6, 20.2), SHAPE, 'bud')
    assert trap.original == {3: {}}
    assert trap.cells[3][2].centre.tolist() == [10, 20]
    edits.remove_outline(trap, 3, 2)
    assert 3 not in trap.cells and trap.original == {3: {}}


def test_invalid_outline_changes_nothing():
    trap = make_trap({1: [0]})
    cell = trap.cells[0][1]
    with pytest.raises(ValueError):
        edits.set_outline(trap, 0, 1, (3, 3), [1, np.nan, 2], [0, 1, 2],
                          SHAPE)
    assert trap.cells[0][1] is cell and not trap.original


def test_copy_outline():
    trap = make_trap({1: [0, 1]})
    trap.cells[0][1] = circle(5, 6, focus=1., autogen=True)
    edits.copy_outline(trap, 0, 1, 1)
    edits.copy_outline(trap, 0, 2, 1)
    for frame in (1, 2):
        cell = trap.cells[frame][1]
        assert tuple(cell.centre) == (5, 6) and not cell.autogen
        assert np.isnan(cell.focus)
    with pytest.raises(EditError):
        edits.copy_outline(trap, 5, 1, 1)
    # Works too for outlines that do not have knots
    trap.cells[0][1] = Cell(np.array([5., 5.]), pixels=np.array([5, 6]))
    edits.copy_outline(trap, 0, 1, 1)
    assert trap.cells[1][1].pixels.tolist() == [5, 6]
    with pytest.raises(EditError):
        edits.morph(trap, 0, 1, (1, 1), SHAPE)


def test_add_modes():
    trap = Trap()
    assert edits.add_outline(trap, 0, 1, (30, 30), SHAPE)
    assert trap.cells[0][1].radii.tolist() == [8] * 6
    assert not trap.cells[0][1].autogen
    for mode in edits.ADD_MODES:  # does not replace a manual outline
        assert not edits.add_outline(trap, 0, 1, (3, 3), SHAPE, mode)
    edits.add_outline(trap, 0, 2, (30, 30), SHAPE, 'rod', cartesian=True)
    rows, cols = np.nonzero(trap.cells[0][2].mask(SHAPE))
    assert (np.ptp(rows), np.ptp(cols)) == (18, 6)
    edits.add_outline(trap, 0, 3, (20, 20), SHAPE, 'bud')
    assert trap.cells[0][3].radii.tolist() == [4] * 6


def to_baby(centre, radii, angles):
    """Convert from Matlab conventions"""
    n = int(np.isfinite(radii).sum())
    return np.array(centre)[::-1] - 1, radii[:n], np.pi / 2 - angles[:n]


def test_interpolation_matches_matlab():
    """Reference data are from `runAutoGen` in `EditTracking.m`"""
    data = np.load(DATA / 'matlab-interpolation.npz')
    templates, results = data['templates'], data['results']
    scenarios = np.unique(results[:, 0])
    assert len(scenarios) > 20
    for scenario in scenarios:
        trap = Trap()
        for row in templates[templates[:, 0] == scenario]:
            trap.cells[int(row[1])] = {
                1: Cell(*to_baby(row[2:4], row[5:13], row[13:21]))}
        original = dict(trap.cells)
        expected = results[results[:, 0] == scenario]
        assert edits.add_outline(trap, int(expected[0, 1]), 1,
                                 expected[0, 3:1:-1] - 1, SHAPE)
        assert set(trap.cells) == set(original) | set(expected[:, 4])
        for frame, cells in original.items():
            assert trap.cells[frame] is cells
        for row in expected:
            cell = trap.cells[int(row[4])][1]
            assert cell.autogen
            centre, radii, angles = to_baby(row[5:7], row[8:16], row[16:24])
            order = [np.argsort((a + 1e-6) % (2 * np.pi))
                     for a in (cell.angles, angles)]
            assert np.allclose(cell.centre, centre)
            assert np.allclose(cell.radii[order[0]], radii[order[1]],
                               atol=1e-6)
            assert np.allclose(np.exp(1j * cell.angles[order[0]]),
                               np.exp(1j * angles[order[1]]))


def test_interpolation_can_be_repeated():
    trap = make_trap({1: [0, 4]})
    edits.add_outline(trap, 2, 1, (3, 3), SHAPE)
    assert frames_of(trap, 1) == [0, 1, 2, 3, 4]
    assert [trap.cells[f][1].autogen for f in range(5)] == [
        False, True, True, True, False]
    # An edited outline is then used as a template
    edits.morph(trap, 2, 1, (10, 50), SHAPE)
    assert not trap.cells[2][1].autogen
    assert edits.add_outline(trap, 1, 1, (3, 3), SHAPE)
    assert trap.cells[1][1].radii[2] > 12
    edits.add_outline(trap, 7, 1, (12, 12), SHAPE, frames={0, 2, 4, 5, 7})
    assert frames_of(trap, 1) == [0, 1, 2, 3, 4, 5, 7]


# Tracks and lineages

def test_break_track():
    trap = make_trap({1: range(6), 2: range(1, 6), 3: range(4, 6)},
                     {2: 1, 3: 1}, selected={1})
    trap.bud_probs = {4: BudProbs(np.array([1, 2, 3]), np.zeros((3, 3)))}
    edits.morph(trap, 5, 1, (10, 50), SHAPE)
    assert edits.break_track(trap, 3, 1) == 4
    assert frames_of(trap, 1) == [0, 1, 2]
    assert frames_of(trap, 4) == [3, 4, 5]
    assert set(trap.original[5]) == {2, 3, 4}
    assert trap.bud_probs[4].labels.tolist() == [4, 2, 3]
    # Only the daughter born afterwards gets a new mother
    assert trap.mothers == {2: 1, 3: 4}
    assert trap.selected == {1}
    # Outlines are not themselves changed
    assert 4 not in trap.modified


def test_join_tracks():
    trap = make_trap({1: range(6), 2: range(3, 6), 3: range(4, 6),
                      4: range(5, 6)}, {3: 1, 4: 2})
    before = trap.cells[4][2]
    edits.join_tracks(trap, 3, 1, 2)
    assert frames_of(trap, 1) == list(range(6))
    assert trap.cells[4][1] is before
    assert frames_of(trap, 2) == [] and frames_of(trap, 5) == [3, 4, 5]
    assert trap.mothers == {3: 5, 4: 1}
    edits.join_tracks(trap, 3, 1, 1)
    assert frames_of(trap, 1) == list(range(6))


def test_join_undoes_break():
    trap = make_trap({1: range(6), 2: range(1, 6), 3: range(4, 6)},
                     {2: 1, 3: 1}, selected={1, 3})
    cells = {f: dict(c) for f, c in trap.cells.items()}
    mothers = dict(trap.mothers)
    new = edits.break_track(trap, 3, 1)
    edits.join_tracks(trap, 3, 1, new)
    assert trap.cells == cells and trap.mothers == mothers
    assert trap.selected == {1, 3}


def test_join_keeps_mother_of_continued_track():
    """A bud given a new label by mistake"""
    trap = make_trap({1: range(6), 2: range(1, 3), 3: range(3, 6)},
                     {2: 1, 3: 1}, selected={2})
    edits.join_tracks(trap, 3, 2, 3)
    assert frames_of(trap, 2) == [1, 2, 3, 4, 5]
    assert trap.mothers == {2: 1} and trap.selected == {2}


def test_break_from_first_frame():
    trap = make_trap({1: range(4), 2: range(1, 4)}, {2: 1}, selected={2})
    assert edits.break_track(trap, 1, 2) == 3
    assert trap.mothers == {3: 1} and trap.selected == {3}


def test_remove_cell():
    trap = make_trap({1: range(4), 2: [2, 3], 3: [2]}, {2: 1, 3: 2},
                     selected={2, 3})
    edits.remove_cell(trap, 2)
    assert trap.labels == [1, 3]
    assert trap.mothers == {} and trap.selected == {3}
    assert set(trap.original) == {2, 3}
    assert 2 in trap.original[2]
    # Its label is not used again, so that its outline can still be restored
    assert edits.new_label(trap) == 4


def test_lineages():
    trap = make_trap({i: range(3) for i in range(1, 6)}, {2: 1, 3: 2, 4: 1})
    assert edits.descendants(trap, 1) == {1, 2, 3, 4}
    assert edits.descendants(trap, 2) == {2, 3}
    edits.select_lineages(trap)
    assert trap.selected == {1, 2, 3, 4}
    edits.set_mother(trap, 5, 3)
    assert trap.mothers[5] == 3
    for label in (1, 3, 5):  # itself or a descendant
        with pytest.raises(EditError):
            edits.set_mother(trap, 1, label)
    edits.set_mother(trap, 5, None)
    edits.set_mother(trap, 5, None)
    assert 5 not in trap.mothers


def test_focus():
    trap = make_trap({1: [0]})
    edits.set_focus(trap, 0, 1, 1.5)
    edits.morph(trap, 0, 1, (10, 50), SHAPE)
    assert trap.cells[0][1].focus == 1.5


def test_tracks():
    trap = make_trap({1: range(6), 2: [1, 2, 4], 3: [2, 3, 4, 5], 5: [0],
                      6: [3, 4]}, {2: 1, 3: 1, 6: 3})
    tracks = Tracks(trap, np.arange(6))
    assert tracks.labels == [1, 2, 3, 5, 6]
    assert tracks.segments(2) == [(1, 2), (4, 4)]
    assert tracks.births == [(1, 1, 2), (2, 1, 3), (3, 3, 6)]
    assert tracks.daughters == {
        (1, 1): 2, (2, 1): 3, (3, 1): 3, (4, 1): 3, (5, 1): 3, (3, 3): 6,
        (4, 3): 6}
    assert tracks.order() == [1, 2, 3, 6, 5]
    # Two at once, of which the second has to wait
    trap = make_trap({1: range(3), 2: range(3), 3: range(3)}, {2: 1, 3: 1})
    assert Tracks(trap, range(3)).births == [(0, 1, 2), (1, 1, 3)]
    # By frames as displayed
    assert Tracks(trap, [1, 2]).present.shape == (3, 2)
    assert Tracks(Trap(), range(3)).order() == []


def test_order_with_loop():
    trap = make_trap({1: [0], 2: [0], 3: [0]}, {1: 2, 2: 1})
    assert Tracks(trap, [0]).order() == [1, 2, 3]


@pytest.mark.parametrize('seed', range(8))
def test_random_edits(seed):
    """Any sequence of edits leaves a consistent trap"""
    rng = np.random.default_rng(seed)
    trap = make_trap({1: range(8), 2: range(2, 5), 3: range(4, 8)},
                     {2: 1, 3: 1})
    before = {f: dict(cells) for f, cells in trap.cells.items()}

    def total():
        return sum(map(len, trap.cells.values()))

    for _ in range(60):
        frame = int(rng.integers(8))
        labels = trap.labels or [1]
        a, b = (int(label) for label in rng.choice(labels, 2))
        present = list(trap.cells.get(frame, {}))
        n, action = total(), rng.integers(9)
        try:
            if action == 0 and present:
                edits.break_track(trap, frame, int(rng.choice(present)))
                assert total() == n
            elif action == 1 and present:
                edits.join_tracks(trap, frame, a, int(rng.choice(present)))
                assert total() == n
            elif action == 2:
                edits.add_outline(trap, frame, a, rng.uniform(5, 55, 2),
                                  SHAPE, rng.choice(edits.ADD_MODES))
            elif action == 3:
                edits.remove_outline(trap, frame, a)
            elif action == 4 and rng.random() < .2:
                edits.remove_cell(trap, a)
            elif action == 5:
                edits.set_mother(trap, a, b)
            elif action == 6:
                edits.morph(trap, frame, a, rng.uniform(5, 55, 2), SHAPE)
            elif action == 7:
                edits.set_knots(trap, frame, a,
                                int(rng.choice([4, 6, 8, 10])), SHAPE)
            elif action == 8:
                edits.select_lineages(trap)
        except EditError:
            pass
        labels = set(trap.labels)
        assert all(trap.cells.values()) and trap.selected <= labels
        assert set(trap.mothers) | set(trap.mothers.values()) <= labels
        for label in labels:
            assert len(edits.ancestors(trap, label)) <= len(labels)
            assert edits.ancestors(trap, label)[-1] not in trap.mothers
        for f, cells in trap.original.items():
            assert ({id(c) for c in cells.values()}
                    == {id(c) for c in before.get(f, {}).values()})
        Tracks(trap, range(8)).order()
