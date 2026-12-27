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
"""Changes made to the cells of a trap during curation

Each function changes the given `Trap`. Outlines are saved to `Trap.original`
before a frame is first changed. After changing tracks, information on lineages
and selection is dropped for any cell that no longer exists.
"""
import time
from calendar import timegm
from dataclasses import replace

import numpy as np

from .outlines import (from_points, move_nearest_knot, radii_at, rasterise,
                       resample)
from .position import Cell


class EditError(ValueError):
    """An edit is not possible, with an explanation for the user"""


def _now():
    return float(timegm(time.localtime()))


def _change(trap, frame):
    """Get cells ready for changing in this frame"""
    cells = trap.cells.setdefault(frame, {})
    trap.original.setdefault(frame, dict(cells))
    trap.modified[frame] = _now()
    return cells


def _prune(trap):
    """Drop frames, lineages and selections that no longer have cells"""
    for frame in [f for f, cells in trap.cells.items() if not cells]:
        del trap.cells[frame]
    labels = set(trap.labels)
    trap.selected &= labels
    trap.mothers = {daughter: mother for daughter, mother
                    in trap.mothers.items() if {daughter, mother} <= labels}


def new_label(trap):
    """A label not yet used, including by any cells since removed"""
    return 1 + max((label for frames in (trap.cells, trap.original)
                    for cells in frames.values() for label in cells),
                   default=0)


# Outlines

def set_outline(trap, frame, label, centre, radii, angles, shape,
                cartesian=False, autogen=False):
    """Change or add an outline

    Raises:
        ValueError: if the knots are not valid, in which case nothing changes.
    """
    centre, radii, angles = (np.array(values, dtype=float)
                             for values in (centre, radii, angles))
    rasterise(centre, radii, angles, shape, cartesian)
    old = trap.cell(frame, label)
    _change(trap, frame)[label] = Cell(
        centre, radii, angles, cartesian, autogen=autogen, modified=_now(),
        focus=np.nan if old is None else old.focus)


def _require(trap, frame, label, knots=True):
    cell = trap.cell(frame, label)
    if cell is None:
        raise EditError('The active cell has no outline at this time point.')
    if knots and not len(cell.radii):
        raise EditError('This outline cannot be edited as it has no knots. '
                        'Remove it, then add a new one.')
    return cell


def morph(trap, frame, label, point, shape, cartesian=False):
    """Move the outline at the nearest knot to pass through a point"""
    cell = _require(trap, frame, label)
    set_outline(trap, frame, label, cell.centre,
                move_nearest_knot(point, cell.centre, cell.radii, cell.angles),
                cell.angles, shape, cartesian)


def set_knots(trap, frame, label, n, shape, cartesian=False):
    """Change the number of knots"""
    cell = _require(trap, frame, label)
    radii, angles = resample(n, cell.mask(shape), cell.radii, cell.angles,
                             cell.cartesian)
    set_outline(trap, frame, label, cell.centre, radii, angles, shape,
                cartesian)


def _paste(trap, frame, label, cell):
    old = trap.cell(frame, label)
    _change(trap, frame)[label] = replace(
        cell, autogen=False, modified=_now(),
        focus=cell.focus if old is None else old.focus)


def copy_outline(trap, source, frame, label):
    """Copy the outline of a cell from another frame"""
    cell = trap.cell(source, label)
    if cell is None:
        raise EditError('The active cell has no outline to copy.')
    _paste(trap, frame, label, replace(cell, focus=np.nan))


def reset_outline(trap, frame, label):
    """Restore an outline to how it was before any edits"""
    cell = trap.original.get(frame, {}).get(label)
    if cell is None:
        raise EditError('No original outline is available for the active '
                        'cell at this time point.')
    _paste(trap, frame, label, cell)


def remove_outline(trap, frame, label):
    if trap.cell(frame, label) is not None:
        del _change(trap, frame)[label]
        _prune(trap)


def remove_cell(trap, label):
    """Remove the outlines of a cell in all frames"""
    for frame in [f for f, cells in trap.cells.items() if label in cells]:
        del _change(trap, frame)[label]
    _prune(trap)


# Adding outlines

ADD_MODES = ('autogen', 'bud', 'rod')


def _circle(radius, n=6):
    # As in Matlab, the first knot is on the column axis
    return (np.full(n, float(radius)),
            (np.pi / 2 - np.arange(n) * 2 * np.pi / n) % (2 * np.pi))


def add_outline(trap, frame, label, point, shape, mode='autogen',
                cartesian=False, frames=None):
    """Add an outline centred on a point, for a new or existing cell

    Args:
        trap: The `Trap` to change.
        frame: Index of the frame.
        label: Label of the cell.
        point: (row, column) for the centre.
        shape: Shape of the trap image.
        mode: 'bud' for a small circle, 'rod' for an upright rod or 'autogen'
            to interpolate from other outlines of the cell, including for all
            frames in between. Without others, this gives a larger circle.
        cartesian: Whether to use a cartesian spline.
        frames: The frames available for interpolation. By default, all.

    Returns:
        False if there was already an outline, which is only replaced if it
        and the new one are both automatically generated.
    """
    old = trap.cell(frame, label)
    if old is not None and not (mode == 'autogen' and old.autogen):
        return False
    centre = np.floor(np.asarray(point, dtype=float) + 0.5)
    if mode == 'autogen':
        manual = [f for f, cells in sorted(trap.cells.items())
                  if label in cells and not cells[label].autogen
                  and len(cells[label].radii)]
        if manual:
            for f, *outline in _interpolate(trap, frame, label, centre, shape,
                                            manual):
                if frames is None or f in frames:
                    set_outline(trap, f, label, *outline, shape, cartesian,
                                autogen=True)
            return True
        radii, angles = _circle(8)
    elif mode == 'bud':
        radii, angles = _circle(4)
    else:
        radii, angles = from_points(
            [(0, -3), (6, -3), (9, 0), (6, 3), (0, 3), (-6, 3), (-9, 0),
             (-6, -3)], (0, 0))
    set_outline(trap, frame, label, centre, radii, angles, shape, cartesian)
    return True


def volume(area):
    return 4 / 3 * np.pi * np.sqrt(area / np.pi)**3


def _growth(trap, label, frames, shape):
    """Volume in the first frame, and the average change to the next frames"""
    step = 1 if frames[-1] >= frames[0] else -1
    volumes = np.array([
        volume(trap.cells[f][label].area(shape)) if f in frames else np.nan
        for f in range(frames[0], frames[-1] + step, step)])
    changes = np.diff(volumes)[:15]
    weights = np.exp(-np.arange(len(changes)) / 5)
    valid = np.isfinite(changes)
    if not valid.any():
        return volumes[0], np.nan
    return volumes[0], np.average(changes[valid], weights=weights[valid])


def _interpolate(trap, frame, label, centre, shape, manual):
    """Outlines from the last manual one before the frame to the next after

    If there is none on one side, uses the size expected at `frame` from the
    recent rate of growth, centred on the given point.

    Yields:
        Tuples of (frame, centre, radii, angles).
    """
    before = [f for f in manual if f < frame]
    after = [f for f in manual if f > frame]

    def get(f):
        cell = trap.cells[f][label]
        return f, np.asarray(cell.centre, float), cell.radii, cell.angles

    if before and after:
        left, right = get(before[-1]), get(after[0])
        frames = range(left[0] + 1, right[0])
    elif after:
        right = get(after[0])
        size, growth = _growth(trap, label, after, shape)
        radius = 2.
        if growth > 0:
            expected = max(size - (right[0] - frame) * growth, 10)
            radius = max(np.cbrt(expected / size) * right[2].mean(), 0.7)
        left = (frame, centre) + _circle(radius, 4)
        frames = range(frame, right[0])
    else:
        left = get(before[-1])
        # In reverse, so growth is negative
        size, growth = _growth(trap, label, before[::-1], shape)
        ratio = 1.
        if growth < 0:
            expected = size - (frame - left[0]) * growth
            ratio = min(np.cbrt(expected / size), 2)
        right = frame, centre, left[2] * ratio, left[3]
        frames = range(left[0] + 1, frame + 1)

    start, left_centre, left_radii, angles = left
    end, right_centre, right_radii, right_angles = right
    right_radii = radii_at(angles, right_radii, right_angles)
    for f in frames:
        x = (f - start) / (end - start)
        yield (f, left_centre + x * (right_centre - left_centre),
               np.cbrt(left_radii**3 + x * (right_radii**3 - left_radii**3)),
               angles)


# Tracks

def _relabel(trap, frame, mapping):
    """Change labels from the given frame onwards

    A daughter takes on the new label of its mother if it first appears after
    the change. If all of a track changes label, then so do its mother and
    selection, unless they would replace those of an earlier cell.
    """
    first = {}
    for f in sorted(trap.cells):
        for label in trap.cells[f]:
            first.setdefault(label, f)
    earlier = {label for label, f in first.items() if f < frame}

    for frames in (trap.cells, trap.original):
        for f in frames:
            if f >= frame:
                frames[f] = {mapping.get(label, label): cell
                             for label, cell in frames[f].items()}
    for f, probs in trap.bud_probs.items():
        if f >= frame:
            trap.bud_probs[f] = probs._replace(labels=np.array(
                [mapping.get(int(label), int(label))
                 for label in probs.labels], dtype=int))

    def moved(label):
        """New label of a cell, or None if another has taken its place"""
        if label in earlier or label not in mapping:
            return label
        return None if mapping[label] in earlier else mapping[label]

    mothers = {}
    for daughter, mother in trap.mothers.items():
        if first.get(daughter, -1) >= frame:
            mother = mapping.get(mother, mother)
        daughter = moved(daughter)
        if daughter is not None and daughter != mother:
            mothers[daughter] = mother
    trap.mothers = mothers
    trap.selected = {moved(label) for label in trap.selected} - {None}
    _prune(trap)


def break_track(trap, frame, label):
    """Give a cell a new label from this frame onwards, and return it"""
    new = new_label(trap)
    _relabel(trap, frame, {label: new})
    return new


def join_tracks(trap, frame, label, other):
    """From this frame onwards, continue the track of `label` with `other`

    If `label` was already in any of these frames, it is given a new label.
    """
    if label == other:
        return
    mapping = {other: label}
    if any(label in cells for f, cells in trap.cells.items() if f >= frame):
        mapping[label] = new_label(trap)
    _relabel(trap, frame, mapping)


# Lineages, selection and focus

def set_mother(trap, daughter, mother):
    """Assign a mother, or None to have no mother"""
    if mother is None:
        trap.mothers.pop(daughter, None)
        return
    if daughter in ancestors(trap, mother):
        raise EditError('A cell cannot be the daughter of itself or of its '
                        'own descendants.')
    trap.mothers[daughter] = mother


def ancestors(trap, label):
    """The cell and its mother, grandmother, etc."""
    found = []
    while label is not None and label not in found:
        found.append(label)
        label = trap.mothers.get(label)
    return found


def descendants(trap, label):
    """The cell and all of its daughters, granddaughters, etc."""
    found, last = {label}, None
    while found != last:
        last = found
        found = found | {d for d, m in trap.mothers.items() if m in found}
    return found


def select_lineages(trap):
    """Select only those cells that have a mother or daughter"""
    trap.selected = set(trap.mothers) | set(trap.mothers.values())


def set_focus(trap, frame, label, focus):
    """Record the z section in which a cell is in focus"""
    trap.cells[frame][label] = replace(
        _require(trap, frame, label, knots=False), focus=float(focus))
