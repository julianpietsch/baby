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
"""Selection of cells, their mothers and the timing of births"""
import numpy as np

from baby.errors import BadParam

from ..model.edits import select_lineages
from .log import protocol


def assign_mothers(trap, min_frames=3):
    """Choose a mother for each bud, from the probabilities kept for frames

    This replaces all mothers in the trap.

    Args:
        trap: A `Trap`.
        min_frames: Number of frames for which cells must be present.
    """
    trap.mothers.clear()
    counts = {}
    for cells in trap.cells.values():
        for label in cells:
            counts[label] = counts.get(label, 0) + 1
    labels = sorted(label for label, n in counts.items() if n >= min_frames)
    if not labels:
        return
    rows = {label: i for i, label in enumerate(labels)}
    total = np.zeros((len(labels),) * 2)
    is_mother, is_bud = np.zeros((2, len(labels)))
    for _, probs in sorted(trap.bud_probs.items()):
        found = [(i, rows[label]) for i, label
                 in enumerate(probs.labels.tolist()) if label in rows]
        if not found:
            continue
        source, target = np.transpose(found)
        p = probs.p[np.ix_(source, source)]
        is_mother[target] = np.maximum(is_mother[target], p.sum(axis=1))
        is_bud[target] = np.maximum(is_bud[target], p.max(axis=0))
        # Cells that already have buds are unlikely to be one
        total[np.ix_(target, target)] += p * (1 - is_mother[target])
    for i in np.flatnonzero(is_bud > 0.5):
        trap.mothers[labels[i]] = labels[total[:, i].argmax()]


def current_daughters(trap, mother, frames):
    """The most recent daughter in each frame, and when each was born

    If there are several new daughters in a frame, then the others are born
    in the next frames. Nothing happens in frames without the mother.

    Args:
        trap: A `Trap`.
        mother: Label of the mother.
        frames: Frame indices, in ascending order.

    Returns:
        A tuple of the label of the current daughter by frame, whether or not
        it is present in that frame, and a list of the frames with births.
    """
    waiting = sorted(d for d, m in trap.mothers.items() if m == mother)
    current, births, latest = {}, [], None
    for frame in frames:
        cells = trap.cells.get(int(frame), {})
        if mother not in cells:
            continue
        new = next((label for label in waiting if label in cells), None)
        if new is not None:
            waiting.remove(new)
            births.append(int(frame))
            latest = new
        if latest is not None:
            current[int(frame)] = latest
    return current, births


def select_by_presence(trap, frames, fraction=0.8, duration=5, by=None,
                       after=None, max_cells=np.inf, daughters=False):
    """Replace the selection with cells that are present for long enough

    Args:
        trap: A `Trap`.
        frames: Indices of all processed frames.
        fraction: Minimum fraction of frames for which cells are present.
        duration: Alternative minimum number of frames.
        by: Cells must be present in or before this frame.
        after: Cells must be present in or after this frame.
        max_cells: Maximum number of cells, not including daughters.
        daughters: Also select the daughters of these cells.

    Returns:
        Number of cells selected, not including daughters.
    """
    seen = {}
    for frame in frames:
        for label in trap.cells.get(int(frame), ()):
            seen.setdefault(label, []).append(frame)
    chosen = [label for label, found in sorted(seen.items())
              if (len(found) >= min(fraction * len(frames), duration)
                  and (by is None or found[0] <= by)
                  and (after is None or found[-1] >= after))]
    if len(chosen) > max_cells:
        chosen = chosen[:int(max_cells)]
    trap.selected = set(chosen)
    if daughters:
        trap.selected.update(d for d, m in trap.mothers.items()
                             if m in chosen)
    return len(chosen)


def select_cells(experiment, indices, how='presence', **options):
    """Select cells in many positions, yielding after each

    Args:
        experiment: The `Experiment`.
        indices: Indices of the positions.
        how: One of 'presence', 'lineages' (any cell with a mother or
            daughter), 'all' or 'none'.
        options: See :py:func:`select_by_presence`. The maximum number of
            cells is for all positions together.
    """
    if how not in ('presence', 'lineages', 'all', 'none'):
        raise BadParam('Unknown way to select cells: {}'.format(how))
    left = options.pop('max_cells', None)
    left = np.inf if left is None else left
    experiment.selection = dict(options, how=how, **(
        {'max_cells': left} if np.isfinite(left) else {}))
    with protocol(experiment, 'autoselecting cells',
                  **experiment.selection) as log:
        for i in indices:
            position = experiment.load_position(experiment.positions[i])
            log.position(i, position.name)
            for trap in position.traps:
                if how == 'presence':
                    left -= select_by_presence(
                        trap, position.frames, max_cells=left, **options)
                elif how == 'lineages':
                    select_lineages(trap)
                else:
                    trap.selected = set(trap.labels if how == 'all' else ())
            experiment.save_position(position)
            yield i
        experiment.save()
