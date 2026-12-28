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
"""Tracking of cells by overlap, for use instead of that by BABY"""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from .log import protocol


def relabel(trap, labels, mothers=None):
    """Change the labels of all cells in some frames

    A cell is then selected if most of its outlines were selected before.

    Args:
        trap: The `Trap` to change.
        labels: Dict by frame of dicts from old to new label.
        mothers: Mothers of the new labels. Those of labels only in other
            frames are kept.
    """
    fixed = {label for frame, cells in trap.cells.items()
             if frame not in labels for label in cells}
    new = max([label for found in labels.values()
               for label in found.values()]
              + [label for frame, cells in trap.original.items()
                 if frame not in labels for label in cells]
              + [*fixed, 0]) + 1
    votes = {}
    # Cells that were removed also need a label that is not in use
    removed = {}
    for frame, mapping in labels.items():
        for label in trap.cells.get(frame, {}):
            votes.setdefault(mapping[label], []).append(
                label in trap.selected)
        for label in trap.original.get(frame, {}):
            if label not in mapping and label not in removed:
                removed[label] = new
                new += 1
    selected = trap.selected & fixed
    for label, chosen in votes.items():
        if label not in fixed and 2 * sum(chosen) > len(chosen):
            selected.add(label)
    for frame, mapping in labels.items():
        for frames in (trap.cells, trap.original):
            if frame in frames:
                frames[frame] = {mapping.get(label, removed.get(label)): cell
                                 for label, cell in frames[frame].items()}
        if frame in trap.bud_probs:
            probs = trap.bud_probs[frame]
            trap.bud_probs[frame] = probs._replace(labels=np.array(
                [mapping.get(int(label), 0) for label in probs.labels],
                dtype=int))
    present = set(trap.labels)
    lineage = {daughter: mother for daughter, mother in trap.mothers.items()
               if {daughter, mother} <= fixed}
    lineage.update(mothers or {})
    trap.mothers = {daughter: mother for daughter, mother in lineage.items()
                    if {daughter, mother} <= present}
    trap.selected = selected


def track_overlap(cells, shape, threshold=0.5):
    """Match cells to those of the previous frame that overlap the most

    Args:
        cells: List of dicts of `Cell` by label, for each frame.
        shape: Shape of the trap image.
        threshold: Minimum intersection over union.

    Returns:
        A list, for each frame, of dicts from old to new label.
    """
    mappings, previous, n = [], {}, 0
    for found in cells:
        masks = {label: cell.mask(shape) for label, cell in found.items()}
        old = [(new, mask) for new, mask in previous.items()]
        overlap = np.array([[(a & b).sum() / max((a | b).sum(), 1)
                             for a in masks.values()] for _, b in old]
                           ).reshape(len(old), len(masks))
        new = [0] * len(masks)
        for _ in range(len(masks) if old else 0):
            # The first by column, as in Matlab
            column, row = np.unravel_index(overlap.T.argmax(),
                                           overlap.T.shape)
            if overlap[row, column] <= threshold:
                break
            new[column] = old[row][0]
            overlap[row] = overlap[:, column] = 0
        for i, label in enumerate(new):
            if not label:
                n += 1
                new[i] = n
        mappings.append(dict(zip(found, new)))
        previous = dict(zip(new, masks.values()))
    return mappings


def track_divisions(cells, shape, keep_first=True, look_back=4):
    """Match by overlap, recognising both division and cells that merge

    When two cells match the same earlier cell, that nearest the top of the
    image is the mother. If a mother and daughter are then segmented as one
    cell, the daughter regains its label if they separate again.

    Args:
        cells: List of dicts of `Cell` by label, for each frame.
        shape: Shape of the trap image.
        keep_first: Whether to keep the labels in the first frame.
        look_back: Number of previous frames in which to look for a match.

    Returns:
        A list, for each frame, of dicts from old to new label, and a dict of
        mothers.
    """
    mappings, mothers, merged = [], {}, {}
    history = deque(maxlen=look_back)  # (labels, areas, image of indices)
    n = 0
    for t, found in enumerate(cells):
        masks = [cell.mask(shape) for cell in found.values()]
        areas = np.array([mask.sum() for mask in masks])
        if t == 0 and keep_first:
            new = list(found)
            n = max(new, default=0)
        else:
            rows = [cell.centre[0] for cell in found.values()]
            new = [0] * len(masks)
            for labels, old_areas, image in reversed(history):
                for i, mask in enumerate(masks):
                    if new[i] == 0:
                        new[i] = _best_match(mask, areas[i], labels,
                                             old_areas, image, mothers,
                                             merged)
                claims = Counter(abs(label) for label in new if label)
                for label in sorted(claims):
                    if claims[label] != 2:
                        continue
                    same = [i for i, k in enumerate(new) if abs(k) == label]
                    first = min(same, key=lambda i: rows[i])
                    daughter = merged.pop(label, None)
                    if daughter is None:
                        n += 1
                        daughter = n
                    for i in same:
                        new[i] = label if i == first else daughter
                    mothers[daughter] = label
                new = [max(label, 0) for label in new]
            for i, label in enumerate(new):
                # Repeats are only left if there was no earlier frame in which
                # to resolve them. Matlab kept these.
                if not label or label in new[:i]:
                    n += 1
                    new[i] = n
        mappings.append(dict(zip(found, new)))
        image = np.full(shape, -1)
        for i, mask in enumerate(masks):
            image[mask] = i
        history.append((new, areas, image))
    return mappings, mothers


def _best_match(mask, area, labels, areas, image, mothers, merged):
    """Label of the matching cell, negative if uncertain, or 0 if none"""
    pixels = image[mask]
    found, counts = np.unique(pixels[pixels >= 0], return_counts=True)
    if not len(found):
        return 0
    overlap = counts / (area + areas[found] - counts)
    order = np.argsort(-overlap, kind='stable')
    if len(order) > 1 and overlap[order[1]] > 0.1:
        pair = [labels[found[i]] for i in order[:2]]
        for daughter, mother in (pair, pair[::-1]):
            if mothers.get(daughter) == mother:
                merged[mother] = daughter
                return mother
    label, best = labels[found[order[0]]], overlap[order[0]]
    return label if best > 0.5 else -label if best > 0.1 else 0


def retrack(experiment, method, indices=None, frames=None, traps=None,
            reader=None, **options):
    """Track again without segmenting, yielding after each trap

    Args:
        experiment: The `Experiment`.
        method: One of 'overlap', 'divisions' or 'mother machine'.
        indices: Indices of positions; by default, all of them.
        frames: Indices of frames, of which only those that have been
            segmented are used; by default, all that are to be processed.
        traps: Indices of traps; by default, all of them.
        reader: From :py:func:`open_images`. Only needed for a threshold on
            phase intensity.
        options: For :py:func:`track_overlap`, :py:func:`track_divisions` or
            :py:func:`track_mother_machine`.
    """
    from ..images import ImageCache
    from .mm_retrack import mean_intensities, track_mother_machine

    options = dict(options)
    channel = options.pop('phase_channel', None)
    with protocol(experiment, 'tracking cells', method=method,
                  **options) as log:
        for index in (range(len(experiment.positions)) if indices is None
                      else indices):
            position = experiment.load_position(experiment.positions[index])
            log.position(index, position.name)
            shape = (position.trap_shape if position.has_traps
                     else position.image_shape)
            chosen = [int(frame) for frame in (
                position.to_process if frames is None else frames)
                if frame < position.n_frames and position.processed[frame]]
            for i, trap in enumerate(position.traps):
                if traps is not None and i not in traps:
                    continue
                cells = [trap.cells.get(frame, {}) for frame in chosen]
                others = [label for found in (trap.cells, trap.original)
                          for frame, kept in found.items()
                          if frame not in chosen for label in kept]
                start = max(others, default=0)
                mothers = {}
                if not chosen:
                    pass
                elif method == 'overlap':
                    mappings = track_overlap(cells, shape, **options)
                elif method == 'divisions':
                    mappings, mothers = track_divisions(cells, shape,
                                                        **options)
                elif method == 'mother machine':
                    extra = {}
                    if options.get('phase_threshold') is not None:
                        images = ImageCache(experiment, reader)
                        extra['intensities'] = [
                            mean_intensities(found, images.frame(
                                position, channel, frame)[i])
                            for frame, found in zip(chosen, cells)]
                    mappings, mothers = track_mother_machine(
                        cells, shape, first_label=start + 1,
                        pixel_size=experiment.pixel_size, **extra, **options)
                else:
                    raise ValueError(method)
                if chosen:
                    if method != 'mother machine' and start:
                        mappings, mothers = _shift(
                            mappings, mothers, start,
                            cells[0] if method == 'divisions' and
                            options.get('keep_first', True) else ())
                    relabel(trap, dict(zip(chosen, mappings)), mothers)
                yield index
            experiment.save_position(position)
            experiment.tracked[index] = True
            experiment.save()


def _shift(mappings, mothers, start, keep):
    """Avoid the labels used in other frames, except for those to keep"""
    def shift(label):
        return label if label in keep else label + start

    return ([{old: shift(new) for old, new in mapping.items()}
             for mapping in mappings],
            {shift(a): shift(b) for a, b in mothers.items()})
