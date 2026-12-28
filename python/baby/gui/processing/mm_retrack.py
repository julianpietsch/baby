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
"""Tracking of cells in mother machines

This follows `mmRetrackCells.m` closely, with the same names for the state, so
that they can be compared.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label as label_regions
from skimage.measure import regionprops

WIDTH = 10  # proposals to keep at each step


def _largest_region(mask, image=None):
    regions = regionprops(label_regions(mask, np.ones((3, 3)))[0], image)
    return max(regions, key=lambda r: r.area) if regions else None


def mean_intensities(cells, image):
    """Mean of an image within each cell"""
    found = []
    for cell in cells.values():
        region = _largest_region(cell.mask(image.shape), image.astype(float))
        found.append(np.inf if region is None else region.intensity_mean)
    return found


class Features:
    """Measures of the cells in one frame, with 1-based coordinates"""

    def __init__(self, cells, shape, inverted):
        n = len(cells)
        self.y, self.lb, self.ub = (np.full(n, np.inf) for _ in range(3))
        self.area, self.length = np.zeros(n), np.zeros(n)
        for i, cell in enumerate(cells.values()):
            region = _largest_region(cell.mask(shape))
            if region is None:
                continue
            self.y[i] = region.centroid[0] + 1
            self.area[i] = region.area
            self.length[i] = region.axis_major_length
            # Edges of the bounding box, half a pixel beyond the centres
            self.lb[i], self.ub[i] = region.bbox[0] + .5, region.bbox[2] + .5
        if inverted:
            self.y = -self.y
            self.lb, self.ub = -self.ub, -self.lb

    def debris(self, inverted, min_area, y_range, intensities, threshold):
        """Whether to ignore each cell"""
        low, high = (-self.ub, -self.lb) if inverted else (self.lb, self.ub)
        debris = ((self.area < min_area) | (low > y_range[1])
                  | (high < y_range[0]))
        if threshold is not None:
            debris |= np.asarray(intensities, dtype=float) > threshold
        return debris


def _match(l_state, lengths, grs, tolerance):
    """Best assignment of cells between frames, by beam search

    Args:
        l_state: Lengths of the previous cells, starting from the mother.
        lengths: Lengths of the present cells.
        grs: Expected increase in the log length of each previous cell.
        tolerance: Limits to the ratio of actual to expected length.

    Returns:
        An array with a row for each possible cell. The first two columns are
        the group of each previous and present cell, NaN if none. Cells in the
        same group correspond. The next two are 0 for previous cells that
        disappear and present cells that appear, respectively.
    """
    ltm = np.diff(np.log(tolerance))[0] / 2
    ltb = ltm - np.log(tolerance[1])
    n_s, n_t = len(l_state), len(lengths)
    n = n_s + n_t
    weights = np.full((n, 2), np.inf)
    weights[:n_s, 0], weights[:n_t, 1] = l_state, lengths
    growth = np.full(n, np.inf)
    growth[:n_s] = grs
    expected = weights.copy()
    expected[:, 0] *= np.exp(growth)
    log_expected_ends = n_s - 1, n_t - 1

    def score(proposal, r):
        """Mean error for all groups up to `r`"""
        totals, ended = [], np.zeros(n, dtype=bool)
        for side in (0, 1):
            groups = proposal[:, side]
            count = int((groups <= r).sum())
            index = groups[:count].astype(int)
            totals.append(np.bincount(index, expected[:count, side], n))
            ended[index[proposal[:count, side + 2] == 0]] = True
        errors = np.abs(np.log(totals[0]) - np.log(totals[1]))
        errors[ended] = ltm
        for side, last in enumerate(log_expected_ends):
            # It is more likely for the last cell to appear or disappear
            if (last >= 0 and proposal[last, side + 2] == 0
                    and proposal[last, side] <= r):
                errors[int(proposal[last, side])] = ltm / 2
        errors = errors[np.isfinite(errors)]
        return errors.mean() if len(errors) else np.inf

    def first(proposal, side, r):
        found = np.flatnonzero(proposal[:, side] == r)
        return int(found[0]) if len(found) else None

    start = np.ones((n, 4))
    start[:, 0] = start[:, 1] = np.arange(n)
    proposals = [start]
    for r in range(n):
        children = []
        for parent in proposals:
            si, ti = first(parent, 0, r), first(parent, 1, r)
            fixed = []
            for here, limit, other, side in ((ti, n_t, si, 1),
                                             (si, n_s, ti, 0)):
                # A present cell appears, or a previous one disappears
                if here is None or here >= limit:
                    continue
                child = parent.copy()
                if other is not None:
                    child[other:, 1 - side] = np.append(
                        child[other + 1:, 1 - side], np.nan)
                child[here, side + 2] = 0
                fixed.append(child)
            if si is None or ti is None or si >= n_s or ti >= n_t:
                children += [parent] + fixed
                continue

            starts = si, ti
            w = weights.copy()
            w[:si, 0] = w[:ti, 1] = 0
            errors = np.log(np.cumsum(w, axis=0))
            errors[:, 0] += growth - np.log(w[ti, 1])
            errors[:, 1] += -grs[si] - np.log(w[si, 0])
            for row, side in np.argwhere(np.abs(errors + ltb) < ltm):
                if row < starts[side] or (row == ti and side == 1):
                    continue
                child = parent.copy()
                begin = starts[side]
                child[row + 1:, side] = parent[begin + 1:n - row + begin,
                                               side]
                child[begin:row + 1, side] = r
                child[si, 2] = child[ti, 3] = 1
                child[begin:row + 1, side + 2] = 1
                children.append(child)
            children += fixed
        scores = np.array([score(child, r) for child in children])
        proposals = [children[i] for i
                     in np.argsort(scores, kind='stable')[:WIDTH]]
    return proposals[0]


def track_mother_machine(cells, shape, first_label=1, overwrite_first=False,
                         inverted=False, gr_init=0.02, tolerance=(0.2, 2),
                         min_area=50, max_gr=0.5, n_lag=20,
                         y_range=(0, np.inf), phase_threshold=None,
                         pixel_size=None, intensities=None):
    """Track cells that are in a line, by matching their lengths

    Args:
        cells: List of dicts of `Cell` by label, for each frame.
        shape: Shape of the trap image.
        first_label: The first of the new labels to use, if not already in
            use in the first frame.
        overwrite_first: Whether to also change labels in the first frame.
        inverted: Whether mothers are at the top of the image, rather than
            the bottom.
        gr_init: Initial estimate of the increase in log length per frame.
        tolerance: Limits to the ratio of actual to expected length.
        min_area: Smaller cells are treated as debris. In pixels if they have
            a size of 0.065 micrometres, otherwise scaled as in Matlab.
        max_gr: Limit to the increase in log length per frame.
        n_lag: Number of frames over which to average the growth rate.
        y_range: Cells entirely outside of these rows are treated as debris.
        phase_threshold: Brighter cells are treated as debris.
        pixel_size: In micrometres.
        intensities: For each frame, the mean intensity of each cell.

    Returns:
        A list, for each frame, of dicts from old to new label, and a dict of
        mothers.
    """
    if pixel_size:
        min_area = min_area * 0.065 / pixel_size
    new_lbl = first_label
    if cells and not overwrite_first:
        new_lbl = max([new_lbl - 1, *cells[0]]) + 1
    mothers, mappings = {}, []

    def take(n):
        nonlocal new_lbl
        new_lbl += n
        return np.arange(new_lbl - n, new_lbl)

    def measure(t):
        found = Features(cells[t], shape, inverted)
        debris = found.debris(inverted, min_area, y_range,
                              intensities and intensities[t],
                              phase_threshold)
        # Start from the closed end of the trap
        order = np.argsort(-found.y, kind='stable')
        return found, debris, order[~debris[order]]

    if not cells:
        return [], {}
    found, debris, order = measure(0)
    l_state = found.length[order]
    grs = np.full(len(order), float(gr_init))
    merge_state = np.zeros(len(order), dtype=int)
    if overwrite_first:
        labels = np.zeros(len(cells[0]), dtype=int)
        labels[order] = take(len(order))
        labels[debris] = take(debris.sum())
    else:
        labels = np.array(list(cells[0]), dtype=int)
    mappings.append(dict(zip(cells[0], labels.tolist())))
    lbl_state = labels[order]
    debris_labels, debris_y = list(labels[debris]), list(found.y[debris])

    for t in range(1, len(cells)):
        found, debris, order = measure(t)
        if not len(order):
            mappings.append(dict(zip(cells[t],
                                     take(len(cells[t])).tolist())))
            continue
        lengths = found.length[order]
        n_s, n_t = len(l_state), len(order)
        grs = np.minimum(grs, max_gr)
        with np.errstate(divide='ignore', invalid='ignore'):
            proposal = _match(l_state, lengths, grs, tolerance)
        labels = np.zeros(len(cells[t]), dtype=int)
        grs_next = np.full(n_t, np.nan)
        merges = np.zeros(n_t, dtype=int)
        for r in range(n_s + int((proposal[:, 3] == 0).sum())):
            si = np.flatnonzero(proposal[:, 0] == r)
            ti = np.flatnonzero(proposal[:, 1] == r)
            if (si >= n_s).any() or (ti >= n_t).any():
                break
            if len(si) == 1 and len(ti) in (1, 2):
                si = si[0]
                labels[order[ti[0]]] = lbl_state[si]
                change = np.log(lengths[ti].sum()) - np.log(l_state[si])
                grs_next[ti] = ((n_lag * grs[si] + max(change, 0))
                                / (n_lag + 1))
                if len(ti) == 1:
                    merges[ti] = merge_state[si]
                elif merge_state[si]:
                    # These cells had merged, so this is not a division
                    labels[order[ti[1]]] = merge_state[si]
                else:
                    sister = take(1)[0]
                    labels[order[ti[1]]] = sister
                    mothers[int(sister)] = int(lbl_state[si])
            elif len(si) == 2 and len(ti) == 1:
                # Probably an error, so remember in case they separate
                labels[order[ti]] = lbl_state[si[0]]
                merges[ti] = lbl_state[si[1]]
                grs_next[ti] = grs[si[0]]
            else:
                labels[order[ti]] = take(len(ti))
                grs_next[ti] = grs[si].mean() if len(si) else gr_init

        # Match debris to the closest from any earlier frame
        y = found.y[debris]
        distance = np.abs(y[:, None] - np.array(debris_y)[None])
        index = np.full(len(y), -1)
        while np.isfinite(distance).any():
            column, row = np.unravel_index(
                np.nanargmin(distance.T), distance.T.shape)
            index[row] = column
            distance[row] = distance[:, column] = np.nan
        for i in np.flatnonzero(index < 0):
            index[i] = len(debris_labels)
            debris_labels.append(take(1)[0])
            debris_y.append(y[i])
        for i, value in zip(index, y):
            debris_y[i] = value
        labels[debris] = [debris_labels[i] for i in index]

        extra = labels == 0
        labels[extra] = take(extra.sum())
        grs_next[np.isnan(grs_next)] = gr_init
        l_state, grs, merge_state = lengths, grs_next, merges
        lbl_state = labels[order]
        mappings.append(dict(zip(cells[t], labels.tolist())))
    return mappings, mothers
