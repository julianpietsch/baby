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
"""Summary of the tracks and lineages of a trap, for display"""
import numpy as np


class Tracks:
    """Tracks for a trap, by index into the given frames

    Attributes:
        labels: Labels of all cells in ascending order.
        present: Presence of each cell (rows) in each frame (columns).
        starts: Index of the first frame of each cell by label.
        births: List of (index, mother, daughter) for each birth.
        daughters: The current daughter by (index, mother). This is the most
            recently born, and only if present.
    """

    def __init__(self, trap, frames):
        self.mothers = dict(trap.mothers)
        cells = [trap.cells.get(int(frame), {}) for frame in frames]
        self.labels = sorted({label for found in cells for label in found})
        self.present = np.array(
            [[label in found for found in cells] for label in self.labels],
            dtype=bool).reshape(len(self.labels), len(cells))
        self.starts = {label: int(row.argmax()) for label, row
                       in zip(self.labels, self.present)}
        self.births, self.daughters = [], {}
        current, born = {}, set()
        for i, found in enumerate(cells):
            # If several are born at once, others wait until the next frame
            mothers = set()
            for label in found:
                mother = self.mothers.get(label)
                if mother is None or label in born or mother in mothers:
                    continue
                mothers.add(mother)
                born.add(label)
                current[mother] = label
                self.births.append((i, mother, label))
            for mother, label in current.items():
                if label in found:
                    self.daughters[i, mother] = label

    def segments(self, label):
        """First and last index of each uninterrupted part of a track"""
        row = np.r_[0, self.present[self.labels.index(label)], 0].astype(int)
        change = np.diff(row)
        return list(zip(np.flatnonzero(change > 0).tolist(),
                        (np.flatnonzero(change < 0) - 1).tolist()))

    def orphans(self):
        """Cells without a mother or daughter"""
        family = set(self.mothers) | set(self.mothers.values())
        return [label for label in self.labels if label not in family]

    def order(self):
        """Labels with each cell followed by its descendants, then orphans"""
        def by_start(labels):
            return sorted(labels, key=lambda label: (self.starts[label],
                                                     label))

        orphans = by_start(self.orphans())
        roots = by_start(label for label in self.labels
                         if label not in self.mothers
                         and label not in orphans)
        order, stack = [], roots[::-1]
        while stack:
            label = stack.pop()
            if label not in order:
                order.append(label)
                stack.extend(by_start(
                    d for d, m in self.mothers.items()
                    if m == label and d in self.starts)[::-1])
        # Cells whose mothers form a loop, as is possible in Matlab data
        rest = by_start(set(self.labels) - set(order) - set(orphans))
        return order + rest + orphans
