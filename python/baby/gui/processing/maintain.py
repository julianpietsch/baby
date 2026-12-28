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
"""Changes to settings for all positions, and other maintenance

Except for :py:func:`copy_experiment`, these are generators that yield after
each position, so that they can be used with a progress bar.
"""
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from baby.errors import BadParam

from ..images import ImageCache
from .log import protocol
from .traps import clear_cells, track_traps


def _update(experiment, change, indices=None):
    """Load, change and then save each position"""
    for i in range(len(experiment.positions)) if indices is None else indices:
        position = experiment.load_position(experiment.positions[i])
        change(position)
        experiment.save_position(position)
        yield i


def reset_progress(experiment, index):
    """Update the experiment once cells have been removed from a position"""
    experiment.segmented[index] = experiment.tracked[index] = False
    for name, marks in experiment.marks.items():
        experiment.marks[name] = {mark for mark in marks if mark[0] != index}


def track_all_traps(experiment, reader, indices=None, keep=False, **options):
    """Track the drift of traps, yielding after each frame

    Args:
        experiment: The `Experiment`, with traps selected at the first of the
            frames to process.
        reader: From :py:func:`open_images`.
        indices: Indices of positions; by default, all of them.
        keep: Only track new frames, without removing any cells.
        options: See :py:func:`track_drift`.
    """
    cache = ImageCache(experiment, reader)
    indices = (range(len(experiment.positions)) if indices is None
               else indices)
    if experiment.has_traps and experiment.trap_channel is None:
        raise BadParam('The channel for traps must be specified')
    with protocol(experiment, 'tracking traps in time') as log:
        for i in indices:
            position = experiment.load_position(experiment.positions[i])
            log.position(i, position.name)

            def image(frame):
                return cache.image(
                    position, experiment.channels[experiment.trap_channel],
                    frame)

            had_cells = not keep and position.processed.any()
            yield from track_traps(position, image, keep=keep, **options)
            experiment.save_position(position)
            if had_cells and position.has_traps:
                reset_progress(experiment, i)
            experiment.traps_tracked[i] = True
            experiment.save()


def set_frames(experiment, first, last, discard=False):
    """Limit processing to a range of frames

    Args:
        experiment: The `Experiment`.
        first: Index of the first frame.
        last: Index of the last frame, inclusive.
        discard: Permanently remove cells from any other frames.
    """
    if not 0 <= first <= last:
        raise BadParam('The first time point must not be after the last')
    experiment.to_process = np.arange(first, last + 1)
    experiment.save()

    def change(position):
        position.to_process = np.arange(first,
                                        min(last + 1, position.n_frames))
        outside = ~np.isin(np.arange(position.n_frames), position.to_process)
        position.processed[outside] = False
        if discard:
            for trap in position.traps:
                for found in (trap.cells, trap.original, trap.modified,
                              trap.errors, trap.bud_probs):
                    for frame in [f for f in found if outside[f]]:
                        del found[frame]
                labels = set(trap.labels)
                trap.selected &= labels
                trap.mothers = {
                    daughter: mother for daughter, mother
                    in trap.mothers.items() if {daughter, mother} <= labels}

    yield from _update(experiment, change)


def clear_segmentation(experiment, indices=None):
    """Remove all cells but keep the locations of traps"""
    for i in _update(experiment, clear_cells, indices):
        reset_progress(experiment, i)
        experiment.save()
        yield i


def _set_transform(experiment, **changes):
    experiment.transform = replace(experiment.transform, **changes)
    experiment.save()

    def change(position):
        if position.transform is not None:
            position.transform = replace(position.transform, **changes)

    yield from _update(experiment, change)


def set_offsets(experiment, offsets):
    """Set the (row, column) offset between channels for all positions

    Positive values move images up and to the left.
    """
    offsets = np.asarray(offsets, dtype=float)
    if offsets.shape != (len(experiment.channels), 2):
        raise BadParam('there must be a (row, column) for each channel')
    return _set_transform(experiment, offsets=offsets)


def set_flat_field(experiment, channel, image, offset=None):
    """Set an image by which to multiply the raw images of a channel

    Args:
        experiment: The `Experiment`.
        channel: Name of the channel.
        image: Array with the same shape as raw images, or None to stop
            correcting this channel.
        offset: Intensity to subtract beforehand, then add back afterwards.
    """
    channel = experiment.channels.index(channel)
    fields = dict(experiment.transform.flat_fields)
    offsets = dict(experiment.transform.flat_field_offsets)
    fields.pop(channel, None)
    offsets.pop(channel, None)
    if image is not None:
        fields[channel] = np.asarray(image, dtype=float)
        if offset:
            offsets[channel] = float(offset)
    return _set_transform(experiment, flat_fields=fields,
                          flat_field_offsets=offsets)


def copy_experiment(experiment, folder):
    """Copy all but the image cache to a new folder, returning its path

    Images are not copied. The copy uses those in their present location.
    """
    folder = Path(folder)
    if (folder / 'experiment.h5').exists():
        raise BadParam('{} already contains an experiment'.format(folder))
    if experiment.folder.resolve() in (folder.resolve(),
                                       *folder.resolve().parents):
        raise BadParam('The copy cannot be inside the original')
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('positions', 'extracted'):
        if (experiment.folder / name).is_dir():
            shutil.copytree(experiment.folder / name, folder / name,
                            dirs_exist_ok=True)
    others = sorted(path for path in experiment.folder.iterdir()
                    if path.name in ('log.txt', 'compiled.h5',
                                     'conversion-report.txt')
                    or path.match('chamberResults_*.h5'))
    for path in others + [experiment.folder / 'experiment.h5']:
        shutil.copy2(path, folder / path.name)
    return folder
