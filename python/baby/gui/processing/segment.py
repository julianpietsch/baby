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
"""Segmentation and tracking of cells using BABY"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from baby.errors import BadFile, BadParam

from ..images import ImageCache, crop
from ..model import BudProbs, Cell
from .log import protocol


class Progress(NamedTuple):
    """The result for one frame, for display"""
    position: str
    n: int  # frames done for this position
    total: int
    frame: int
    image: np.ndarray
    rows: np.ndarray  # of outline pixels in the image
    columns: np.ndarray


def load_input(cache, position, frame, inputs):
    """Images for BABY with shape (traps, rows, columns, z)

    As in Matlab, images are rounded to the original data type after any
    transformation. Pixels outside of the image are filled with the mean of
    each z section.

    Args:
        cache: An `ImageCache`, of which only the source images are used.
        position: A `Position`, with drift already tracked.
        frame: Index of the frame.
        inputs: An `Input` for each channel of the model.

    Returns:
        A tuple of the images, and the whole image of the middle section.
    """
    batches, whole = [], None
    index = cache.experiment.positions.index(position.name)
    kinds = set()
    for channel, sections in inputs:
        raw = cache.reader.read(index, channel, frame)
        if raw.dtype not in ('uint8', 'uint16'):
            raise BadFile('Images must be 8 or 16 bit integers')
        kinds.add(raw.dtype)
        image = cache.transform(raw, position, channel)
        high = np.iinfo(raw.dtype).max
        # Matlab rounds halves up
        image = np.floor(image + 0.5).clip(0, high).astype(raw.dtype)
        if sections is not None:
            image = image[..., list(sections)]
        if whole is None:
            whole = image[..., image.shape[2] // 2]
        batches.append(np.stack([
            crop(image[..., z], position.centres[frame], position.trap_shape,
                 fill=int(image[..., z].mean() + 0.5))
            for z in range(image.shape[2])], axis=-1) if position.has_traps
            else image[None])
    if len(kinds) > 1:
        raise BadFile('All channels must have the same type of integer')
    return np.concatenate(batches, axis=-1), whole


def get_cells(output, shape, cartesian=False):
    """Convert the output of BABY for one trap to a dict of `Cell` by label

    Any without a valid outline are left out.
    """
    cells = {}
    volumes = output.get('volumes') or []
    if len(volumes) != len(output['centres']):
        volumes = [np.nan] * len(output['centres'])
    for label, centre, radii, angles, volume in zip(
            output['cell_label'], output['centres'], output['radii'],
            output['angles'], volumes):
        cell = Cell(np.array(centre, dtype=float),
                    np.array(radii, dtype=float),
                    np.array(angles, dtype=float), cartesian,
                    volume=float(volume))
        try:
            cell.outline(shape)
        except ValueError:
            continue
        cells[int(label)] = cell
    return cells


def _clear(position, frames):
    """Remove cells from frames, returning the next free label of each trap"""
    frames = set(frames)
    position.processed[sorted(frames)] = False
    first = []
    for trap in position.traps:
        for found in (trap.cells, trap.original, trap.modified, trap.errors,
                      trap.bud_probs):
            for frame in frames & set(found):
                del found[frame]
        labels = {label for kept in (trap.cells, trap.original)
                  for cells in kept.values() for label in cells}
        trap.selected &= labels
        trap.mothers = {daughter: mother for daughter, mother
                        in trap.mothers.items()
                        if {daughter, mother} <= labels}
        first.append(max(labels, default=0) + 1)
    return first


def segment_position(position, get_input, crawler, pixel_size, frames=None,
                     cartesian=False, refine_outlines=True,
                     assign_mothers=True, bud_probs=False, njobs=-2):
    """Segment and track one position, yielding after each frame

    Replaces the cells in these frames. If there are cells in any other
    frames, new cells get labels that are not used by those.

    Args:
        position: The `Position`, which is changed.
        get_input: Function that returns a tuple as for
            :py:func:`load_input`, given the index of a frame. It is called
            from another thread, to load images while others are segmented.
        crawler: A new `BabyCrawler`.
        pixel_size: In micrometres.
        frames: Indices of frames; by default, those to process.
        cartesian: Whether the model uses cartesian splines.
        refine_outlines: Whether to optimise outlines to fit predicted edges.
        assign_mothers: Whether to assign mothers, after the last frame.
        bud_probs: Whether to keep the probabilities used to assign mothers.
        njobs: Number of processes to use, as for joblib.

    Yields:
        `Progress`
    """
    frames = [int(frame) for frame in (
        position.to_process if frames is None else frames)]
    if not frames:
        return
    if (position.has_traps
            and np.isnan(position.centres[frames]).any()):
        raise BadParam('Traps in {} have not been tracked for all of these '
                       'time points'.format(position.name))
    if not position.traps:
        position.processed[frames] = True
        return
    first = _clear(position, frames)
    shape = position.trap_shape if position.has_traps else (
        position.image_shape)
    corner = np.array(shape) // 2
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(get_input, frames[0])
        for n, frame in enumerate(frames, 1):
            batch, whole = waiting.result()
            if n < len(frames):
                waiting = pool.submit(get_input, frames[n])
            last = n == len(frames)
            outputs = crawler.step(
                batch, pixel_size=pixel_size, with_volumes=True,
                refine_outlines=refine_outlines, return_baprobs=bud_probs,
                assign_mothers=assign_mothers and last, parallel=True,
                njobs=njobs)
            pixels = [np.zeros((2, 0), dtype=int)]
            for i, (trap, output) in enumerate(zip(position.traps, outputs)):
                shift = first[i] - 1
                cells = get_cells(output, shape, cartesian)
                if cells:
                    trap.cells[frame] = {label + shift: cell for label, cell
                                         in cells.items()}
                if output.get('error'):
                    trap.errors[frame] = str(output['error'])
                if bud_probs and 'p_bud_assign' in output:
                    p = np.array(output['p_bud_assign'], dtype=float)
                    labels = np.array(output['cell_label'], dtype=int) + shift
                    trap.bud_probs[frame] = BudProbs(
                        labels, p.reshape(len(labels), len(labels)))
                if assign_mothers and last:
                    _set_mothers(trap, output.get('mother_assign') or [],
                                 shift)
                start = (np.floor(position.centres[frame, i] + 0.5).astype(int)
                         - corner if position.has_traps else np.zeros(2, int))
                pixels += [start[:, None] + np.unravel_index(
                    cell.outline(shape), shape) for cell in cells.values()]
            position.processed[frame] = True
            rows, columns = np.concatenate(pixels, axis=1)
            inside = ((rows >= 0) & (rows < whole.shape[0])
                      & (columns >= 0) & (columns < whole.shape[1]))
            yield Progress(position.name, n, len(frames), frame, whole,
                           rows[inside], columns[inside])


def _set_mothers(trap, mothers, shift):
    labels = set(trap.labels)
    for daughter, mother in enumerate(mothers, 1 + shift):
        if mother and {daughter, mother + shift} <= labels:
            trap.mothers[daughter] = int(mother) + shift


def segment(experiment, reader, model_id, inputs, indices=None, frames=None,
            refine_outlines=True, assign_mothers=True, bud_probs=False):
    """Segment positions, saving each when finished

    If stopped early, the position being segmented remains as it was.

    Args:
        experiment: The `Experiment`.
        reader: From :py:func:`open_images`.
        model_id: One of `baby.modelsets.ids()`, or the folder of a model.
        inputs: An `Input` for each channel of the model.
        indices: Indices of positions; by default, all of them.
        frames: Indices of frames; by default, those to process.
        refine_outlines, assign_mothers, bud_probs: See
            :py:func:`segment_position`.

    Yields:
        `Progress` after each frame, but None once the model is loaded.
    """
    # These are slow to import
    from baby import modelsets
    from baby.crawler import BabyCrawler

    if not experiment.pixel_size:
        raise BadParam('The pixel size must be specified')
    indices = range(len(experiment.positions)) if indices is None else indices
    cache = ImageCache(experiment, reader)
    settings = {'modelset': str(model_id),
                'channel': [channel for channel, _ in inputs],
                'zstacks': [None if sections is None else list(sections)
                            for _, sections in inputs]}
    with protocol(experiment, 'segmenting cells', **settings,
                  refine_outlines=refine_outlines) as log:
        brain = modelsets.get(model_id, suppress_errors=True)
        depth = sum(cache.reader.shape(indices[0]).z if sections is None
                    and cache.reader.find_channel(indices[0], channel)[1]
                    is None else len(sections or (0,))
                    for channel, sections in inputs)
        if depth != brain.depth:
            raise BadParam('The model needs {} z sections, not {}'.format(
                brain.depth, depth))
        experiment.segmentation = {**experiment.segmentation, **settings,
                                   'refine_outlines': refine_outlines}
        experiment.save()
        yield None
        for i in indices:
            position = experiment.load_position(experiment.positions[i])
            log.position(i, position.name)
            chosen = position.to_process if frames is None else [
                frame for frame in frames if frame < position.n_frames]
            for progress in segment_position(
                    position, lambda frame: load_input(
                        cache, position, frame, inputs),
                    BabyCrawler(brain), experiment.pixel_size, chosen,
                    brain.morph_segmenter.params.cartesian_spline,
                    refine_outlines, assign_mothers, bud_probs):
                failed = [n + 1 for n, trap in enumerate(position.traps)
                          if progress.frame in trap.errors]
                if failed:
                    log.message('Errors at time point {} in traps {}'.format(
                        progress.frame + 1, ', '.join(map(str, failed))))
                yield progress
            experiment.save_position(position)
            experiment.segmented[i] = experiment.tracked[i] = True
            experiment.save()
