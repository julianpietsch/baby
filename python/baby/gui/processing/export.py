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
"""Export of images"""
from pathlib import Path

import numpy as np

from baby.errors import BadParam

from ..images import ImageCache, crop
from .lineage import current_daughters
from .log import protocol


def export_stack(cache, position, channel, frame, trap, folder):
    """Save all z sections for a trap as a tiled image, and return its path

    The file can be loaded with :py:func:`baby.io.load_tiled_image`. Traps and
    time points are numbered from 1 in the file name and metadata.
    """
    from baby.io import save_tiled_image  # slow to import

    stack = cache.image(position, channel, frame, projection=None)
    if position.has_traps:
        # Pixels from outside of the image are filled separately for each z
        stack = np.stack([
            crop(stack[..., z], position.centres[frame][[trap]],
                 position.trap_shape, fill=stack[..., z].mean())[0]
            for z in range(stack.shape[2])], axis=-1)
    stack = np.floor(stack + 0.5).clip(0, 65535).astype('uint16')
    path = Path(folder) / '{}_trap{:03d}_tp{:04d}_{}.png'.format(
        position.name, trap + 1, frame + 1, channel).replace('/', '_')
    save_tiled_image(stack, path, {
        'experimentID': cache.experiment.id, 'position': position.name,
        'trap': trap + 1, 'tp': int(frame) + 1, 'channel': channel,
        'pixel_size': cache.experiment.pixel_size},
        layout=(1, stack.shape[2]))
    return path


def _check_intensities(experiment, position, channels):
    """Images for training must have the original size and intensities"""
    transform = position.transform or experiment.transform
    for channel in channels:
        if experiment.channels.index(channel) in transform.flat_fields:
            raise BadParam('{} has a flat field correction, which changes '
                           'its intensities'.format(channel))
    if transform.scaled_shape not in (None, transform.raw_shape):
        raise BadParam('Images of {} have been resized'.format(position.name))


def export_training(experiment, reader, folder, channels=('Brightfield',),
                    mark='isCurated', indices=None, traps=None, frames=None,
                    items=None, pixel_size=None, weight=None, focus=False):
    """Save images and outlines of traps, yielding after each

    These are for training with `baby.io.load_paired_images` and
    `baby.training`. Positions, traps and time points are numbered from 1 in
    the names of files and their metadata.

    Args:
        experiment: The `Experiment`.
        reader: From :py:func:`open_images`. Can be None without channels.
        folder: Folder for the images.
        channels: Names of channels, for which z sections are joined. If
            empty, only outlines are saved.
        mark: Export traps and time points with this mark. If None, then all
            that have been processed.
        indices: Limit to these indices of positions.
        traps: Limit to these indices of traps.
        frames: Limit to these frame indices.
        items: Tuples of (position, trap, frame) indices, instead of using a
            mark.
        pixel_size: Optional size in micrometres to include.
        weight: Optional weight to include, for training.
        focus: Include the z section for which each cell is in focus.
    """
    from baby.io import save_tiled_image  # slow to import

    folder, channels = Path(folder), list(channels)
    if not folder.is_dir():
        raise BadParam('The folder does not exist')
    missing = set(channels) - set(experiment.channels)
    if missing:
        raise BadParam('The experiment does not have: {}'.format(
            ', '.join(missing)))
    if items is None and mark is not None:
        if not experiment.marks.get(mark):
            raise BadParam('Nothing has been marked as "{}"'.format(mark))
        items = experiment.marks[mark]
    chosen = {}
    for i, trap, frame in items or ():
        chosen.setdefault(i, {}).setdefault(frame, set()).add(trap)
    cache = ImageCache(experiment, reader)

    with protocol(experiment, 'exporting images',
                  folder=folder, channels=', '.join(channels),
                  mark=mark) as log:
        for i in (range(len(experiment.positions)) if items is None
                  else sorted(chosen)):
            if indices is not None and i not in indices:
                continue
            position = experiment.load_position(experiment.positions[i])
            log.position(i, position.name)
            _check_intensities(experiment, position, channels)
            shape = tuple(position.trap_shape if position.has_traps
                          else position.image_shape)
            by_frame = (dict.fromkeys(position.frames.tolist(),
                                      range(len(position.traps)))
                        if items is None else chosen[i])
            daughters = {}  # current daughter by frame, for each mother
            for frame in sorted(by_frame):
                if frames is not None and frame not in frames:
                    continue
                wanted = [trap for trap in sorted(by_frame[frame])
                          if traps is None or trap in traps]
                if not wanted:
                    continue
                if channels:
                    raw = [reader.read(i, name, frame) for name in channels]
                    dtype = raw[0].dtype
                    stack = np.concatenate([
                        cache.transform(image, position, name)
                        for image, name in zip(raw, channels)], axis=2)
                    if dtype.kind in 'ui':
                        limits = np.iinfo(dtype)
                        stack = np.floor(stack + 0.5).clip(limits.min,
                                                           limits.max)
                    images = (np.stack([
                        crop(stack[..., z], position.centres[frame][wanted],
                             shape, fill=stack[..., z].mean())
                        for z in range(stack.shape[2])], axis=-1)
                        if position.has_traps else stack[None])
                for n, index in enumerate(wanted):
                    trap = position.traps[index]
                    info = {'experimentID': experiment.id, 'position': i + 1,
                            'trap': index + 1, 'tp': int(frame) + 1}
                    if pixel_size:
                        info['pixel_size'] = pixel_size
                    path = 'pos{position:03d}_trap{trap:03d}_tp{tp:04d}_'
                    path = str(folder / path.format(**info))
                    if channels:
                        name = '_'.join(channels)
                        save_tiled_image(
                            images[n].astype(dtype),
                            path + name.replace('/', '_') + '.png',
                            {**info, 'channel': name},
                            layout=(1, images.shape[-1]))
                    if index not in daughters:
                        daughters[index] = {
                            mother: current_daughters(
                                trap, mother, position.frames)[0]
                            for mother in set(trap.mothers.values())}
                    outlines, details = _describe_outlines(
                        trap, frame, shape, daughters[index], focus)
                    if weight is not None:
                        details['weight'] = weight
                    save_tiled_image(outlines, path + 'segoutlines.png', {
                        **info, 'channel': 'segoutlines', **details},
                        layout=(1, outlines.shape[-1]))
                    yield path


def _describe_outlines(trap, frame, shape, daughters, focus):
    """Outline of each cell in a trap as an image, with its metadata"""
    cells = trap.cells.get(frame, {})
    outlines = np.zeros((*shape, max(len(cells), 1)), dtype=bool)
    for i, cell in enumerate(cells.values()):
        outlines[(*np.unravel_index(cell.outline(shape), shape), i)] = True
    buds = [daughters.get(label, {}).get(frame, 0) for label in cells]
    details = {'cellLabels': list(cells),
               'buds': [bud if bud in cells else 0 for bud in buds]}
    if focus:
        details['focusStack'] = [cell.focus + 1 for cell in cells.values()]
        if not np.isfinite(details['focusStack']).all():
            raise BadParam('The focus has not been annotated for all cells '
                           'at time point {}'.format(frame + 1))
    return outlines, details
