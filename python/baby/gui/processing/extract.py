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
"""Extraction of data for the selected cells of each position"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from baby.errors import BadParam

from ..images import ImageCache
from ..model.extracted import Extracted, Table
from .lineage import assign_mothers, current_daughters
from .log import protocol
from .measures import METHODS, ChannelImage, Outlines, Sample

PROJECTIONS = ('max', 'min', 'mean', 'std', 'sum')


class _Recorder:
    """Collects values into arrays, which are created when first used"""

    def __init__(self, n_rows, n_frames):
        self.n_rows, self.n_frames, self.fields = n_rows, n_frames, {}

    def add(self, channel, row, frame, values):
        fields = self.fields.setdefault(channel, {})
        for name, value in values.items():
            if name not in fields:
                fields[name] = np.full((self.n_rows, *np.shape(value),
                                        self.n_frames), np.nan)
            fields[name][row, ..., frame] = value


def z_spacing(experiment):
    """Distance between z sections in micrometres, or None if not known"""
    value = experiment.metadata
    for name in ('acq', 'zsections', 'spacing'):
        value = value.get(name) if isinstance(value, dict) else None
    try:
        return float(value) or None
    except (TypeError, ValueError):
        return None


def _per_channel(value, channels, name):
    """Allow either a single value, or one for each channel"""
    values = value if isinstance(value, (list, tuple)) else [value]
    if len(values) == 1:
        values = list(values) * len(channels)
    if len(values) != len(channels):
        raise BadParam('Specify one {} for each channel'.format(name))
    return list(values)


def _correct(raw, images, mask_only):
    """Use images of the background and illumination"""
    def expand(image):
        image = np.asarray(image)
        return image[..., None] if image.ndim == 2 else image

    raw = raw.astype(float)
    if mask_only:
        return np.where(expand(images['mask']), raw, np.nan)
    return ((raw - expand(images['dark_field']))
            / expand(images['flat_field']))


def extract_position(position, get_stack, channels, method='standard',
                     projection='max', sections=None, nuclear_channel=None,
                     **options):
    """Measure the selected cells, yielding after each frame

    Args:
        position: A `Position`.
        get_stack: Function that takes the name of a channel and a frame, and
            returns the image with shape (rows, columns, z).
        channels: Names of the channels.
        method: One of those in `METHODS`.
        projection: How to combine z sections, optionally for each channel.
        sections: Indices of z sections to use. By default, uses all.
        nuclear_channel: A channel to locate the nucleus.
        options: See :py:func:`extract`.

    Returns:
        The `Extracted` data, as the value of the generator.
    """
    method = METHODS[method]
    chosen = [(i, label) for i, trap in enumerate(position.traps)
              for label in trap.labels if label in trap.selected]
    frames = np.flatnonzero(position.processed).tolist()
    n_frames, n_traps = position.n_frames, len(position.traps)
    cells = _Recorder(len(chosen), n_frames)
    traps = _Recorder(n_traps, n_frames)
    whole = _Recorder(1, n_frames)
    channels = channels if method.cell else []
    projections = _per_channel(projection, channels, 'projection')
    # Shapes of all daughters, too
    rows = {key: i for i, key in enumerate(chosen)}
    daughters = {(i, d) for i, trap in enumerate(position.traps)
                 for d, mother in trap.mothers.items() if (i, mother) in rows}
    everything = chosen + sorted(daughters - set(chosen))
    shapes = {}

    def load(frame):
        names = {*channels, nuclear_channel} - {None} if channels else ()
        return {name: get_stack(name, frame) for name in names}

    with ThreadPoolExecutor(1) as pool:
        following = pool.submit(load, frames[0]) if frames else None
        for i, frame in enumerate(frames):
            stacks = following.result()
            if i + 1 < len(frames):
                following = pool.submit(load, frames[i + 1])
            outlines = Outlines(position, frame, everything)
            for row, shape in outlines.shapes.items():
                shapes[(*everything[row], frame)] = _describe(shape)
                if row < len(chosen):
                    cells.add('', row, frame, _locate(
                        shape, outlines, everything[row][0]))
            nuclear = (None if not channels or nuclear_channel is None else
                       stacks[nuclear_channel].max(axis=2))
            for index, name in enumerate(channels):
                stack = stacks[name]
                if sections and sections[index]:
                    if max(sections[index]) >= stack.shape[2]:
                        raise BadParam('{} only has {} z sections'.format(
                            name, stack.shape[2]))
                    stack = stack[..., list(sections[index])]
                if not stack.any():
                    continue  # no image
                channel = ChannelImage(outlines, stack, projections[index],
                                       options, index, nuclear)
                for row, shape in outlines.shapes.items():
                    if row < len(chosen):
                        cells.add(name, row, frame, method.cell(
                            Sample(channel, chosen[row][0], shape)))
                if method.trap:
                    for trap in range(n_traps):
                        traps.add(name, trap, frame,
                                  method.trap(channel, trap))
                if method.frame:
                    whole.add(name, 0, frame, method.frame(channel))
            if method.trap:
                for trap in range(n_traps):
                    row, column = position.centres[frame, trap]
                    traps.add('', trap, frame, {
                        'trapX': column, 'trapY': row, 'trapNCells': len(
                            position.traps[trap].cells.get(frame, ()))})
            yield frame

    lineage = _lineage(position, chosen, frames, shapes)
    cells.fields.setdefault('', {}).update(lineage)
    return Extracted(
        Table({'trap': np.array([t for t, _ in chosen], dtype=int),
               'label': np.array([label for _, label in chosen], dtype=int),
               'mother': np.array([position.traps[t].mothers.get(label, 0)
                                   for t, label in chosen], dtype=int)},
              cells.fields),
        Table({'trap': np.arange(n_traps)} if traps.fields else {},
              traps.fields),
        Table({}, whole.fields))


def _describe(shape):
    major, minor = shape.ellipse[:2]
    return {'area': shape.area, 'volume': shape.volume,
            'ellipseMajor': major, 'ellipseMinor': minor}


def _locate(shape, outlines, trap):
    """Measures besides those that are also needed for daughters"""
    cell, position = shape.cell, outlines.position
    y, x = cell.centre
    row, column = outlines.origins[trap]
    found = {'radius': np.mean(cell.radii) if len(cell.radii) else np.nan,
             'segmentedRadius': np.sqrt(shape.area / np.pi),
             'eccentricity': shape.eccentricity, 'xloc': x, 'yloc': y,
             'xpos': column + x, 'ypos': row + y}
    if position.has_traps:
        found['ytrap'], found['xtrap'] = position.centres[outlines.frame,
                                                          trap]
    return found


def _lineage(position, chosen, frames, shapes):
    size = len(chosen), position.n_frames
    fields = {'births': np.zeros(size, dtype=bool),
              'daughterLabel': np.zeros(size, dtype=int)}
    names = 'area', 'volume', 'ellipseMajor', 'ellipseMinor'
    for name in names:
        fields[name] = np.full(size, np.nan)
        fields['daughter' + name[0].upper() + name[1:]] = np.full(size,
                                                                  np.nan)
    for row, (index, label) in enumerate(chosen):
        trap = position.traps[index]
        for frame in frames:
            shape = shapes.get((index, label, frame), {})
            for name, value in shape.items():
                fields[name][row, frame] = value
        current, births = current_daughters(trap, label, frames)
        fields['births'][row, births] = True
        area = {}
        for frame, daughter in current.items():
            shape = shapes.get((index, daughter, frame))
            if shape:
                fields['daughterLabel'][row, frame] = daughter
                area[daughter] = shape['area']
                for name, value in shape.items():
                    fields['daughter' + name[0].upper()
                           + name[1:]][row, frame] = value
            elif daughter in area:
                # Assume the same size if lost for a while
                fields['daughterArea'][row, frame] = area[daughter]
    return fields


def extract(experiment, reader, channels=(), method='standard', indices=None,
            projection='max', sections=None, nuclear_channel=None,
            reassign_mothers=False, min_frames=3, corrections=None,
            mask_only=False, **options):
    """Measure the selected cells in many positions, yielding after each frame

    Results are saved to the folder `extracted`, for each position once it is
    finished. They include the lineage of the cells.

    Args:
        experiment: The `Experiment`.
        reader: From :py:func:`open_images`. Can be None if only for shapes.
        channels: Names of channels to measure.
        method: What to measure, as one of those in `METHODS`.
        indices: Indices of positions; by default, all that are segmented.
        projection: How to combine z sections: one of 'max', 'min', 'mean',
            'std' or 'sum'. Either the same for all channels, or a list.
        sections: List with the z sections to use for each channel, starting
            from 0. Use None for all of them.
        nuclear_channel: Name of a channel to locate the nucleus, for the
            method 'nuclear marker'.
        reassign_mothers: Replace all mothers, including any that were edited,
            using the probabilities from segmentation.
        min_frames: Minimum duration of cells when assigning mothers.
        corrections: Dict by channel of dicts with raw images `dark_field` and
            `flat_field`, or `mask` for the area that is illuminated. This is
            in addition to any flat field of the experiment.
        mask_only: Leave out pixels outside of the mask, without any other
            correction.
        options: Other options depend on the method:

            - `n_pixels` (5) and `n_candidates` (25), for 'nuclear marker':
              how many of the brightest pixels to average, and how many to
              choose these from by the brightness of the nuclear marker.
            - `peak_radius` (3.5) and `peak_threshold` (-35), for 'peaks'.
            - `z_spacing` in micrometres, for estimates in 3D. By default,
              from the metadata.
            - `nerode` and `ndilate` (2), for 'mother machine': pixels by
              which to shrink cells and to expand them for the background.
            - `experiment_background`: value for each channel.
            - `shift_model` ('linear', 'interaction', 'quadratic' or
              'purequadratic') and `shift_coefs`: coefficients of a
              polynomial for the shift between channels by row and column.
              These are nested by channel and then x and y.
    """
    channels = list(channels)
    if method not in METHODS:
        raise BadParam('Unknown method: {}'.format(method))
    missing = {*channels, nuclear_channel} - {*experiment.channels, None}
    if missing:
        raise BadParam('The experiment does not have: {}'.format(
            ', '.join(missing)))
    if METHODS[method].cell and not channels:
        raise BadParam('Choose at least one channel')
    if not set(_per_channel(projection, channels, 'projection')) <= set(
            PROJECTIONS):
        raise BadParam('Unknown projection')
    if sections and len(sections) != len(channels):
        raise BadParam('Specify z sections for each channel')
    if method == 'mother machine' and not experiment.pixel_size:
        raise BadParam('The pixel size is required')
    unusable = set(corrections or ()) - set(channels)
    if unusable:
        raise BadParam('Corrections are for channels that are not extracted')
    if indices is None:
        indices = np.flatnonzero(experiment.segmented).tolist()

    settings = {'method': method, 'channels': channels,
                'projection': projection, 'sections': sections,
                'nuclear_channel': nuclear_channel, **options}
    experiment.extraction = {name: value for name, value in settings.items()
                             if value is not None}
    options = dict(options)
    spacing = options.pop('z_spacing', None) or z_spacing(experiment)
    if spacing and experiment.pixel_size:
        options['zx_ratio'] = experiment.pixel_size / spacing
    options['pixel_size'] = experiment.pixel_size
    cache = ImageCache(experiment, reader)

    with protocol(experiment, 'extracting cell information',
                  **experiment.extraction) as log:
        for i in indices:
            position = experiment.load_position(experiment.positions[i])
            log.position(i, position.name)
            if reassign_mothers:
                if not any(trap.bud_probs for trap in position.traps):
                    raise BadParam('There are no probabilities from which to '
                                   'assign mothers in ' + position.name)
                for trap in position.traps:
                    assign_mothers(trap, min_frames)

            def get_stack(channel, frame):
                raw = reader.read(i, channel, frame)
                if channel in (corrections or {}):
                    raw = _correct(raw, corrections[channel], mask_only)
                return cache.transform(raw, position, channel)

            result = yield from extract_position(
                position, get_stack, channels, method, projection, sections,
                nuclear_channel, **options)
            for table in (result.cells, result.traps):
                table.index = {'position': np.full(len(table), i),
                               **table.index}
            result.frames.index = {'position': np.array([i])}
            result.settings = experiment.extraction
            result.save(experiment.position_file(position.name, 'extracted'))
            if reassign_mothers:
                experiment.save_position(position)
            if not len(result.cells):
                log.message('No cells are selected')
        experiment.save()
