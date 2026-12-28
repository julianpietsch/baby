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
"""Creation of experiments from images"""
from __future__ import annotations

import re
from datetime import datetime
from getpass import getuser
from pathlib import Path

import numpy as np

from baby.errors import BadFile, BadParam

from ..images import open_file, transform_image
from ..images.readers import FileSeriesReader, JoinedReader, StackedReader
from ..model import Experiment, Position, Transform
from .log import protocol
from .traps import clear_cells, odd_shape


def open_files(files, stack_along=None, positions_per_stack=None):
    """Open image files for use as the positions of a new experiment

    Args:
        files: Paths to one or more files with multiple dimensions.
        stack_along: If one of 'T', 'Z' or 'C', then join files along this
            dimension. Otherwise, their positions are separate.
        positions_per_stack: Join this number of successive positions, rather
            than files.

    Returns:
        A tuple of the reader, and the `source` for the experiment.
    """
    files = [str(Path(path).absolute()) for path in files]
    if not files:
        raise BadParam('A valid image needs to be specified')
    readers = []
    try:
        for path in files:
            readers.append(open_file(path))
        if len({reader.pixel_size for reader in readers}) > 1:
            raise BadFile('Pixel sizes must not differ between image files')
        source = {'type': 'bioformats'}
        if stack_along or positions_per_stack:
            reader = StackedReader(readers, stack_along or 'T',
                                   positions_per_stack)
            source.update(files=files,
                          series=list(range(len(reader.positions))),
                          stack_along=stack_along or 'T',
                          positions_per_stack=positions_per_stack)
            return reader, source
        series = [(reader, path, i) for reader, path in zip(readers, files)
                  for i in range(len(reader.positions))]
        source.update(files=[path for _, path, _ in series],
                      series=[i for _, _, i in series])
        return JoinedReader([(reader, i) for reader, _, i in series]), source
    except Exception:
        for reader in readers:
            reader.close()
        raise


def open_folder(root, **settings):
    """Open a folder with a file for each image, for use as an experiment

    Args:
        root: The folder.
        settings: Any arguments of :py:class:`FileSeriesReader`.

    Returns:
        A tuple of the reader, and the `source` for the experiment.
    """
    root = str(Path(root).absolute())
    reader = FileSeriesReader(root, **settings)
    return reader, {'type': 'fileseries', 'root': root, 'reader': settings,
                    'positions': list(reader.positions)}


def parse_date(text):
    """Check a date in the form yyyy-MM-dd"""
    try:
        return '{:%Y-%m-%d}'.format(datetime.strptime(text.strip(),
                                                      '%Y-%m-%d'))
    except ValueError:
        raise BadParam('Date should be specified as "yyyy-MM-dd"') from None


def find_date(path):
    """Look for a date within a path, returning None if there is not one"""
    for pattern in (r'(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)',
                    r'(?<!\d)(\d{4})\D(\d{2})\D(\d{2})(?!\d)'):
        for match in re.finditer(pattern, path):
            try:
                return parse_date('-'.join(match.groups()))
            except BadParam:
                pass
    return None


def parse_id(path):
    """Generate an ID from the path to a Swain Lab acquisition file"""
    pattern = (r'[/\\]Swain Lab[/\\](?P<user>[^/\\]+)[/\\]RAW DATA[/\\]'
               r'(?P<year>\d+)[/\\](?P<month>\w+)[/\\](?P<day>\d+)[^/\\]*'
               r'[/\\](?P<name>.*)[/\\].*$')
    match = re.search(pattern, path)
    if not match:
        return path
    microscope = re.search(r'AcquisitionData([^/\\]+)$', path[:match.start()])
    if microscope:
        microscope = microscope[1]
    else:
        try:
            taken = datetime.strptime(
                '{year}-{month}-{day}'.format(**match.groupdict()), '%Y-%b-%d')
        except ValueError:
            return path
        if taken >= datetime(2015, 5, 5):
            return path
        microscope = 'Batman'
    return '{user}_{0}_{year}_{month}_{day}_{name}'.format(
        microscope, **match.groupdict())


def _rename(names, labels, kind):
    """Replace names by any labels, which must leave them all different"""
    names = [(labels.get(name) or name).strip() for name in names]
    if len({name.lower() for name in names}) < len(names):
        raise BadParam('Each {} must have a different name'.format(kind))
    return names


def create_experiment(folder, reader, source, date=None, pixel_size=None,
                      time_interval=None, flipud=False, rotation=0,
                      templates=(), trap_channel=None, position_labels=None,
                      channel_labels=None, groups=None, creator=None):
    """Create an experiment with a position for each of those in the images

    Args:
        folder: Where to save the experiment.
        reader: From :py:func:`open_files` or :py:func:`open_folder`.
        source: As above.
        date: Date of the experiment as yyyy-MM-dd. By default, looks for one
            in the path to the images.
        pixel_size: In micrometres. By default, uses that of the images.
        time_interval: Minutes between frames, to replace any times found with
            the images.
        flipud: Flip images upside down before rotation.
        rotation: Degrees to rotate images anticlockwise.
        templates: Images of traps, after transformation. If there are none,
            then the whole image is treated as one trap.
        trap_channel: Tuple of the name of the channel used for `templates`
            and the index of its z section, or None for a projection.
        position_labels: Dict of names to use for positions, by index.
        channel_labels: Dict of names to use for channels, by original name.
        groups: Dict of position indices by name of group.
        creator: By default, the name of the user on this computer.

    Returns:
        The saved `Experiment`.
    """
    folder = Path(folder).absolute()
    if (folder / 'experiment.h5').exists():
        raise BadParam('{} already contains an experiment'.format(folder))
    pixel_size = reader.pixel_size if pixel_size is None else pixel_size
    if not pixel_size or not np.isfinite(pixel_size) or pixel_size <= 0:
        raise BadParam('An invalid pixel size has been specified')
    file_series = source['type'] == 'fileseries'
    origin = (source['root'] if file_series else
              ';'.join(dict.fromkeys(source['files'])))
    date = parse_date(date) if date else find_date(origin)
    if date is None:
        raise BadParam('A date must be specified')

    indices = range(len(reader.positions))
    names = (reader.positions if file_series
             else ['pos{:03d}'.format(i + 1) for i in indices])
    names = _rename(names, {names[i]: label for i, label
                            in (position_labels or {}).items()}, 'position')
    shapes = [reader.shape(i) for i in indices]
    found = sorted({name for i in indices for name in reader.channels(i)})
    channels = _rename(found, channel_labels or {}, 'channel')
    labels = {old: new for old, new in zip(found, channels) if old != new}
    if labels:
        source = {**source, 'channel_labels': labels}
    n_z = max(shape.z for shape in shapes)
    if n_z > 1:
        channels += ['{}_{:03d}'.format(name, z + 1) for name in channels
                     for z in range(n_z)]
    if len(templates):
        if trap_channel is None:
            raise BadParam('The channel for traps must be specified')
        name, z = trap_channel
        name = labels.get(name, name)
        if n_z > 1 and z is not None:
            name = '{}_{:03d}'.format(name, z + 1)
        trap_channel = channels.index(name)

    n_frames = max(shape.frames for shape in shapes)
    times = np.full((len(names), n_frames), np.nan)
    for i, shape in enumerate(shapes):
        times[i, :shape.frames] = (
            reader.times(i) if time_interval is None
            else time_interval * np.arange(shape.frames))

    experiment = Experiment(
        folder, names, channels, parse_id(origin), creator or getuser(),
        float(pixel_size), Transform(flipud=bool(flipud), rotation=rotation),
        source,
        {'acqFile': origin, 'date': date,
         'originalPosNames': list(reader.positions),
         'acq': {'channels': {'names': channels,
                              'zsect': [int(n_z > 1)] * len(channels)},
                 'zsections': {'sections': n_z}}},
        times if np.isfinite(times).any() else None, bool(len(templates)),
        [np.asarray(template) for template in templates],
        trap_channel=trap_channel if len(templates) else None,
        to_process=np.arange(n_frames),
        groups={name: sorted(group) for name, group
                in (groups or {}).items()})

    folder.mkdir(parents=True, exist_ok=True)
    with protocol(experiment, 'creating new experiment', Images=origin,
                  Save_folder=folder, Pixel_size=experiment.pixel_size,
                  Image_flip=experiment.transform.flipud,
                  Image_rotation=rotation, Traps_present=experiment.has_traps,
                  Trap_template_channel=channels[trap_channel]
                  if experiment.has_traps else None):
        for name, shape in zip(names, shapes):
            blank = np.zeros((shape.rows, shape.columns, 1), dtype='uint8')
            image_shape = transform_image(
                blank, experiment.transform).shape[:2]
            position = Position(
                name, image_shape,
                odd_shape(templates[0]) if len(templates) else image_shape,
                np.zeros((shape.frames, 0, 2)),
                np.zeros(shape.frames, dtype=bool), np.arange(shape.frames),
                [], experiment.has_traps)
            if not experiment.has_traps:
                position.centres = np.tile(
                    (np.array(image_shape) - 1) / 2, (shape.frames, 1, 1))
                clear_cells(position)
            experiment.save_position(position)
        # Last, so that an incomplete experiment cannot be opened
        experiment.save()
    return experiment
