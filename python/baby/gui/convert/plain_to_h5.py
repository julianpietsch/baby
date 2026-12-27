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
"""Convert plain structs from Matlab experiments to the HDF5 format

Anything without an equivalent goes in the `legacy` attribute of the experiment
or position, or is counted in the report.
"""
import re
import shutil
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
from scipy.io import loadmat
from scipy.sparse import coo_matrix

from baby.errors import BadFile

from ..model import (BudProbs, Cell, Experiment, Position, Transform, Trap,
                     outlines)
from ..model.store import atomic_write, put, put_tree
from .structs import EMPTY, dense, is_empty, structs, to_python

COUNTS = ('cells', 'tracks', 'mothers', 'selected', 'original cells',
          'marks')


class Report:
    """Collects messages, and counts of items before and after conversion"""

    def __init__(self):
        self.messages = Counter()
        self.before = Counter()
        self.after = Counter()

    def note(self, message, n=1):
        self.messages[message] += n

    @property
    def matches(self):
        return all(self.before[key] == self.after[key] for key in COUNTS)

    def __str__(self):
        lines = ['{:<16}{:>12}{:>12}'.format('', 'Matlab', 'converted')]
        for key in COUNTS:
            lines.append('{:<16}{:>12}{:>12}{}'.format(
                key, self.before[key], self.after[key],
                '' if self.before[key] == self.after[key] else '  DIFFERENT'))
        if self.messages:
            lines += ['', 'Notes:']
            lines += ['- {}{}'.format(message, ' (x{})'.format(n) if n > 1
                                      else '')
                      for message, n in self.messages.items()]
        return '\n'.join(lines) + '\n'


def load_plain(path, name):
    # Without `mat_dtype`, whole numbers are returned as small integers
    data = loadmat(path, mat_dtype=True)
    if name not in data or not data[name].dtype.names:
        raise BadFile('{} does not contain a {}'.format(path, name))
    return structs(data[name])[0], data


# Helpers

def shape_tuple(vector):
    return tuple(int(n) for n in vector) if len(vector) == 2 else None


def indices(vector):
    """Convert from 1-based to 0-based"""
    return np.asarray(vector, dtype=int) - 1


def from_datenum(datenum):
    """Local time in seconds since 1970, or NaN if missing"""
    return np.nan if datenum is None else (datenum - 719529) * 86400


def entries(matrix, n_rows, report, kind):
    """0-based row, 1-based column and value of non-zero matrix entries"""
    if matrix is None:
        return []
    matrix = coo_matrix(matrix)
    found = [(int(i), int(j) + 1, int(v)) for i, j, v
             in zip(matrix.row, matrix.col, matrix.data) if v]
    report.before[kind] += len(found)
    valid = [entry for entry in found if entry[0] < n_rows]
    if len(valid) < len(found):
        report.note('Dropped {} for traps that do not exist'.format(kind),
                    len(found) - len(valid))
    return valid


def get_transform(source, report):
    offsets = source.get('offset')
    offsets = (np.zeros((0, 2)) if offsets is None
               else dense(offsets).reshape(-1, 2)[:, ::-1].astype(float))
    fields, field_offsets = {}, {}
    for name, target in (('BackgroundCorrection', fields),
                         ('BackgroundOffset', field_offsets)):
        value = source.get(name)
        if value is not None and value.dtype == object:
            target.update((i, dense(item)) for i, item
                          in enumerate(value.ravel()) if not is_empty(item))
    return Transform(
        raw_shape=shape_tuple(source.vector('rawImSize')),
        scaled_shape=shape_tuple(source.vector('scaledImSize')),
        flipud=bool(source.scalar('image_flipud', False)),
        rotation=float(source.scalar('image_rotation', 0.)),
        offsets=offsets, flat_fields=fields,
        flat_field_offsets={i: float(np.ravel(value)[0])
                            for i, value in field_offsets.items()})


# Cells

class CellConverter:
    """Converts cells, checking outlines against those saved by Matlab"""

    FIELDS = {'cellCenter', 'cellRadius', 'segmented', 'cellRadii',
              'cellAngle', 'modifiedon', 'autogen', 'focusStack',
              'outline_error'}

    def __init__(self, shape, report):
        self.shape = shape
        self.report = report
        self.cartesian = False  # most recent match, so tried first

    def __call__(self, source):
        pixels = self.saved_pixels(source.get('segmented'))
        radii = source.vector('cellRadii')
        centre = source.vector('cellCenter')
        angles = np.pi / 2 - source.vector('cellAngle')
        if len(radii) == 0 or len(radii) != len(angles) or len(centre) != 2:
            # Imported masks do not have knots, and swap the centre axes
            self.report.note('Cells without knots; kept outline pixels')
            radii = angles = np.zeros(0)
            centre = (np.mean(np.unravel_index(pixels, self.shape), axis=1)
                      if len(pixels) else np.full(2, np.nan))
        else:
            centre = centre[::-1] - 1
            pixels = self.match(centre, radii, angles, pixels)
        for name in source.unused():
            if name not in self.FIELDS:
                self.report.note('Dropped cell field "{}"'.format(name))
        focus = source.scalar('focusStack')
        return Cell(
            centre=centre, radii=radii, angles=angles,
            cartesian=self.cartesian, pixels=pixels,
            autogen=bool(source.scalar('autogen', False)),
            modified=from_datenum(source.scalar('modifiedon')),
            focus=np.nan if focus is None else focus - 1)

    def saved_pixels(self, segmented):
        if segmented is None:
            return np.zeros(0, dtype=int)
        rows, cols = segmented.nonzero()
        if segmented.shape != tuple(self.shape):
            self.report.note('Outlines cropped to the trap size')
            inside = (rows < self.shape[0]) & (cols < self.shape[1])
            rows, cols = rows[inside], cols[inside]
        return np.sort(rows.astype(int) * self.shape[1] + cols)

    def match(self, centre, radii, angles, pixels):
        """Find the spline that gives the saved pixels

        Returns:
            None if they are reproduced exactly, otherwise the saved pixels.
        """
        overlap = {}
        for cartesian in (self.cartesian, not self.cartesian):
            try:
                drawn = outlines.rasterise(centre, radii, angles, self.shape,
                                           cartesian)
            except (ValueError, TypeError):
                continue
            if np.array_equal(drawn, pixels):
                self.cartesian = cartesian
                self.report.note('Outlines reproduced exactly from knots')
                return None
            overlap[cartesian] = len(np.intersect1d(drawn, pixels,
                                                    assume_unique=True))
        if len(pixels) and overlap:
            self.cartesian = max(overlap, key=overlap.get)
        self.report.note('Outlines not reproduced exactly; kept their pixels')
        return pixels

    def frame(self, cells, labels, kind='cells'):
        """Convert parallel lists of cells and labels to a dict"""
        self.report.before[kind] += int(np.count_nonzero(labels))
        converted = {}
        for cell, label in zip(cells, labels.tolist()):
            if label <= 0:
                continue
            if label in converted:
                self.report.note('Dropped cell with a duplicate label')
                continue
            converted[label] = self(cell)
        return converted


def convert_trap_frame(info, tp, trap, converter):
    """Convert `trapInfo` for one trap and frame"""
    report = converter.report
    labels = info.vector('cellLabel', int)
    sources = info.structs('cell')
    # Traps without cells have a single blank cell
    unlabelled = sum(source.get('cellCenter') is not None
                     for source in sources[np.count_nonzero(labels):])
    if unlabelled:
        report.note('Dropped cells without a label', unlabelled)
    if labels.any():
        cells = converter.frame(sources, labels)
        if cells:
            n = len(labels)
            aligned = n == len(cells)
            ellipses = info.get('ellipseDims')
            volumes = info.vector('cellVolumes')
            probs = info.get('baProbs')
            extra = {label: {} for label in cells}
            for name, value, ok in (
                    ('ellipseDims', ellipses,
                     ellipses is not None and ellipses.shape == (n, 2)),
                    ('cellVolumes', volumes if len(volumes) else None,
                     len(volumes) == n),
                    ('baProbs', probs,
                     probs is not None and probs.shape == (n, n))):
                if value is None:
                    continue
                if not (ok and aligned):
                    report.note('Dropped {} that did not match the number of '
                                'cells'.format(name))
                elif name == 'baProbs':
                    trap.bud_probs[tp] = BudProbs(labels, value.astype('f4'))
                else:
                    key = 'ellipse' if name == 'ellipseDims' else 'volume'
                    for label, item in zip(labels.tolist(), value.tolist()):
                        extra[label][key] = (tuple(item) if key == 'ellipse'
                                             else item)
            trap.cells[tp] = {label: replace(cell, **extra[label])
                              for label, cell in cells.items()}

    # An empty original is only distinguishable from none by `modifiedon`
    modified = info.scalar('modifiedon')
    original = info.structs('cellOriginal')
    original_labels = info.vector('cellLabelOriginal', int)
    if modified is not None:
        trap.modified[tp] = from_datenum(modified)
    if modified is not None or original_labels.any():
        trap.original[tp] = converter.frame(original, original_labels,
                                            'original cells')
    error = info.python('error')
    if error is not None:
        trap.errors[tp] = str(error)
    info.ignore('segCenters', 'cellsPresent')
    for name in info.unused():
        report.note('Dropped trap field "{}"'.format(name))


# Positions

def convert_position(source, name, report, default_transform=None,
                     templates=None):
    timepoints = source.structs('cTimepoint')
    n_frames = len(timepoints)
    to_process = indices(source.vector('timepointsToProcess', int))
    if len(to_process) == 0:
        to_process = np.arange(n_frames)
    processed = np.zeros(n_frames, dtype=bool)
    flags = source.vector('timepointsProcessed', bool)[:n_frames]
    processed[:len(flags)] = flags

    locations = [tp.structs('trapLocations') for tp in timepoints]
    infos = [tp.structs('trapInfo') for tp in timepoints]
    n_traps = max(map(len, locations + infos), default=0)

    template = source.struct('trapTemplates').get('positiveExamples')
    template = templates[0] if template is None and templates else template
    has_traps = source.scalar('trapsPresent')
    has_traps = template is not None if has_traps is None else bool(has_traps)
    image_shape = (shape_tuple(source.vector('imSize'))
                   or shape_tuple(source.vector('scaledImSize'))
                   or shape_tuple(source.vector('rawImSize')))
    if has_traps and template is not None:
        # Always odd, so that traps have a central pixel
        trap_shape = tuple(2 * (n // 2) + 1 for n in template.shape[:2])
    else:
        trap_shape = image_shape
    saved = next((cell.get('segmented').shape for info in infos
                  for trap in info for cell in trap.structs('cell')
                  if cell.get('segmented') is not None), None)
    if trap_shape is None or image_shape is None:
        if saved is None and trap_shape is None:
            raise BadFile('Unknown image size for position ' + name)
        report.note('Image size missing; used the size of the outlines')
        trap_shape = trap_shape or saved
        image_shape = image_shape or trap_shape
    elif saved is not None and tuple(saved) != trap_shape:
        report.note('Trap size taken from outlines, not the template')
        trap_shape = tuple(saved)

    centres = np.full((n_frames, n_traps, 2), np.nan)
    if has_traps:
        for tp, traps in enumerate(locations):
            for i, trap in enumerate(traps):
                x, y = trap.scalar('xcenter'), trap.scalar('ycenter')
                if x is not None and y is not None:
                    centres[tp, i] = y - 1, x - 1

    traps = [Trap() for _ in range(n_traps)]
    converter = CellConverter(trap_shape, report)
    for tp, info in enumerate(infos):
        for trap, trap_info in zip(traps, info):
            convert_trap_frame(trap_info, tp, trap, converter)
    report.before['tracks'] += len({
        (i, label) for info in infos for i, trap in enumerate(info)
        for label in trap.vector('cellLabel', int).tolist() if label > 0})
    for i, daughter, mother in entries(source.get('cellMothers'), n_traps,
                                       report, 'mothers'):
        traps[i].mothers[daughter] = mother
    for i, label, _ in entries(source.get('cellsToPlot'), n_traps, report,
                               'selected'):
        traps[i].selected.add(label)

    transform = get_transform(source, report)
    if default_transform is not None and transform.same_as(default_transform):
        transform = None

    files = [tp.texts('filename') for tp in timepoints]
    for tp in timepoints:
        tp.ignore('trapMaxCell')
        for field in tp.unused():
            report.note('Dropped time point field "{}"'.format(field))

    source.ignore(  # held by the experiment, or saved separately
        'class_', 'metadata', 'pixelSize', 'channelNames', 'extractedData',
        'extractionParameters', 'babyBrain_val', 'trapTemplateChannel',
        'timelapseDir', 'trapTemplates')
    legacy = source.unused()
    for field in legacy:
        report.note('Kept unused position field "{}"'.format(field))
    return Position(
        name=name, image_shape=image_shape, trap_shape=trap_shape,
        centres=centres, processed=processed, to_process=to_process,
        traps=traps, has_traps=has_traps,
        files=files if any(files) else [], transform=transform, legacy=legacy)


def count(position, counts):
    for trap in position.traps:
        counts['cells'] += sum(map(len, trap.cells.values()))
        counts['original cells'] += sum(map(len, trap.original.values()))
        counts['tracks'] += len(trap.labels)
        counts['mothers'] += len(trap.mothers)
        counts['selected'] += len(trap.selected)


# Extracted data

INDEX_FIELDS = {'trapNum': 'trap', 'cellNum': 'label', 'posNum': 'position',
                'trapWiseTrapNum': 'trapwise_trap',
                'trapWisePosNum': 'trapwise_position'}


def convert_extracted(channels, path):
    """Save `extractedData` or `cellInf`, with one group per channel

    Values are unchanged: 0 is used for missing cells and coordinates start
    from 1. Only the indices of positions and traps now start from 0.
    """
    with atomic_write(path, 'extracted') as f:
        f.attrs['source'] = 'matlab'
        for i, channel in enumerate(channels):
            channel.ignore('class_')
            group = f.create_group('channels/{}'.format(i))
            for name, value in channel.unused().items():
                matrix = dense(channel.get(name))
                if name in INDEX_FIELDS:
                    if i == 0:
                        put(f, 'index/' + INDEX_FIELDS[name],
                            matrix.ravel().astype(int) - (name != 'cellNum'))
                elif matrix.dtype.kind in 'biuf':
                    put(group, name, matrix)
                else:
                    put_tree(group, name, value)


# Experiments

def relative_to(path, root):
    """Path relative to root if inside it, using either type of separator"""
    windows = '\\' in path + root or re.match('[A-Za-z]:', path)
    kind = PureWindowsPath if windows else PurePosixPath
    try:
        return kind(path).relative_to(kind(root)).as_posix()
    except ValueError:
        return path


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


def get_times(metadata, positions):
    """Extract times for each position, as for the Matlab property posTimes"""
    if metadata.get('posTimes') is not None:
        times = np.atleast_2d(metadata.pop('posTimes'))
    elif metadata.get('logTimes') is not None:
        times = np.atleast_2d(metadata['logTimes'])
        names = metadata.get('logPosNames') or []
        names = [names] if isinstance(names, str) else names
        if sorted(names) == sorted(positions):
            times = times[[names.index(name) for name in positions]]
    else:
        return None
    if len(times) == 1:
        times = np.repeat(times, max(len(positions), 1), axis=0)
    elif len(positions) == 1 and times.shape[1] == 1:
        times = times.T
    return times.astype(float)


def get_segmentation(brain):
    config = brain.struct('config_val')

    def setting(name):
        return config.python(name + '_val', config.python(name))

    settings = {name: setting(name) for name in
                ('modelset', 'camera', 'channel', 'zoom', 'nstacks')}
    zstacks = setting('zstacks')
    if zstacks is not None:  # saved within a cell array
        settings['zstacks'] = indices(np.ravel(zstacks)).tolist()
    settings['channel_map'] = brain.python('channelMap')
    return {name: value for name, value in settings.items()
            if value is not None}


def get_source(source, kind, positions):
    root = source.python('rootFolder')
    settings = {'type': kind, 'root': root}
    if kind == 'bioformats':
        files = source.python('posImgFiles') or []
        if files and isinstance(files[0], list):
            files = files[0]  # the same files are stacked for all positions
        settings['files'] = files
        settings['series'] = indices(
            source.vector('posImgIndices', int)).tolist()
        stacking = source.struct('stackingArgs')
        settings['stack_along'] = stacking.text('StackAlong') or None
        settings['positions_per_stack'] = (
            stacking.scalar('PosesPerStack') or None)
    elif kind == 'fileseries':
        arguments = source.get('readerArgs')
        if arguments is not None:
            names, values = arguments.reshape(2, -1)
            settings['reader'] = {str(to_python(name)): to_python(value)
                                  for name, value in zip(names, values)}
    return settings


def convert_experiment(folder, destination, suffix='', log=print):
    """Convert all plain .mat files for an experiment

    Args:
        folder: Folder with the output of `mat_to_plain.py`.
        destination: Folder for the converted experiment.
        suffix: Suffix of the file names, for experiments from OMERO.
        log: Function to call with progress messages.

    Returns:
        A tuple of the converted `Experiment` and a `Report`.
    """
    folder, report = Path(folder), Report()
    source, variables = load_plain(
        folder / 'cExperiment{}.mat'.format(suffix), 'cExperiment')

    class_name = source.text('class_')
    kind = re.sub('^(babyExperiment|experimentTracking)', '',
                  class_name).lower() or 'folder'
    if kind == 'omero':
        report.note('Images are on OMERO, which is not yet supported')
    positions = source.texts('dirs')

    templates = source.struct('trapTemplates')
    positive = templates.get('positiveExamples')
    if positive is None and 'cCellVision' in variables:  # from DISCO
        found = structs(variables['cCellVision'])
        trap = (found[0] if found else EMPTY).struct('cTrap')
        first, second = trap.get('trap1'), trap.get('trap2')
        if first is not None:
            positive = (first if second is None or np.array_equal(first, second)
                        else np.dstack([first, second]))

    def split(images):
        return ([] if images is None
                else list(np.moveaxis(np.atleast_3d(images), 2, 0)))

    metadata = source.python('metadata', {})
    acquisition = metadata.get('acqFile')
    has_traps = source.scalar('trapsPresent')
    trap_channel = source.scalar('trapTemplateChannel')
    experiment = Experiment(
        folder=destination, positions=positions,
        channels=source.texts('channelNames'),
        id=source.text('id_val') or (parse_id(acquisition)
                                     if isinstance(acquisition, str) else ''),
        creator=source.text('creator'),
        pixel_size=source.scalar('pixelSize'),
        source=get_source(source, kind, positions),
        metadata=metadata, times=get_times(metadata, positions),
        has_traps=(positive is not None if has_traps is None
                   else bool(has_traps)),
        trap_templates=split(positive),
        negative_trap_templates=split(templates.get('negativeExamples')),
        trap_channel=None if trap_channel is None else int(trap_channel) - 1,
        to_process=indices(source.vector('timepointsToProcess', int)),
        segmentation=get_segmentation(source.struct('babyBrain_val')),
        selection=source.python('cellAutoSelectParams', {}))
    for name, flags in (('traps_tracked', 'posTrapsTracked'),
                        ('segmented', 'posSegmented'),
                        ('tracked', 'posTracked')):
        flags = source.vector(flags, bool)[:len(positions)]
        getattr(experiment, name)[:len(flags)] = flags
    groups = source.python('chamberMap') or {}
    experiment.groups = {
        name: indices(np.atleast_1d(value)).tolist()
        for name, value in groups.items() if value is not None}

    marks = {}
    for name, value in source.struct('marks').items():
        marks[name] = [item.reshape(-1, 2).astype(int)
                       for item in value.ravel()] if value.size else []
    experiment.marks = {name: set() for name in marks}

    first = None
    position_folders = {}
    for i, name in enumerate(positions):
        path = folder / '{}cTimelapse{}.mat'.format(name, suffix)
        if not path.is_file():
            report.note('No file for position {}'.format(name))
            continue
        log('Converting {} ({} of {})'.format(name, i + 1, len(positions)))
        timelapse, _ = load_plain(path, 'cTimelapse')

        if first is None:
            first = timelapse
            experiment.transform = get_transform(timelapse, report)
            if not experiment.channels:
                experiment.channels = timelapse.texts('channelNames')
            if experiment.pixel_size is None:
                experiment.pixel_size = timelapse.scalar('pixelSize')
            if not len(experiment.to_process):
                experiment.to_process = indices(
                    timelapse.vector('timepointsToProcess', int))
            settings = timelapse.struct('extractionParameters')
            experiment.extraction = {
                'function': settings.text('extractFunction'),
                'parameters': settings.python('functionParameters')}
        elif timelapse.scalar('pixelSize') != first.scalar('pixelSize'):
            report.note('Pixel size of position {} is {}'.format(
                name, timelapse.scalar('pixelSize')))

        position = convert_position(timelapse, name, report,
                                    experiment.transform,
                                    experiment.trap_templates)
        experiment.save_position(position)
        count(experiment.load_position(name), report.after)

        if kind == 'folder':
            position_folders[name] = relative_to(
                timelapse.text('timelapseDir'), experiment.source['root']
                or '')
        extracted = timelapse.structs('extractedData')
        if extracted:
            convert_extracted(extracted,
                              experiment.position_file(name, 'extracted'))

        # Matlab indexes marks by processed frame, not by raw frame
        for mark, by_position in marks.items():
            for trap, tp in (by_position[i] if i < len(by_position) else ()):
                report.before['marks'] += 1
                if 0 < tp <= len(position.frames):
                    experiment.marks[mark].add(
                        (i, int(trap) - 1, int(position.frames[tp - 1])))
                else:
                    report.note('Dropped mark for a frame that does not exist')
    if position_folders:
        experiment.source['folders'] = position_folders

    compiled = source.structs('cellInf')
    if compiled:
        convert_extracted(compiled, experiment.folder / 'compiled.h5')

    source.ignore('class_', 'saveFolder', 'cellsToPlot', 'shouldLog',
                  'clearOldTrapInfo', 'trackTrapsOverwrite', 'imcache_val',
                  'babyBrain_val', 'image_flipud', 'image_rotation', 'marks',
                  'trapTemplates', 'cellInf')
    experiment.legacy = source.unused()
    for name in experiment.legacy:
        report.note('Kept unused experiment field "{}"'.format(name))
    experiment.save()
    report.after['marks'] = sum(
        map(len, Experiment.load(destination).marks.values()))
    return experiment, report


def copy_other_files(source, destination, suffix=''):
    """Copy the log and compiled growth rates"""
    log = Path(source) / 'cExperiment_log_{}.txt'.format(suffix.lstrip('_'))
    if log.is_file():
        shutil.copyfile(log, Path(destination) / 'log.txt')
    for path in Path(source).glob('chamberResults_*.h5'):
        shutil.copyfile(path, Path(destination) / path.name)
