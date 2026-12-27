# /// script
# requires-python = ">=3.11"
# dependencies = ["mat-io==1.0.2"]
# ///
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
"""Synthetic files with the same structure as those of the Matlab GUI

`write_plain` saves the output expected from `mat_to_plain.py`. When run as a
script using `uv`, this file saves equivalent Matlab objects.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat
from scipy.sparse import csc_matrix

DATA = Path(__file__).parent / 'gui-data'
SHAPE = (41, 39)
EMPTY = np.zeros((0, 0))
ACQ_FILE = ('C:\\AcquisitionDataRobin\\Swain Lab\\Ada\\RAW DATA\\2016\\Mar\\'
            '07-Mar-2016\\growth00\\growthAcq.txt')


def struct_array(items):
    names = list(dict.fromkeys(name for item in items for name in item))
    array = np.empty((1, len(items)), dtype=[(name, object) for name in names])
    for i, item in enumerate(items):
        for name in names:
            array[name][0, i] = item.get(name, EMPTY)
    return array


def cell_array(items, shape=None):
    array = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        array[i] = item
    return array.reshape(shape or (1, -1))


def reference_outlines():
    path = DATA / 'matlab-outlines.npz'
    with np.load(path) as f:
        data = dict(f)
    stops = np.cumsum(data['n_knots'])
    n = len(stops)
    shape = (n, *data['shape'])
    masks = {name: np.unpackbits(data[name], count=np.prod(shape))
             .reshape(shape).astype(bool) for name in ('radial', 'cartesian')}
    return [dict(centre=data['centres'][i],
                 radii=data['radii'][stop - data['n_knots'][i]:stop],
                 angles=data['angles'][stop - data['n_knots'][i]:stop],
                 radial=masks['radial'][i], cartesian=masks['cartesian'][i])
            for i, stop in enumerate(stops)]


# Use outlines small enough to fit in a trap with their centre moved
OUTLINES = [o for o in reference_outlines() if o['radii'].max() < 15]
SHIFT = np.array([20, 20])


def matlab_cell(i, kind='radial', **extra):
    outline = OUTLINES[i]
    move = SHIFT - np.floor(outline['centre']).astype(int)
    rows, cols = np.nonzero(outline[kind])
    segmented = np.zeros(SHAPE, dtype=bool)
    segmented[rows + move[0], cols + move[1]] = True
    row, col = outline['centre'] + move
    return {'cellCenter': np.array([[col + 1, row + 1]]),
            'cellRadius': outline['radii'].mean(keepdims=True)[None],
            'segmented': csc_matrix(segmented),
            'cellRadii': outline['radii'][None],
            'cellAngle': np.pi / 2 - outline['angles'][None], **extra}


def trap_info(cells=(), labels=(), **extra):
    template = {'cellCenter': EMPTY, 'cellRadius': EMPTY, 'segmented': EMPTY}
    return {'segCenters': csc_matrix(SHAPE, dtype=bool),
            'cell': struct_array(list(cells) or [template]),
            'cellsPresent': np.array([[float(len(cells) > 0)]]),
            'cellLabel': (np.array([labels], dtype='uint16') if labels
                          else EMPTY), **extra}


def timelapse():
    altered = matlab_cell(5)
    pixels = altered['segmented'].toarray()
    pixels[0, 0] = True
    altered['segmented'] = csc_matrix(pixels)
    mask_only = matlab_cell(6)
    mask_only['cellRadii'] = mask_only['cellAngle'] = EMPTY

    frames = [
        # Not processed
        [trap_info(), trap_info()],
        [trap_info([matlab_cell(0), matlab_cell(1)], [2, 1],
                   ellipseDims=np.array([[9., 8.], [7., 6.]]),
                   cellVolumes=np.array([[100., 200.]]),
                   baProbs=np.array([[0., .1], [.9, 0.]], dtype='float32')),
         trap_info()],
        # An edited frame with ellipses that no longer match
        [trap_info([matlab_cell(2, autogen=np.array([[True]]),
                                modifiedon=np.array([[736396.5]])),
                    matlab_cell(3, 'cartesian'), matlab_cell(4)], [1, 2, 3],
                   ellipseDims=np.array([[9., 8.]]),
                   modifiedon=np.array([[736396.5]]),
                   cellOriginal=struct_array([matlab_cell(3)]),
                   cellLabelOriginal=np.array([[2]], dtype='uint16')),
         trap_info([matlab_cell(0, focusStack=np.array([[2.5]]))], [1])],
        [trap_info([altered, mask_only], [1, 3]),
         trap_info(modifiedon=np.array([[736396.75]]))],
    ]
    locations = struct_array([
        {'xcenter': np.array([[100.]]), 'ycenter': np.array([[50.]])},
        {'xcenter': np.array([[200.]]), 'ycenter': np.array([[150.]])}])
    mothers = np.zeros((100, 1000))
    mothers[0, 2 - 1] = 1
    mothers[0, 3 - 1] = 1
    selected = np.zeros((100, 1000), dtype=bool)
    selected[1, 1 - 1] = True
    size = np.array([[400., 300.]])
    return {
        'class_': 'babyTimelapse',
        'timelapseDir': 'D:\\images\\growth\\pos1',
        'cTimepoint': struct_array([
            {'filename': cell_array(['growth_{:06d}_BF.png'.format(tp + 1)]),
             'trapLocations': locations, 'trapInfo': struct_array(traps)}
            for tp, traps in enumerate(frames)]),
        'pixelSize': np.array([[.263]]),
        'image_flipud': np.array([[False]]),
        'image_rotation': np.array([[90.]]),
        'rawImSize': size[:, ::-1], 'scaledImSize': size[:, ::-1],
        'imSize': size,
        'trapsPresent': np.array([[True]]),
        'trapTemplates': struct_array([
            {'positiveExamples': np.ones((SHAPE[0], SHAPE[1] - 1))}]),
        'cellsToPlot': csc_matrix(selected),
        'cellMothers': csc_matrix(mothers),
        'timepointsProcessed': np.array([[False, True, True, True]]),
        'timepointsToProcess': np.array([[2., 3., 4.]]),
        'channelNames': cell_array(['Brightfield', 'GFP']),
        'offset': np.array([[0., 0.], [3., -2.]]),
        'BackgroundCorrection': cell_array([EMPTY, np.full((300, 400), 1.5)]),
        'BackgroundOffset': cell_array([EMPTY, np.array([[100.]])]),
        'extractionParameters': struct_array([
            {'extractFunction': 'extractCellDataStandardParfor',
             'functionParameters': struct_array([
                 {'type': 'max', 'channels': 'all'}])}]),
        'extractedData': struct_array([
            {'trapNum': np.array([[1., 2.]]), 'cellNum': np.array([[1., 1.]]),
             'area': csc_matrix(np.arange(8.).reshape(2, 4))}]),
        'metadata': EMPTY,
    }


def experiment():
    marks = np.array([[1, 1], [2, 3]], dtype='uint16')
    return {
        'class_': 'babyExperiment', 'id_val': '',
        'rootFolder': 'D:\\images\\growth', 'saveFolder': 'D:\\saved',
        'creator': 'ada\n',
        'dirs': cell_array(['pos1', 'pos2']),
        'posTrapsTracked': np.array([[True, True]]),
        'posSegmented': np.array([[True, False]]),
        'posTracked': np.array([[True, False]]),
        'channelNames': cell_array(['Brightfield', 'GFP']),
        'pixelSize': np.array([[.263]]),
        'timepointsToProcess': np.array([[2., 3., 4.]]),
        'trapTemplateChannel': np.array([[1.]]),
        'chamberMap': struct_array([{'wildtype': np.array([[1., 2.]]),
                                     'mutant': np.array([[2.]])}]),
        'marks': struct_array([{'forCuration': cell_array([marks, EMPTY],
                                                          (2, 1))}]),
        'metadata': struct_array([{
            'acqFile': ACQ_FILE,
            'logPosNames': cell_array(['pos2', 'pos1']),
            'logTimes': np.array([[1., 6., 11., 16.], [0., 5., 10., 15.]]),
            'acq': struct_array([{'channels': {
                'class_': 'table',
                'names': cell_array(['Brightfield', 'GFP'], (2, 1)),
                'zsect': np.array([[1.], [0.]])}}])}]),
        'babyBrain_val': {
            'class_': 'BabyBrain', 'config_val': {
                'class_': 'BabyConfig', 'modelset': 'yeast-model',
                'zoom_val': '60x',
                'zstacks_val': cell_array([np.array([[1., 3., 5.]])])}},
    }


def write(folder, save, convert):
    data = {'cExperiment.mat': {'cExperiment': experiment()},
            'pos1cTimelapse.mat': {'cTimelapse': timelapse()},
            'pos2cTimelapse.mat': {'cTimelapse': timelapse()}}
    for name, variables in data.items():
        save(str(Path(folder) / name),
             {key: convert(value) for key, value in variables.items()})


def write_plain(folder, disco=False):
    """Save plain structs, optionally as if from the older DISCO software"""
    def save(path, variables):
        if disco and 'cExperiment' in variables:
            variables['cExperiment']['class_'] = 'experimentTracking'
            variables['cCellVision'] = {'cTrap': {
                'trap1': np.ones(SHAPE), 'trap2': np.zeros(SHAPE)}}
        elif disco:
            variables['cTimelapse']['class_'] = 'timelapseTraps'
            del variables['cTimelapse']['trapTemplates']
            del variables['cTimelapse']['trapsPresent']
        savemat(path, variables, long_field_names=True, oned_as='row')

    write(folder, save, lambda value: value)


def write_objects(folder, version):
    import pandas as pd
    from matio import save_to_mat
    from matio.utils import MatlabOpaque

    def to_objects(value):
        if isinstance(value, dict):
            value = dict(value)
            name = value.pop('class_')
            if name == 'table':
                return pd.DataFrame({
                    key: [item.item() if isinstance(item, np.ndarray)
                          else item for item in column.ravel()]
                    for key, column in value.items()})
            return MatlabOpaque({key: to_objects(item)
                                 for key, item in value.items()}, name)
        if isinstance(value, str):
            return np.array([[value]])
        if isinstance(value, np.ndarray) and value.dtype.hasobject:
            value = value.copy()
            for index in np.ndindex(value.shape):
                if value.dtype.names:
                    for name in value.dtype.names:
                        value[name][index] = to_objects(value[name][index])
                else:
                    value[index] = to_objects(value[index])
        return value

    write(folder, lambda path, variables: save_to_mat(
        path, variables, version=version), to_objects)


if __name__ == '__main__':
    write_objects(*sys.argv[1:])
