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
"""Replace Matlab objects in .mat files with plain structs

Usage: uv run mat_to_plain.py OUTPUT_FOLDER FILE [FILE...]

The output can be read by `scipy.io.loadmat`, whereas objects need `mat-io`.
This must run on its own, since `mat-io` needs a version of numpy that is too
new for TensorFlow. `uv` creates a suitable environment from the header above.

Objects become structs with their class in the field `class_`. Neither Matlab
nor the original class definitions are needed.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matio import load_from_mat
from matio.utils import MatlabContainerMap, MatlabOpaque
from matio.utils.matclass import MatlabCanonicalEmpty, MatlabFunction
from scipy.io import savemat
from scipy.sparse import issparse


def cells(values):
    """A row of a Matlab cell array"""
    array = np.empty((1, len(values)), dtype=object)
    array[0, :] = [plain(value) for value in values]
    return array


def object_to_struct(obj, parents):
    if any(obj is parent for parent in parents):
        return '<{}>'.format(obj.classname)  # avoid infinite recursion
    if not isinstance(obj.properties, dict):
        return '<{}>'.format(obj.classname)
    if set(obj.properties) == {'any'}:  # made by a custom `saveobj`
        value = plain(obj.properties['any'], parents + (obj,))
        return ({'class_': obj.classname, **value} if isinstance(value, dict)
                else {'class_': obj.classname, 'value': value})
    return {'class_': obj.classname,
            **{name: plain(value, parents + (obj,))
               for name, value in obj.properties.items()}}


def plain(value, parents=()):
    if issparse(value) or isinstance(value, (str, bool, int, float)):
        return value
    if value is None or isinstance(value, MatlabCanonicalEmpty):
        return np.zeros((0, 0))
    if isinstance(value, MatlabOpaque):
        return object_to_struct(value, parents)
    if isinstance(value, MatlabFunction):
        try:
            name = value[0, 0]['function_handle'][0, 0]['function'].item()
        except (IndexError, ValueError):
            return ''
        # Anonymous functions have a prefix like 'sf%0'
        return name[name.index('@'):] if name.startswith('sf%') else name
    if isinstance(value, (MatlabContainerMap, dict)):
        return {'class_': 'containers.Map', 'keys': cells(list(value)),
                'values': cells(list(value.values()))}
    if isinstance(value, pd.DataFrame):
        return {'class_': 'table',
                **{str(name): plain(column.to_numpy()[:, None])
                   for name, column in value.items()}}
    if isinstance(value, pd.Categorical):
        value = np.asarray(value, dtype=object)
    if not isinstance(value, np.ndarray):
        return str(value)

    if value.dtype.names:
        converted = np.empty(value.shape, dtype=[(name, object) for name
                                                 in value.dtype.names])
        for name in value.dtype.names:
            source, target = value[name].ravel(), converted[name].reshape(-1)
            for i, item in enumerate(source):
                target[i] = plain(item, parents)
            converted[name] = target.reshape(value.shape)
        return converted
    if value.dtype.kind in 'MmT':  # dates, durations and strings
        value = value.astype(str).astype(object)
    if value.dtype == object:
        converted = np.empty(value.shape, dtype=object)
        flat = [plain(item, parents) for item in value.ravel()]
        for i, item in enumerate(flat):
            converted[np.unravel_index(i, value.shape)] = item
        return converted
    return np.asarray(value)


def convert(path, folder):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        data = load_from_mat(path)
    data = {name: plain(value) for name, value in data.items()
            if not name.startswith('__')}
    savemat(Path(folder) / Path(path).name, data, long_field_names=True,
            do_compression=True, oned_as='row')


if __name__ == '__main__':
    folder, *paths = sys.argv[1:]
    for path in paths:
        print('Reading', Path(path).name, flush=True)
        convert(path, folder)
