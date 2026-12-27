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
"""Access to the nested arrays returned by `scipy.io.loadmat`"""
import numpy as np
from scipy.sparse import issparse


class Struct:
    """One element of a struct array, recording which fields are used

    Missing and empty fields are equivalent, since Matlab adds a field to every
    element of a struct array whenever it is added to one.
    """

    def __init__(self, record):
        self._record = record
        self._unused = dict.fromkeys(record.dtype.names or ())

    def get(self, name, default=None):
        """Array for a field, or default if missing or empty"""
        self._unused.pop(name, None)
        if name not in (self._record.dtype.names or ()):
            return default
        value = self._record[name]
        return default if is_empty(value) else value

    def items(self):
        """Names and arrays for all fields"""
        return [(name, self._record[name])
                for name in self._record.dtype.names or ()]

    def ignore(self, *names):
        for name in names:
            self._unused.pop(name, None)

    def scalar(self, name, default=None):
        value = self.get(name)
        return default if value is None else np.ravel(value)[0].item()

    def vector(self, name, dtype=float):
        value = self.get(name)
        return (np.zeros(0, dtype) if value is None
                else dense(value).ravel().astype(dtype))

    def text(self, name, default=''):
        value = self.get(name)
        return default if value is None else str(to_python(value)).strip()

    def texts(self, name):
        value = self.get(name)
        if value is None:
            return []
        if value.dtype.kind == 'U':
            return [str(row) for row in value.ravel()]
        return [str(to_python(item) or '') for item in value.ravel()]

    def structs(self, name):
        value = self.get(name)
        return [] if value is None else structs(value)

    def struct(self, name):
        """The first element, or an empty struct"""
        return next(iter(self.structs(name)), EMPTY)

    def python(self, name, default=None):
        value = self.get(name)
        return default if value is None else to_python(value)

    def unused(self):
        """Fields that have values but have not been accessed"""
        return {name: to_python(self._record[name]) for name in self._unused
                if not is_empty(self._record[name])}


def is_empty(value):
    if issparse(value):
        return value.nnz == 0
    return value.size == 0 or (
        value.dtype == object and value.dtype.names is None
        and all(isinstance(v, np.ndarray) and is_empty(v)
                for v in value.ravel()))


def structs(value):
    return ([Struct(record) for record in value.ravel()]
            if value.dtype.names else [])


EMPTY = Struct(np.zeros(1, dtype=[('class_', object)])[0])
EMPTY.ignore('class_')


def dense(value):
    return value.toarray() if issparse(value) else value


def to_python(value):
    """Convert to dicts, lists, arrays and scalars

    Vectors lose their orientation, and empty values become None.
    """
    value = dense(value)
    if not isinstance(value, np.ndarray):
        return value
    if value.dtype.names is not None:
        items = [{name: to_python(record[name]) for name in value.dtype.names}
                 for record in value.ravel()]
        return items[0] if len(items) == 1 else items
    if value.size == 0:
        return None
    if value.dtype == object:
        return [to_python(item) for item in value.ravel()]
    if value.size == 1:
        return value.item()
    if value.dtype.kind == 'U':
        return [str(item) for item in value.ravel()]
    return value.ravel() if max(value.shape) == value.size else value
