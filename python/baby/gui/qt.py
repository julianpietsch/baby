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
"""Selects the Qt binding (PySide6 or PyQt6) shared by qtpy and pyqtgraph

Everything else in the GUI should import Qt through `qtpy`, and always use
fully scoped enums, e.g., `Qt.AlignmentFlag.AlignLeft`, as PyQt6 requires them.

Set the environment variable `QT_API` to 'pyside6' or 'pyqt6' to choose a
binding. Otherwise PySide6 is preferred if both are installed.
"""
import os
from importlib.util import find_spec

from ..errors import MissingDependency

BINDINGS = {'pyside6': 'PySide6', 'pyqt6': 'PyQt6'}


def select_binding():
    """Return the `QT_API` name of the binding to use"""
    requested = os.environ.get('QT_API', '').lower()
    if requested and requested not in BINDINGS:
        raise MissingDependency(
            "QT_API is '{}', but must be 'pyside6' or 'pyqt6'".format(
                requested))
    candidates = [requested] if requested else list(BINDINGS)
    for api in candidates:
        if find_spec(BINDINGS[api]):
            return api
    raise MissingDependency(
        '{} not found. Try: pip install "baby-seg[gui,{}]"'.format(
            ' or '.join(BINDINGS[api] for api in candidates), candidates[0]))


API = select_binding()
os.environ['QT_API'] = API
os.environ['PYQTGRAPH_QT_LIB'] = BINDINGS[API]

try:
    import pyqtgraph
    import qtpy
except ModuleNotFoundError as err:
    raise MissingDependency(
        '{} not found. Try: pip install "baby-seg[gui,{}]"'.format(
            err.name, API)) from err

if qtpy.API != API:
    # qtpy gives precedence to a binding that was imported earlier
    raise MissingDependency('Cannot use {} as {} is already loaded'.format(
        BINDINGS[API], qtpy.API_NAME))

pyqtgraph.setConfigOptions(imageAxisOrder='row-major')
