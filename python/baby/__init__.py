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
"""Mostly used to access models and model-sets"""
from importlib import import_module

__version__ = 'v0.30.8'

# Loading the brain imports TensorFlow, which is slow and not always needed
# (e.g., by the GUI), so everything below is only imported on first access.
_LAZY_CLASSES = {
    'BabyBrain': 'brain',
    'BabyCrawler': 'crawler',
}

# Modules that can be used as attributes after a bare `import baby`
_LAZY_MODULES = {
    'brain', 'brain_util', 'crawler', 'errors', 'io', 'losses', 'modelsets',
    'morph_thresh_seg', 'preprocessing', 'segmentation', 'tracker', 'utils',
    'volume',
}


def __getattr__(name):
    if name in _LAZY_CLASSES:
        value = getattr(import_module('.' + _LAZY_CLASSES[name], __name__),
                        name)
        globals()[name] = value
        return value
    if name in _LAZY_MODULES:
        if name == 'tracker':
            # Also make `baby.tracker.core` and `baby.tracker.utils` available
            import_module('.tracker.core', __name__)
        return import_module('.' + name, __name__)
    raise AttributeError('module {!r} has no attribute {!r}'.format(
        __name__, name))


def __dir__():
    return sorted(set(globals()) | set(_LAZY_CLASSES) | _LAZY_MODULES)
