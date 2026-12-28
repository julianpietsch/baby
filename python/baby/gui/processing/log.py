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
"""Record of the processing of an experiment"""
import time
import traceback
from contextlib import contextmanager
from datetime import datetime

import numpy as np


def _elapsed(seconds):
    if seconds < 60:
        return '{:.0f} secs'.format(seconds)
    if seconds < 3600:
        return '{:.1f} mins'.format(seconds / 60)
    return '{:.1f} hours'.format(seconds / 3600)


def _text(value):
    if isinstance(value, (bool, np.bool_)):
        return 'yes' if value else 'no'
    return str(value)


class Log:
    """Adds lines to the file `log.txt` in the folder of an experiment"""

    def __init__(self, folder):
        self.path = folder / 'log.txt'

    def write(self, text):
        with open(self.path, 'a', encoding='utf-8') as file:
            file.write(text)

    def message(self, text):
        self.write('{:%d-%b-%Y %H:%M:%S}\t{}\n'.format(datetime.now(), text))

    def position(self, index, name):
        self.message('Processing position {} ({})'.format(index + 1, name))


@contextmanager
def protocol(experiment, name, **parameters):
    """Log the start and outcome of processing, in the same form as Matlab

    Stopping a generator early, within which this is used, is logged as being
    cancelled.

    Args:
        experiment: The experiment, whose folder must already exist.
        name: What is being done, for example 'selecting traps'.
        parameters: Any settings to record, with underscores for spaces.
    """
    log, start = Log(experiment.folder), time.monotonic()

    def finish(text):
        log.message(text.format(name, _elapsed(time.monotonic() - start)))
        log.write('-' * 21 + '\n')

    log.write('\n\n' + '=' * 21 + '\n')
    log.message('Start {}{}'.format(
        name, ' using parameters:' if parameters else '...'))
    for key, value in parameters.items():
        log.write('{}: {}\n'.format(key.replace('_', ' '), _text(value)))
    try:
        yield log
    except (GeneratorExit, KeyboardInterrupt):
        finish('{} was cancelled by user after {}.')
        raise
    except Exception:
        log.write(traceback.format_exc())
        finish('{} terminated with an error after {}.')
        raise
    finish('Successfully completed {} in {}.')
