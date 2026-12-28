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
"""Finding the images of an experiment, with help from the user if needed"""
from pathlib import Path

from qtpy.QtWidgets import QFileDialog, QMessageBox

from ...errors import BadFile, BadParam, MissingDependency
from ..images import open_images, relocate
from ..images.readers import MissingReader

ERRORS = (OSError, BadFile, BadParam, KeyError, ValueError, MissingDependency)


def _try_images(experiment):
    reader = open_images(experiment)
    try:
        reader.shape(0)  # as some only look for files when used
    except ERRORS:
        reader.close()
        raise
    return reader


def choose_images(parent, experiment):
    """Ask for the folder that has the images, returning None if cancelled"""
    folder = QFileDialog.getExistingDirectory(
        parent, 'Choose the folder of images', str(Path.home()))
    if not folder:
        return None
    source = dict(experiment.source)
    try:
        relocate(experiment, folder)
        reader = _try_images(experiment)
        experiment.save()
        return reader
    except ERRORS as err:
        experiment.source = source
        QMessageBox.critical(parent, 'Images not found', str(err))
        return None


def find_images(parent, experiment, required=False):
    """Open images, asking for their location if they have moved

    Args:
        parent: The parent window.
        experiment: The `Experiment`.
        required: Whether nothing can be done without images.

    Returns:
        A reader, which is a `MissingReader` if the user does not find the
        images, or None if they are required.
    """
    while True:
        try:
            return _try_images(experiment)
        except ERRORS as err:
            error = err
        choice = QMessageBox.question(
            parent, 'Images not found', '{}\n\nChoose the folder that has '
            'the images?{}'.format(
                error, '' if required else ' Otherwise, only images that '
                'have been saved to the local cache can be shown.'))
        if choice != QMessageBox.StandardButton.Yes:
            return None if required else MissingReader()
        reader = choose_images(parent, experiment)
        if reader is not None:
            return reader
