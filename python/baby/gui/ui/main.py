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
"""Main application window"""
from pathlib import Path

from qtpy.QtWidgets import (QFileDialog, QMainWindow, QMessageBox,
                            QPushButton, QVBoxLayout, QWidget)

from ...errors import BadFile, BadParam, MissingDependency
from ..images import ImageCache, open_images, relocate
from ..images.readers import MissingReader
from ..model import Experiment
from .curation import CurationWindow

ERRORS = (OSError, BadFile, BadParam, KeyError, ValueError, MissingDependency)


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('BABY')
        self.resize(1000, 700)
        self.curation = None
        button = QPushButton('Curate experiment...')
        button.clicked.connect(self.choose_experiment)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(button)
        layout.addStretch(1)
        self.setCentralWidget(central)

    def choose_experiment(self):
        folder = QFileDialog.getExistingDirectory(
            self, 'Choose the folder of an experiment')
        if folder:
            self.curate(folder)

    def curate(self, folder):
        """Open the curation window, returning False if this fails"""
        if self.curation is not None and self.curation.isVisible():
            if not self.curation.close():
                return False
        reader = None
        try:
            experiment = Experiment.load(folder)
            reader = self._open_images(experiment)
            window = CurationWindow(experiment, ImageCache(experiment, reader))
        except ERRORS as err:
            if reader is not None:
                reader.close()
            QMessageBox.critical(self, 'Curate experiment',
                                 'Cannot open {}: {}'.format(folder, err))
            return False
        window.controls.overview_from_cache.setChecked(
            isinstance(reader, MissingReader))
        self.curation = window
        window.show()
        return True

    @staticmethod
    def _try_images(experiment):
        reader = open_images(experiment)
        try:
            reader.shape(0)  # as some only look for files when used
        except ERRORS:
            reader.close()
            raise
        return reader

    def _open_images(self, experiment):
        """Open images, asking for their location if they have moved"""
        while True:
            try:
                return self._try_images(experiment)
            except ERRORS as err:
                error = err
            choice = QMessageBox.question(
                self, 'Images not found', '{}\n\nChoose the folder that has '
                'the images? Otherwise, only images that have been saved to '
                'the local cache can be shown.'.format(error))
            folder = (QFileDialog.getExistingDirectory(
                self, 'Choose the folder of images', str(Path.home()))
                if choice == QMessageBox.StandardButton.Yes else '')
            if not folder:
                return MissingReader()
            source = dict(experiment.source)
            try:
                relocate(experiment, folder)
                reader = self._try_images(experiment)
                experiment.save()
                return reader
            except ERRORS as err:
                experiment.source = source
                QMessageBox.critical(self, 'Images not found', str(err))

    def closeEvent(self, event):
        if (self.curation is not None and self.curation.isVisible()
                and not self.curation.close()):
            event.ignore()
        else:
            super().closeEvent(event)
