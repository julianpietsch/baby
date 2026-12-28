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
"""Window from which to start"""
from pathlib import Path

from qtpy.QtWidgets import (QFileDialog, QMainWindow, QMessageBox,
                            QPushButton, QVBoxLayout, QWidget)

from ..images import ImageCache
from ..images.readers import MissingReader
from ..model import Experiment
from .convert import ConvertWindow
from .create import ExperimentWindow
from .curation import CurationWindow
from .locate import ERRORS, find_images


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('BABY')
        self.experiment = self.curation = self.converter = None
        central = QWidget()
        layout = QVBoxLayout(central)
        self.buttons = {}
        for text, action in (
                ('New experiment...', self.new),
                ('Open experiment...', lambda: self._choose(self.open)),
                ('Curate experiment...', lambda: self._choose(self.curate)),
                ('Convert Matlab experiment...', self.convert)):
            self.buttons[text] = button = QPushButton(text)
            button.setMinimumHeight(45)
            button.clicked.connect(lambda _, action=action: action())
            layout.addWidget(button)
        layout.addStretch(1)
        self.setCentralWidget(central)
        self.resize(300, 230)

    def _choose(self, action):
        folder = QFileDialog.getExistingDirectory(
            self, 'Choose the folder of an experiment')
        if folder:
            action(folder)

    def _close_windows(self):
        """Close any experiment, so that only one window can change it"""
        return all(window is None or not window.isVisible() or window.close()
                   for window in (self.curation, self.experiment))

    def new(self):
        if self._close_windows():
            self.experiment = ExperimentWindow()
            self.experiment.show()

    def open(self, folder):
        """Open an experiment to process, returning False if this fails"""
        if not self._close_windows():
            return False
        reader = None
        try:
            experiment = Experiment.load(folder)
            reader = find_images(self, experiment, required=True)
            if reader is None:
                return False
            window = ExperimentWindow(experiment, reader)
        except ERRORS as err:
            if reader is not None:
                reader.close()
            self._error('Open experiment', folder, err)
            return False
        self.experiment = window
        window.show()
        return True

    def curate(self, folder):
        """Open the curation window, returning False if this fails"""
        window = self.experiment
        if (window is not None and window.isVisible()
                and window.experiment is not None
                and window.experiment.folder == Path(folder)):
            return window.curate()
        if not self._close_windows():
            return False
        reader = None
        try:
            experiment = Experiment.load(folder)
            reader = find_images(self, experiment)
            window = CurationWindow(experiment, ImageCache(experiment, reader))
        except ERRORS as err:
            if reader is not None:
                reader.close()
            self._error('Curate experiment', folder, err)
            return False
        window.controls.overview_from_cache.setChecked(
            isinstance(reader, MissingReader))
        self.curation = window
        window.show()
        return True

    def convert(self):
        if self.converter is None:
            self.converter = ConvertWindow()
            self.converter.converted.connect(self._converted)
        self.converter.show()
        self.converter.raise_()

    def _converted(self, folder):
        choice = QMessageBox.question(
            self.converter, 'Converted', 'Please check the report. Open the '
            'converted experiment now?')
        if choice == QMessageBox.StandardButton.Yes:
            self.open(folder)

    def _error(self, title, folder, err):
        QMessageBox.critical(self, title,
                             'Cannot open {}: {}'.format(folder, err))

    def closeEvent(self, event):
        if self._close_windows() and (self.converter is None
                                      or self.converter.close()):
            super().closeEvent(event)
        else:
            event.ignore()
