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
"""Window to convert experiments from the Matlab GUI"""
import sys

from qtpy.QtCore import QProcess, QProcessEnvironment, Signal
from qtpy.QtWidgets import (QFileDialog, QGridLayout, QLabel, QLineEdit,
                            QMessageBox, QPlainTextEdit, QPushButton, QWidget)


class ConvertWindow(QWidget):
    """Runs `baby-gui-convert` and shows its output"""
    #: The folder of the converted experiment
    converted = Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle('Convert Matlab experiment...')
        self.source, self.destination = QLineEdit(), QLineEdit()
        self.source.setPlaceholderText('contains cExperiment.mat')
        self.destination.setPlaceholderText(
            'by default, a new folder beside cExperiment.mat')
        self.run_button = QPushButton('Convert')
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._failed)

        layout = QGridLayout(self)
        for i, (text, widget) in enumerate((
                ('Folder to convert:', self.source),
                ('Save to:', self.destination))):
            choose = QPushButton('Change...')
            choose.clicked.connect(
                lambda _, text=text, widget=widget: self._choose(text, widget))
            layout.addWidget(QLabel(text), i, 0)
            layout.addWidget(widget, i, 1)
            layout.addWidget(choose, i, 2)
        layout.addWidget(self.output, 2, 0, 1, 3)
        layout.addWidget(self.run_button, 3, 2)
        self.run_button.clicked.connect(self.run)
        self.resize(640, 400)

    def _choose(self, title, widget):
        folder = QFileDialog.getExistingDirectory(self, title, widget.text())
        if folder:
            widget.setText(folder)

    @property
    def running(self):
        return self.process.state() != QProcess.ProcessState.NotRunning

    def run(self):
        if self.running or not self.source.text().strip():
            return
        self.output.clear()
        self.run_button.setEnabled(False)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('PYTHONUNBUFFERED', '1')
        environment.insert('PYTHONIOENCODING', 'utf-8')
        self.process.setProcessEnvironment(environment)
        folders = [widget.text().strip()
                   for widget in (self.source, self.destination)]
        self.process.start(sys.executable, [
            '-m', 'baby.gui.convert.cli', *filter(None, folders)])

    def _read(self):
        text = bytes(self.process.readAllStandardOutput().data())
        self.output.insertPlainText(text.decode('utf-8', 'replace'))
        self.output.ensureCursorVisible()

    def _failed(self, _):
        self.run_button.setEnabled(True)
        self.output.appendPlainText(self.process.errorString())

    def _finished(self, *_):
        self._read()
        self.run_button.setEnabled(True)
        # Also saved if counts do not match, for which the report says why
        for line in reversed(self.output.toPlainText().splitlines()):
            if line.startswith('Saved to '):
                self.converted.emit(line[len('Saved to '):])
                break

    def closeEvent(self, event):
        if self.running:
            choice = QMessageBox.question(
                self, 'Stop converting?', 'An incomplete folder will be left '
                'behind, which you can delete. The original files are not '
                'changed.')
            if choice != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.process.blockSignals(True)
            self.process.kill()
            self.process.waitForFinished(5000)
        super().closeEvent(event)
