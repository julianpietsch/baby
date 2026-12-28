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
"""Long tasks in another thread, with a window to show their progress"""
import gc
from contextlib import contextmanager

from qtpy.QtCore import (QEventLoop, QObject, QSize, Qt, QThread, QTimer,
                         Signal)
from qtpy.QtWidgets import (QDialog, QHBoxLayout, QLabel, QMessageBox,
                            QProgressBar, QProgressDialog, QPushButton,
                            QVBoxLayout)

from ...errors import BadFile, BadParam, MissingDependency
from .preview import ZOOMS, Preview, largest_zoom

ERRORS = (OSError, BadFile, BadParam, MissingDependency, KeyError, IndexError,
          ValueError)
DELAY = 500  # milliseconds before showing progress


class Worker(QThread):
    """Runs a generator, which must not use any part of the interface"""

    def __init__(self, steps, parent: QObject | None = None):
        super().__init__(parent)
        self.steps = steps
        self.n, self.latest = 0, None  # number of steps done, and its result
        self.stopping = self.stopped = False
        self.error = None

    def run(self):
        try:
            for item in self.steps:
                self.latest = item
                self.n += 1
                if self.stopping:
                    self.steps.close()
                    self.stopped = True
                    break
        except BaseException as err:  # to raise in the main thread
            self.error = err


class PreviewProgress(QDialog):
    """Shows the image and outlines of each frame as it is segmented

    Has the same methods as a `QProgressDialog`, so far as these are used.
    """
    canceled = Signal()

    def __init__(self, parent, title, total):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.label = QLabel('Loading model...')
        self.preview = Preview()
        self.bar = QProgressBar()
        self.bar.setRange(0, total)
        self.cancel_button = QPushButton('Cancel')
        self.cancel_button.clicked.connect(self.cancel)
        bottom = QHBoxLayout()
        bottom.addWidget(self.bar, 1)
        bottom.addWidget(self.cancel_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)
        layout.addWidget(self.preview, 1)
        layout.addLayout(bottom)
        self._cancelled, self._shape = False, None
        self.resize(500, 400)

    def setValue(self, value):
        self.bar.setValue(value)

    def setLabelText(self, text):
        self.label.setText(text)

    def wasCanceled(self):
        return self._cancelled

    def cancel(self):
        self._cancelled = True
        self.cancel_button.setEnabled(False)
        self.canceled.emit()

    def reject(self):  # by the escape key or closing the window
        self.cancel()

    def show_item(self, item):
        if item is None or self._cancelled:
            return
        self.setLabelText('{}: time point {} ({} of {})'.format(
            item.position, item.frame + 1, item.n, item.total))
        size = self.screen().availableGeometry().size()
        zoom = ZOOMS[largest_zoom(item.image.shape,
                                  (size.width() - 80, size.height() - 180))]
        self.preview.canvas.set_image(item.image, zoom,
                                      (item.rows, item.columns))
        if item.image.shape != self._shape:
            self._shape = item.image.shape
            self.resize((self.preview.sizeHint() + QSize(30, 90)).boundedTo(
                size - QSize(20, 40)))


@contextmanager
def collect_here():
    """Only let this thread collect garbage

    PyQt can otherwise crash if this happens in another thread, as it looks
    at connections to signals that Qt may be in the middle of deleting.
    """
    def collect():
        counts, limits = gc.get_count(), gc.get_threshold()
        for generation in (2, 1, 0):
            if 0 < limits[generation] < counts[generation]:
                gc.collect(generation)
                break

    enabled = gc.isenabled()
    gc.disable()
    timer = QTimer()
    if enabled:
        timer.timeout.connect(collect)
        timer.start(100)
    try:
        yield
    finally:
        timer.stop()
        if enabled:
            gc.enable()


def run_steps(parent, text, steps, total, errors=ERRORS, dialog=None):
    """Run a generator in another thread, showing progress

    This returns once it has finished, but the windows remain responsive. The
    parent cannot be used in the meantime.

    Args:
        parent: The parent window.
        text: Description for the user.
        steps: The generator. It must not use any part of the interface.
            Each item counts as one step, unless it is a float with the
            fraction that is done.
        total: Expected number of steps.
        errors: Types of exception to show to the user, not raise.
        dialog: A `PreviewProgress` to show straight away, in place of the
            usual progress bar.

    Returns:
        Whether it finished. If not, the user has cancelled, or has been shown
        a message with the error.
    """
    with collect_here():
        worker = Worker(steps)
        waiting = QEventLoop()
        worker.finished.connect(waiting.quit)
        worker.start()
        if dialog is None:
            # Most tasks are short. Any clicks have to wait until the end.
            delay = QTimer(singleShot=True)
            delay.timeout.connect(waiting.quit)
            delay.start(DELAY)
            waiting.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            delay.stop()
        if not worker.isFinished():
            if dialog is None:
                dialog = QProgressDialog(text, 'Cancel', 0, total, parent)
                dialog.setAutoReset(False)
                dialog.setAutoClose(False)
            shown = None

            def update():
                nonlocal shown
                if dialog.wasCanceled():
                    worker.stopping = True
                    return
                item = worker.latest
                n = item * total if isinstance(item, float) else worker.n
                dialog.setValue(int(min(n, total)))
                if item is not shown and hasattr(dialog, 'show_item'):
                    shown = item
                    dialog.show_item(item)

            def cancel():
                worker.stopping = True
                dialog.setLabelText('Cancelling...')
                dialog.show()  # until the present step has finished

            dialog.canceled.connect(cancel)
            dialog.setWindowModality(Qt.WindowModality.WindowModal)
            dialog.show()
            timer = QTimer()
            timer.timeout.connect(update)
            timer.start(50)
            if not worker.isFinished():
                waiting.exec()
            timer.stop()
            update()
            dialog.canceled.disconnect(cancel)
        worker.wait()
    if dialog is not None:
        dialog.hide()
        dialog.deleteLater()
    if worker.error is not None:
        if not isinstance(worker.error, errors):
            raise worker.error
        QMessageBox.critical(parent, text, str(worker.error)
                             or type(worker.error).__name__)
        return False
    return not worker.stopped
