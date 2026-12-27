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
"""Tests for start-up of the GUI and for keeping `import baby` light"""
import os
import subprocess
import sys
from importlib.util import find_spec

import pytest


def run_python(code, **env):
    return subprocess.run([sys.executable, '-c', code],
                          env={**os.environ, **env}, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)


@pytest.fixture(scope='module')
def qt_api():
    """Name of the binding in use; if `QT_API` is set, then never skips"""
    if not os.environ.get('QT_API'):
        pytest.importorskip('qtpy')
        pytest.importorskip('pyqtgraph')
        if not any(map(find_spec, ('PySide6', 'PyQt6'))):
            pytest.skip('no Qt binding installed')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from baby.gui import qt
    return qt.API


@pytest.mark.parametrize('statement', [
    'import baby; baby.__version__; dir(baby)',
    'from baby import modelsets; import baby.gui',
])
def test_import_without_tensorflow(statement):
    result = run_python(
        statement + "; import sys; assert 'tensorflow' not in sys.modules")
    assert result.returncode == 0, result.stdout


def test_lazy_attributes():
    result = run_python(
        'import baby\n'
        'assert baby.modelsets.ids and baby.tracker.core\n'
        'assert baby.BabyBrain is baby.brain.BabyBrain\n'
        'from baby import BabyCrawler\n'
        'assert BabyCrawler is baby.crawler.BabyCrawler\n'
        'assert not hasattr(baby, "not_an_attribute")')
    assert result.returncode == 0, result.stdout


def test_unsupported_binding():
    result = run_python('from baby.gui.app import main; main()',
                        QT_API='pyqt5')
    assert result.returncode == 1
    assert result.stdout.startswith("baby-gui: QT_API is 'pyqt5'")


def test_shared_binding(qt_api):
    import pyqtgraph
    import qtpy
    assert qtpy.API == qt_api == os.environ['QT_API'].lower()
    assert pyqtgraph.Qt.QT_LIB.lower() == qt_api


def test_main_opens_window(qt_api):
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QApplication
    from baby.gui.app import main

    app = QApplication.instance() or QApplication([])
    shown = []

    def check():
        shown.extend(w.windowTitle() for w in app.topLevelWidgets()
                     if w.isVisible())
        app.quit()

    QTimer.singleShot(0, check)
    assert main([]) == 0
    assert shown == ['BABY']
