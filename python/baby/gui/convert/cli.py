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
"""The `baby-gui-convert` command"""
import os
import re
import shutil
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from baby.errors import BadFile, MissingDependency


def find_files(source):
    """Find the files of an experiment from its folder or cExperiment.mat"""
    source = Path(source)
    if source.is_dir():
        found = sorted(source.glob('cExperiment*.mat'))
        if len(found) != 1:
            raise BadFile('Expected one cExperiment file in {} but found {}'
                          .format(source, len(found)))
        source = found[0]
    match = re.fullmatch(r'cExperiment(.*)\.mat', source.name)
    if not match or not source.is_file():
        raise BadFile('{} is not a cExperiment.mat file'.format(source))
    suffix = match[1]
    positions = sorted(p for p in source.parent.iterdir()
                       if p.name.endswith('cTimelapse{}.mat'.format(suffix)))
    return source, positions, suffix


def make_plain(paths, folder):
    """Convert Matlab objects to plain structs in a separate environment"""
    script = Path(__file__).with_name('mat_to_plain.py')
    uv = shutil.which('uv')
    if uv is None:
        raise MissingDependency(
            'Reading Matlab objects needs uv (https://docs.astral.sh/uv).\n'
            'Alternatively, run export_plain.m in Matlab and use --plain')
    env = {key: value for key, value in os.environ.items()
           if key not in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV')}
    subprocess.run([uv, 'run', '--no-project', '--script', str(script),
                    str(folder)] + [str(path) for path in paths],
                   check=True, env=env)


def convert(source, destination=None, plain=False, log=print):
    from .plain_to_h5 import convert_experiment, copy_other_files

    path, positions, suffix = find_files(source)
    destination = Path(destination or path.parent / 'baby-gui')
    if (destination / 'experiment.h5').exists():
        raise BadFile('{} already contains an experiment'.format(destination))
    destination.mkdir(parents=True, exist_ok=True)

    if plain:
        _, report = convert_experiment(path.parent, destination, suffix, log)
    else:
        # The system folder for temporary files may be too small
        with TemporaryDirectory(dir=destination, prefix='tmp-') as folder:
            make_plain([path] + positions, folder)
            _, report = convert_experiment(folder, destination, suffix, log)
    copy_other_files(path.parent, destination, suffix)
    (destination / 'conversion-report.txt').write_text(str(report))
    log('\n{}\nSaved to {}'.format(report, destination))
    return report


def main(argv=None):
    parser = ArgumentParser(
        prog='baby-gui-convert',
        description='Convert an experiment saved by the Matlab GUI. '
        'The original files are not changed.')
    parser.add_argument('source',
                        help='cExperiment.mat file or the folder containing it')
    parser.add_argument('destination', nargs='?',
                        help='folder for the converted experiment; by default '
                        'a new folder "baby-gui" beside the original files')
    parser.add_argument('--plain', action='store_true',
                        help='the files were made by export_plain.m')
    args = parser.parse_args(argv)
    try:
        report = convert(args.source, args.destination, args.plain)
    except (BadFile, MissingDependency) as err:
        sys.exit('baby-gui-convert: {}'.format(err))
    except subprocess.CalledProcessError:
        sys.exit('baby-gui-convert: could not read the Matlab files')
    return 0 if report.matches else 1


if __name__ == '__main__':
    sys.exit(main())
