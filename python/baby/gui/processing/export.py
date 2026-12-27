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
"""Export of images"""
from pathlib import Path

import numpy as np

from ..images import crop


def export_stack(cache, position, channel, frame, trap, folder):
    """Save all z sections for a trap as a tiled image, and return its path

    The file can be loaded with :py:func:`baby.io.load_tiled_image`. Traps and
    time points are numbered from 1 in the file name and metadata.
    """
    from baby.io import save_tiled_image  # slow to import

    stack = cache.image(position, channel, frame, projection=None)
    if position.has_traps:
        # Pixels from outside of the image are filled separately for each z
        stack = np.stack([
            crop(stack[..., z], position.centres[frame][[trap]],
                 position.trap_shape, fill=stack[..., z].mean())[0]
            for z in range(stack.shape[2])], axis=-1)
    stack = np.floor(stack + 0.5).clip(0, 65535).astype('uint16')
    path = Path(folder) / '{}_trap{:03d}_tp{:04d}_{}.png'.format(
        position.name, trap + 1, frame + 1, channel).replace('/', '_')
    save_tiled_image(stack, path, {
        'experimentID': cache.experiment.id, 'position': position.name,
        'trap': trap + 1, 'tp': int(frame) + 1, 'channel': channel,
        'pixel_size': cache.experiment.pixel_size},
        layout=(1, stack.shape[2]))
    return path
