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
"""Choice of a model for segmentation"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from baby.errors import BadParam

#: Other text by which to recognise the channels of models
ALIASES = {'phase': ('phase', 'tl')}


class Model(NamedTuple):
    """A set of trained models, and the images it needs"""
    id: str
    camera: str
    zoom: int
    channels: tuple[str, ...]
    sections: tuple[int, ...]  # number of z sections for each channel
    pixel_size: float


class Input(NamedTuple):
    """A channel of the experiment to use, and which of its z sections"""
    channel: str
    sections: tuple[int, ...] | None = None  # 0-based; None for all


def get_models():
    """All models in their usual order, including those not yet downloaded

    Only finds those on this computer if the list cannot be downloaded.
    """
    from requests import RequestException

    from baby import modelsets

    try:
        found = modelsets.meta()
    except (RequestException, ValueError):
        found = modelsets.meta(local=True)
    models = []
    for name, meta in found.items():
        channels = tuple(meta['channel'].split('+'))
        sections = np.broadcast_to(meta['z_sections'], len(channels))
        models.append(Model(name, str(meta['camera']),
                            int(meta['optical_zoom']), channels,
                            tuple(int(n) for n in sections),
                            float(meta['pixel_size'])))
    return models


def count_sections(experiment, reader):
    """Number of z sections by channel, for those present in all positions

    Leaves out names for a single section, unless that is all there is.
    """
    found = {}
    for channel in experiment.channels:
        try:
            if (reader.find_channel(0, channel)[1] is not None
                    and channel.rpartition('_')[0] in experiment.channels):
                continue
            found[channel] = min(
                reader.shape(i).z if reader.find_channel(i, channel)[1] is None
                else 1 for i in range(len(experiment.positions)))
        except (KeyError, ValueError):
            continue
    return found


def filter_models(models, available, camera='', zoom=None, name=''):
    """Those that could be used with the channels available

    Args:
        models: As from :py:func:`get_models`.
        available: Number of z sections by channel.
        camera: Text to match, ignoring case.
        zoom: Magnification of the objective.
        name: Text to match in the ID, ignoring case.
    """
    most = max(available.values(), default=0)
    return [model for model in models
            if max(model.sections) <= most
            and camera.lower() in model.camera.lower()
            and zoom in (None, model.zoom)
            and name.lower() in model.id.lower()]


def match_channels(model, available):
    """The most suitable channel for each of those needed by a model

    Channels are recognised by name. Of these, the best is that with the
    closest number of z sections. Gives None for any without a match.
    """
    chosen = []
    for name, n in zip(model.channels, model.sections):
        words = ALIASES.get(name, (name,))
        found = [channel for channel, n_z in available.items() if n_z >= n
                 and any(word.lower() in channel.lower() for word in words)]
        chosen.append(min(found, key=lambda c: abs(available[c] - n),
                          default=None))
    return chosen


def default_model(models, available):
    """The first for which all channels match, or None

    Prefers those that need as many z sections as there are.
    """
    def score(model):
        channels = match_channels(model, available)
        if None in channels:
            return 2
        return int(any(available[channel] != n for channel, n
                       in zip(channels, model.sections)))

    best = min(models, key=score, default=None)
    return None if best is None or score(best) == 2 else best


def check_inputs(model, inputs, available):
    """Raise an error unless a model can use these channels and sections"""
    if len(inputs) != len(model.channels):
        raise BadParam('The model needs {} channel(s)'.format(
            len(model.channels)))
    for (channel, sections), name, n in zip(inputs, model.channels,
                                            model.sections):
        if channel not in available:
            raise BadParam('Choose a channel for {}'.format(name))
        n_z = available[channel]
        if sections is None:
            if n_z != n:
                raise BadParam(
                    'The model needs {} z section(s) for {}, but there are '
                    '{}, so specify which to use'.format(n, name, n_z))
        elif len(sections) != n:
            raise BadParam('The model needs {} z section(s) for {}, but {} '
                           'were specified'.format(n, name, len(sections)))
        elif not all(0 <= z < n_z for z in sections):
            raise BadParam('z sections for {} must be from 1 to {}'.format(
                channel, n_z))
