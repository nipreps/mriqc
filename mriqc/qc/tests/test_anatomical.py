# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2021 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""
Anatomical tests
"""

from shutil import rmtree
from tempfile import mkdtemp

import numpy as np
import pytest
from scipy.stats import rice

# from numpy.testing import allclose
from ..anatomical import art_qi2, cjv


class GroundTruth:
    def get_data(self, sigma, noise='normal'):
        """Generates noisy 3d data"""
        size = (50, 50, 50)
        test_data = np.ones(size)
        wmdata = np.zeros(size)
        bgdata = np.zeros(size)
        bgdata[:, :25, :] = 1
        wmdata[bgdata == 0] = 1

        bg_mean = 0
        wm_mean = 600
        test_data[bgdata > 0] = bg_mean
        test_data[wmdata > 0] = wm_mean

        if noise == 'rice':
            test_data += rice.rvs(0.77, scale=sigma * wm_mean, size=test_data.shape)
        elif noise == 'rayleigh':
            test_data += np.random.rayleigh(scale=sigma * wm_mean, size=test_data.shape)
        else:
            test_data += np.random.normal(0.0, scale=sigma * wm_mean, size=test_data.shape)

        return test_data, wmdata, bgdata


@pytest.fixture
def gtruth():
    return GroundTruth()


@pytest.mark.parametrize('scalar_type', [float, np.float64])
@pytest.mark.parametrize(('sigma_wm', 'sigma_gm'), [(5.0, 7.0), (0.0, 0.0)])
def test_cjv_zero_contrast(scalar_type, sigma_wm, sigma_gm):
    """Equal tissue intensities make CJV undefined, even with zero variation."""
    with np.errstate(divide='raise', invalid='raise'):
        value = cjv(scalar_type(100), scalar_type(100), sigma_wm, sigma_gm)
    assert isinstance(value, float)
    assert np.isnan(value)


@pytest.mark.parametrize(
    ('mu_wm', 'mu_gm', 'sigma_wm', 'sigma_gm', 'expected'),
    [
        (600.0, 200.0, 20.0, 12.0, 0.08),
        (200.0, 600.0, 12.0, 20.0, 0.08),
        (600.0, 200.0, 0.0, 0.0, 0.0),
        (1e-12, 0.0, 1.0, 1.0, 2e12),
    ],
)
def test_cjv_nonzero_contrast(mu_wm, mu_gm, sigma_wm, sigma_gm, expected):
    """Nonzero contrast retains the original formula, even for a small separation."""
    assert cjv(mu_wm, mu_gm, sigma_wm, sigma_gm) == pytest.approx(expected)


# @pytest.mark.parametrize("sigma", [0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.2, 0.4, 0.5])
# @pytest.mark.parametrize("noise", ['normal', 'rice'])
# def test_snr(gtruth, sigma, noise):
#     data, wmdata, _ = gtruth.get_data(sigma, noise)
#     assert abs(snr(data, wmdata) - (1/sigma)) < 20


# @pytest.mark.parametrize("sigma", [0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.2, 0.4, 0.5])
# @pytest.mark.parametrize("noise", ['rice', 'rayleigh'])
# def test_snr_dietrich(gtruth, sigma, noise):
#     data, wmdata, bgdata = gtruth.get_data(sigma, noise)
#     assert abs(snr_dietrich(data, wmdata, bgdata) - (1/sigma)) < 10


@pytest.mark.parametrize('sigma', [0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.2, 0.4, 0.5])
def test_qi2(gtruth, sigma):
    tmpdir = mkdtemp()
    data, _, bgdata = gtruth.get_data(sigma, rice)
    value, _ = art_qi2(data, bgdata, save_plot=False)
    rmtree(tmpdir)
    assert value > 0.0
    assert value < 0.04


def test_qi2_zero_background():
    """QI2 is zero, not a crash, when the background is almost all zeros (gh-1402)."""
    rng = np.random.default_rng(1402)
    airmask = np.ones((50, 50, 100), dtype=np.uint8)
    data = np.zeros(airmask.shape)
    # 0.5% of the background is positive: enough voxels to pass ``min_voxels``,
    # yet the 99th percentile is zero (as in defaced or synthetic images)
    positive = rng.choice(data.size, size=data.size // 200, replace=False)
    data.flat[positive] = rng.rayleigh(scale=10.0, size=positive.size)

    value, _ = art_qi2(data, airmask, save_plot=False)
    assert value == 0.0
