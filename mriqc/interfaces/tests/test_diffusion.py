# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2026 The NiPreps Developers <nipreps@gmail.com>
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
"""Tests for the DWI interfaces."""

import logging
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from mriqc import config
from mriqc.interfaces.diffusion import PIESNO, CorrectSignalDrift, DWISummary

B_DICT = {0: [0, 9], 1000: [1, 2, 3, 4], 2000: [5, 6, 7, 8]}


def _summary(tmp_path, monkeypatch, **inputs):
    monkeypatch.chdir(tmp_path)
    in_file = tmp_path / 'sub-01_dwi.nii.gz'
    in_file.write_bytes(b'')
    inputs = {'n_shells': 2, 'is_dsi': False, 'b_dict': B_DICT} | inputs
    result = DWISummary(in_file=str(in_file), **inputs).run()
    return Path(result.outputs.out_report).read_text()


def test_dwi_summary(tmp_path, monkeypatch):
    """The summary renders the metadata and shells it is given."""
    html = _summary(tmp_path, monkeypatch, pe_direction='j-', echo_time=0.089)

    assert '<li>Filename: sub-01_dwi.nii.gz</li>' in html
    assert '<li>Phase-encoding (PE) direction: j-</li>' in html
    assert '<li>Echo time (TE): 89 ms</li>' in html
    assert '<li>Repetition time (TR): n/a</li>' in html
    assert '<li>Number of b=0: 2</li>' in html
    assert '<li>Indices of the b=0 scans: 0, 9</li>' in html
    assert '<li>Type of DWIs: multi-shell</li>' in html
    assert '<li>Number of DWIs: 4 at b=1000, 4 at b=2000</li>' in html


@pytest.mark.parametrize(
    ('n_shells', 'is_dsi', 'dwi_type'),
    [(1, False, 'single-shell'), (2, False, 'multi-shell'), (3, True, 'DSI')],
)
def test_dwi_summary_type(tmp_path, monkeypatch, n_shells, is_dsi, dwi_type):
    """The type of DWI follows the shells found upstream."""
    html = _summary(tmp_path, monkeypatch, n_shells=n_shells, is_dsi=is_dsi)
    assert f'<li>Type of DWIs: {dwi_type}</li>' in html


def test_piesno(tmp_path, monkeypatch):
    """PIESNO's sigma ignores mostly zero-valued slices, without dividing by zero."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1234)
    shape = (16, 16, 6, 10)
    # Rician noise (single channel) with a sigma of 10
    noise = np.abs(rng.normal(0, 10.0, shape) + 1j * rng.normal(0, 10.0, shape))
    # Most slices are zero-valued: they would drag the median sigma down to zero
    data = noise.copy()
    data[:, :, :4] = 0
    # A slice with a single nonzero volume makes PIESNO divide by zero (gh-1333)
    data[:, :, 0, 0] = noise[:, :, 0, 0]
    in_file = tmp_path / 'sub-01_dwi.nii.gz'
    nb.Nifti1Image(data.astype('float32'), np.eye(4)).to_filename(in_file)

    sigma = PIESNO(in_file=str(in_file), n_channels=1).run().outputs.sigma

    assert sigma == pytest.approx(10.0, rel=0.05)


@pytest.mark.parametrize('final_scale', [0.8, 1.25])
def test_correct_signal_drift(tmp_path, monkeypatch, final_scale):
    """Full DWI signal drift correction divides by the fitted drift curve, removing drift."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config.loggers, 'interface', logging.getLogger('nipype.interface'))

    n_vols = 10
    b0_ixs = [0, 3, 6, 9]
    bvals = [0 if i in b0_ixs else 1000 for i in range(n_vols)]
    t = np.arange(n_vols, dtype=float)
    drift = np.exp((np.log(final_scale) / (n_vols - 1)) * t)

    mask = np.zeros((6, 6, 6), dtype=np.uint8)
    mask[1:5, 1:5, 1:5] = 1
    true_signal = np.array([1000.0 if b == 0 else 400.0 for b in bvals], dtype=np.float32)

    raw = np.zeros((*mask.shape, n_vols), dtype=np.float32)
    raw[mask > 0] = true_signal * drift

    b0_file = tmp_path / 'sub-01_b0.nii.gz'
    dwi_file = tmp_path / 'sub-01_dwi.nii.gz'
    mask_file = tmp_path / 'sub-01_mask.nii.gz'
    bval_file = tmp_path / 'sub-01_dwi.bval'

    nb.Nifti1Image(raw[..., b0_ixs], np.eye(4)).to_filename(b0_file)
    nb.Nifti1Image(raw, np.eye(4)).to_filename(dwi_file)
    nb.Nifti1Image(mask, np.eye(4)).to_filename(mask_file)
    np.savetxt(bval_file, bvals)

    outputs = (
        CorrectSignalDrift(
            in_file=str(b0_file),
            full_epi=str(dwi_file),
            brainmask_file=str(mask_file),
            b0_ixs=b0_ixs,
            bval_file=str(bval_file),
        )
        .run()
        .outputs
    )

    out_b0 = nb.load(outputs.out_file).get_fdata()
    out_full = nb.load(outputs.out_full_file).get_fdata()

    assert np.allclose(outputs.signal_drift, drift, rtol=1e-4)
    assert np.allclose(outputs.b0_drift, drift[b0_ixs], atol=1e-4)
    assert np.allclose(out_b0[mask > 0], 1000.0, rtol=1e-4)
    assert np.allclose(out_full[mask > 0], true_signal, rtol=1e-4)
    assert np.allclose(out_full[..., b0_ixs], out_b0, rtol=1e-4)


def test_correct_signal_drift_int16_scaling(tmp_path, monkeypatch):
    """Upscaling decaying int16 intensities above 32767 does not overflow."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config.loggers, 'interface', logging.getLogger('nipype.interface'))

    n_vols = 7
    b0_ixs = [0, 3, 6]
    bvals = [0 if i in b0_ixs else 1000 for i in range(n_vols)]
    drift = np.exp((np.log(0.8) / (n_vols - 1)) * np.arange(n_vols, dtype=float))

    # Brain voxels decay from 10000 to 8000; one bright voxel stays at 30000 at t=6,
    # so drift correction raises it to 30000 / 0.8 = 37500 (> int16 max 32767)
    raw = np.rint(10000.0 * drift).astype(np.int16)
    data = np.broadcast_to(raw, (4, 4, 4, n_vols)).copy()
    data[0, 0, 0, -1] = 30000

    b0_file = tmp_path / 'sub-01_b0.nii.gz'
    dwi_file = tmp_path / 'sub-01_dwi.nii.gz'
    bval_file = tmp_path / 'sub-01_dwi.bval'

    nb.Nifti1Image(data[..., b0_ixs], np.eye(4)).to_filename(b0_file)
    nb.Nifti1Image(data, np.eye(4)).to_filename(dwi_file)
    np.savetxt(bval_file, bvals)

    outputs = (
        CorrectSignalDrift(
            in_file=str(b0_file),
            full_epi=str(dwi_file),
            b0_ixs=b0_ixs,
            bval_file=str(bval_file),
        )
        .run()
        .outputs
    )

    out_full = nb.load(outputs.out_full_file).get_fdata()
    assert out_full[0, 0, 0, -1] == pytest.approx(37500.0, rel=1e-3)
    assert np.allclose(out_full[2, 2, 2], 10000.0, rtol=1e-3)
