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
"""Tests for the anatomical interfaces."""

import nibabel as nb
import numpy as np
import pytest

from mriqc.interfaces.anatomical import Harmonize, StructuralQC, artifact_mask


def _write(path, data):
    nb.Nifti1Image(data.astype('float32'), np.eye(4)).to_filename(path)
    return str(path)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = np.random.default_rng(1234).uniform(100, 200, size=(20, 20, 20))
    brain = np.zeros(data.shape)
    brain[2:-2, 2:-2, 2:-2] = 1
    return {
        'in_file': _write(tmp_path / 'in.nii.gz', data),
        'brain_mask': _write(tmp_path / 'brain.nii.gz', brain),
    }


def _harmonize(tmp_path, inputs, wm):
    wm_mask = _write(tmp_path / 'wm.nii.gz', wm)
    out_file = Harmonize(wm_mask=wm_mask, **inputs).run().outputs.out_file
    return nb.load(inputs['in_file']).get_fdata(), nb.load(out_file).get_fdata()


def test_harmonize(tmp_path, inputs):
    """The median within the eroded white-matter mask becomes 1000."""
    wm = np.zeros((20, 20, 20))
    wm[5:15, 5:15, 5:15] = 1.0
    _, out_data = _harmonize(tmp_path, inputs, wm)

    eroded = np.zeros(wm.shape, dtype=bool)
    eroded[6:14, 6:14, 6:14] = True
    assert np.isclose(np.median(out_data[eroded]), 1000, rtol=1e-4)


def test_harmonize_sparse_wm(tmp_path, inputs):
    """A white-matter mask that erosion empties falls back to the brain mask."""
    wm = np.zeros((20, 20, 20))
    wm[2:-2:3, 2:-2:3, 2:-2:3] = 1.0  # isolated voxels, which erosion removes
    assert wm.sum() >= 30  # large enough before erosion

    data, out_data = _harmonize(tmp_path, inputs, wm)

    assert np.all(np.isfinite(out_data))
    brain = nb.load(inputs['brain_mask']).get_fdata() > 0.5
    lo, hi = np.percentile(data[brain], [75, 95])
    fallback = brain & (data >= lo) & (data <= hi)
    assert np.isclose(np.median(out_data[fallback]), 1000, rtol=1e-4)


def test_artifact_mask_zero_mad():
    """No artifacts are flagged when the background MAD is zero (gh-1423)."""
    imdata = np.zeros((40, 40, 40), dtype=np.float32)
    # Most non-zero background voxels share one value, so their MAD is zero
    imdata[10:30, 10:30, 10:30] = 1.0
    imdata.flat[np.random.default_rng(1423).choice(imdata.size, size=100)] = 5.0
    airdata = np.ones(imdata.shape, dtype=bool)

    artmask = artifact_mask(imdata, airdata, np.ones(imdata.shape))
    assert not artmask.any()


def test_structural_qc_zero_cjv_contrast(tmp_path, monkeypatch):
    """Equal measured tissue medians do not prevent other IQMs being written."""
    import orjson
    import pandas as pd
    import pyarrow.parquet as pq

    from mriqc.interfaces.bids import IQMFileSink
    from mriqc.utils.misc import generate_tsv

    monkeypatch.chdir(tmp_path)
    shape = (20, 20, 20)
    seg = np.repeat(np.arange(4), 5)[:, None, None] * np.ones(shape)
    # Every tissue has nonzero signal variation, and GM/WM share exactly the same
    # intensity distribution. This reproduces the reported failure without patient data.
    img = np.empty(shape)
    for label, center in enumerate((10.0, 50.0, 100.0, 100.0)):
        img[seg == label] = np.linspace(center - 5, center + 5, 2000)

    source = tmp_path / 'ds' / 'sub-01' / 'anat' / 'sub-01_T1w.nii.gz'
    source.parent.mkdir(parents=True)
    in_file = _write(source, img)
    pvms = [_write(tmp_path / f'pvm{label}.nii.gz', seg == label) for label in (1, 2, 3)]
    result = (
        StructuralQC(
            in_file=in_file,
            in_noinu=in_file,
            in_segm=_write(tmp_path / 'seg.nii.gz', seg),
            in_bias=_write(tmp_path / 'bias.nii.gz', np.ones(shape)),
            head_msk=_write(tmp_path / 'head.nii.gz', seg > 0),
            air_msk=_write(tmp_path / 'air.nii.gz', seg == 0),
            rot_msk=_write(tmp_path / 'rot.nii.gz', np.zeros(shape)),
            artifact_msk=_write(tmp_path / 'artifact.nii.gz', np.zeros(shape)),
            in_pvms=pvms,
            mni_tpms=pvms,
            in_fwhm=[1.0, 1.0, 1.0],
        )
        .run()
        .outputs
    )
    assert result.summary['wm']['median'] == result.summary['gm']['median']
    assert result.summary['wm']['mad'] > 0
    assert np.isnan(result.cjv)
    assert result.cnr == 0.0
    assert np.isfinite(result.efc)
    assert np.isnan(result.out_qc['cjv'])

    out_dir = tmp_path / 'out'
    out_file = (
        IQMFileSink(
            in_file=in_file,
            modality='T1w',
            out_dir=str(out_dir),
            root=result.out_qc,
        )
        .run()
        .outputs.out_file
    )
    parquet = pd.read_parquet(out_file)
    assert pd.isna(parquet.loc[0, 'cjv'])
    assert parquet.loc[0, 'cnr'] == 0.0
    assert pq.read_table(out_file)['cjv'].null_count == 1
    # The optional Web API uploader uses orjson with OPT_SERIALIZE_NUMPY.
    payload = orjson.dumps(parquet.to_dict(orient='records')[0], option=orjson.OPT_SERIALIZE_NUMPY)
    assert orjson.loads(payload)['cjv'] is None
    group, group_tsv = generate_tsv(out_dir, 'T1w')
    assert pd.isna(group.loc[0, 'cjv'])
    assert pd.isna(pd.read_csv(group_tsv, sep='\t').loc[0, 'cjv'])
