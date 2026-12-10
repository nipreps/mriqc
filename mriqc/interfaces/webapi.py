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
from pathlib import Path

import meteorjson as orjson
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    Bunch,
    File,
    SimpleInterface,
    Str,
    TraitedSpec,
    isdefined,
    traits,
)

from mriqc import config, messages

# metadata whitelist
META_WHITELIST = [
    'AccelNumReferenceLines',
    'AccelerationFactorPE',
    'AcquisitionMatrix',
    'CogAtlasID',
    'CogPOID',
    'CoilCombinationMethod',
    'ContrastBolusIngredient',
    'ConversionSoftware',
    'ConversionSoftwareVersion',
    'DelayTime',
    'DeviceSerialNumber',
    'EchoTime',
    'EchoTrainLength',
    'EffectiveEchoSpacing',
    'FlipAngle',
    'GradientSetType',
    'HardcopyDeviceSoftwareVersion',
    'ImageType',
    'ImagingFrequency',
    'InPlanePhaseEncodingDirection',
    'InstitutionAddress',
    'InstitutionName',
    'Instructions',
    'InversionTime',
    'MRAcquisitionType',
    'MRTransmitCoilSequence',
    'MagneticFieldStrength',
    'Manufacturer',
    'ManufacturersModelName',
    'MatrixCoilMode',
    'MultibandAccelerationFactor',
    'NumberOfAverages',
    'NumberOfPhaseEncodingSteps',
    'NumberOfVolumesDiscardedByScanner',
    'NumberOfVolumesDiscardedByUser',
    'NumberShots',
    'ParallelAcquisitionTechnique',
    'ParallelReductionFactorInPlane',
    'PartialFourier',
    'PartialFourierDirection',
    'PatientPosition',
    'PercentPhaseFieldOfView',
    'PercentSampling',
    'PhaseEncodingDirection',
    'PixelBandwidth',
    'ProtocolName',
    'PulseSequenceDetails',
    'PulseSequenceType',
    'ReceiveCoilName',
    'RepetitionTime',
    'ScanOptions',
    'ScanningSequence',
    'SequenceName',
    'SequenceVariant',
    'SliceEncodingDirection',
    'SoftwareVersions',
    'TaskDescription',
    'TaskName',
    'TotalReadoutTime',
    'TotalScanTimeSec',
    'TransmitCoilName',
    'VariableFlipAngleFlag',
    'acq_id',
    'modality',
    'run_id',
    'subject_id',
    'task_id',
    'session_id',
]

PROV_WHITELIST = ['version', 'md5sum', 'software', 'settings']

HASH_BIDS = ['subject_id', 'session_id']

# Modalities the MRIQC Web API accepts
API_MODALITIES = ('T1w', 'T2w', 'bold')


class UploadIQMsInputSpec(BaseInterfaceInputSpec):
    in_iqms = File(exists=True, mandatory=True, desc='the input IQMs (a parquet file)')
    endpoint = Str(mandatory=True, desc='URL of the POST endpoint')
    auth_token = Str(mandatory=True, desc='authentication token')
    email = Str(desc='set sender email')
    strict = traits.Bool(False, usedefault=True, desc='crash if upload was not successful')
    modality = Str(
        'undefined',
        usedefault=True,
        desc='override modality field if provided through metadata',
    )


class UploadIQMsOutputSpec(TraitedSpec):
    api_id = traits.Either(None, traits.Str, desc='Id for report returned by the web api')
    payload_file = File(desc='Submitted payload (only for debugging)')


class UploadIQMs(SimpleInterface):
    """
    Upload features to MRIQCWebAPI
    """

    input_spec = UploadIQMsInputSpec
    output_spec = UploadIQMsOutputSpec
    always_run = True

    def _run_interface(self, runtime):
        email = None
        if isdefined(self.inputs.email):
            email = self.inputs.email

        self._results['api_id'] = None

        modality = _get_modality(self.inputs.in_iqms, self.inputs.modality)
        if modality not in API_MODALITIES:
            config.loggers.interface.info(
                'The MRIQC Web API does not accept %s IQMs; skipping the upload.', modality
            )
            return runtime

        response, payload = upload_qc_metrics(
            self.inputs.in_iqms,
            endpoint=self.inputs.endpoint,
            auth_token=self.inputs.auth_token,
            email=email,
            modality=self.inputs.modality,
        )

        payload_str = orjson.dumps(
            payload,
            option=(
                orjson.OPT_SORT_KEYS
                | orjson.OPT_INDENT_2
                | orjson.OPT_APPEND_NEWLINE
                | orjson.OPT_SERIALIZE_NUMPY
            ),
        ).decode('utf-8')
        Path('payload.json').write_text(payload_str)
        self._results['payload_file'] = str(Path('payload.json').absolute())

        try:
            self._results['api_id'] = response.json()['_id']
        except (AttributeError, KeyError, ValueError):
            # response did not give us an ID
            errmsg = (
                'QC metrics upload failed to create an ID for the record '
                f'uploaded. Response from server follows: {response.text}'
                '\n\nPayload:\n'
                f'{payload_str}'
            )
            config.loggers.interface.warning(errmsg)

        if response.status_code == 201:
            config.loggers.interface.info(messages.QC_UPLOAD_COMPLETE)
            return runtime

        errmsg = '\n'.join(
            [
                'Unsuccessful upload.',
                f'Server response status {response.status_code}:',
                response.text,
                '',
                '',
                'Payload:',
                f'{payload_str}',
            ]
        )
        config.loggers.interface.warning(errmsg)
        if self.inputs.strict:
            raise RuntimeError(errmsg)

        return runtime


def upload_qc_metrics(
    in_iqms,
    endpoint=None,
    email=None,
    auth_token=None,
    modality=None,
):
    """
    Upload qc metrics to remote repository.

    :param str in_iqms: Path to the qc metric json file as a string
    :param str webapi_url: the protocol (either http or https)
    :param str email: email address to be included with the metric submission
    :param str auth_token: authentication token

    :return: the response (or a stand-in with ``status_code=1`` if nothing was sent)
             and the payload
    :rtype: tuple


    """

    import pandas as pd
    import requests

    if not endpoint or not auth_token:
        # If endpoint unknown, do not even report what happens to the token.
        errmsg = 'Unknown API endpoint' if not endpoint else 'Authentication failed.'
        return Bunch(status_code=1, text=errmsg), {}

    # Open IQMs (parquet)
    dataframe = pd.read_parquet(in_iqms)
    if dataframe.empty:
        raise ValueError(f'<{in_iqms}> is an empty dataframe.')

    # Unlike ``iloc[0]``, records keep integer IQMs (e.g., ``size_x``) as integers
    data = dataframe.to_dict(orient='records')[0]

    # Open metadata (json)
    in_data = orjson.loads(Path(in_iqms).with_suffix('.json').read_bytes())
    meta = in_data['bids_meta']

    # Check modality
    modality = _get_modality(in_iqms, modality)
    if modality not in API_MODALITIES:
        errmsg = (
            'Submitting to MRIQCWebAPI: image modality should be "bold", "T1w", or "T2w", '
            f'(found "{modality}")'
        )
        return Bunch(status_code=1, text=errmsg), {}

    # Filter metadata values that aren't in whitelist
    data['bids_meta'] = {k: meta[k] for k in META_WHITELIST if k in meta}

    # Check for fields with appended _id
    bids_meta_names = {k: k.replace('_id', '') for k in META_WHITELIST if k.endswith('_id')}
    data['bids_meta'].update({k: meta[v] for k, v in bids_meta_names.items() if v in meta})

    # For compatibility with WebAPI. Should be rolled back to int
    if (run_id := data['bids_meta'].get('run_id', None)) is not None:
        data['bids_meta']['run_id'] = f'{run_id}'

    # One more chance for spelled-out BIDS entity acquisition
    if (acq_id := meta.get('acquisition', None)) is not None:
        data['bids_meta']['acq_id'] = acq_id

    # Filter provenance values that aren't in whitelist
    prov = in_data['provenance']
    data['provenance'] = {k: prov[k] for k in PROV_WHITELIST if k in prov}

    # Hash fields that may contain personal information
    data['bids_meta'] = _hashfields(data['bids_meta'])

    data['bids_meta']['modality'] = modality

    if email:
        data['provenance']['email'] = email

    headers = {'Authorization': auth_token, 'Content-Type': 'application/json'}

    start_message = messages.QC_UPLOAD_START.format(url=endpoint)
    config.loggers.interface.info(start_message)

    errmsg = None
    try:
        # if the modality is bold, call "bold" endpoint
        response = requests.post(
            f'{endpoint}/{modality}',
            headers=headers,
            data=orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY),
            timeout=15,
        )
    except requests.ConnectionError as err:
        errmsg = ('Error uploading IQMs: Connection error:', f'{err}')
    except requests.exceptions.ReadTimeout as err:
        errmsg = (f'Error uploading IQMs: Server {endpoint} is down.', f'{err}')

    if errmsg is not None:
        response = Bunch(status_code=1, text='\n'.join(errmsg))

    return response, data


def _get_modality(in_iqms, modality=None):
    """Read the modality from the metadata next to the IQMs, or fall back to ``modality``."""
    meta = orjson.loads(Path(in_iqms).with_suffix('.json').read_bytes())['bids_meta']
    return meta.get('modality', None) or meta.get('suffix', None) or modality


def _hashfields(data):
    from hashlib import sha256

    for name in HASH_BIDS:
        if name in data:
            data[name] = sha256(data[name].encode()).hexdigest()

    return data
