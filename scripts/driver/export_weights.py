"""Maintainer export from two specific, hash-pinned private LC26 checkpoints.

Run with PYTHONPATH=python:. python -m scripts.driver.export_weights
    HIGHER_TARGET_AGENT_PKL EARLY_BRAKE_AGENT_PKL OUTPUT_NPZ
"""
import argparse
import hashlib
import io
from pathlib import Path
import pickle
import re

import numpy as np

from corsa_learning.portable import BASELINE_SHA256, POLICY_KEYS, SOURCE_SHA256, WEIGHTS_SHA256
from corsa_learning.visual_actor import validate_adapter


def _extract(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Unrecognized private checkpoint. Refusing to unpickle.')
    saved = pickle.loads(data)
    adapter = saved['visual_adapter']
    validate_adapter(adapter, 640)
    arrays = {k: v for k, v in saved['params'].items() if re.match(POLICY_KEYS, k)}
    arrays.update({f'camera/{k}': v for k, v in adapter['camera'].items()})
    arrays['projection'] = adapter['projection']
    for key, value in arrays.items():
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f'Invalid parameter {key}')
    return arrays


def export_weights(adjusted_path, baseline_path, output):
    adjusted = _extract(adjusted_path, SOURCE_SHA256)
    baseline = _extract(baseline_path, BASELINE_SHA256)
    # Preserve the original float32 values. Dividing by 1.04 can lose precision.
    if adjusted.keys() != baseline.keys() or any(
            not np.array_equal(v, baseline[k]) for k, v in adjusted.items() if k != 'camera/w2'):
        raise ValueError('The two policies differ outside the speed calibration')
    matrix = baseline['camera/w2'].copy()
    matrix[:, 1] *= 1.04
    if not np.array_equal(adjusted['camera/w2'], matrix):
        raise ValueError('Unexpected speed calibration')
    adjusted['baseline/w2'] = baseline['camera/w2']

    stream = io.BytesIO()
    np.savez(stream, **dict(sorted(adjusted.items())))
    data = stream.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f'Unexpected release digest {digest}')
    with output.open('xb') as dest:
        dest.write(data)
    print(f'{digest}  {output.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('adjusted', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export_weights(args.adjusted, args.baseline, args.output)
