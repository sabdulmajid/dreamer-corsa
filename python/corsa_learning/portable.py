"""Load the two published LC26 camera policies into a fresh size1m agent.

This archive is for inference only. The training optimizer, critic, replay,
configuration, counters and original pickles are deliberately absent.
"""
import hashlib
import io
from pathlib import Path

import numpy as np

from .policy import PolicyReadout
from .visual_actor import VARIANT, camera_init, validate_adapter


# The two source digests come from evidence/speed/calibration.json.
SOURCE_SHA256 = '3486cd8764f546276d34cbb4f9aeaac1b5538e39d8566032de4c6ccc3c8f7530'
BASELINE_SHA256 = 'fbcb61adffb392b4a43d38646c28da6195abc87796334433ddbe7ba5f6ecda13'
WEIGHTS_SHA256 = '78460e15763b0c5a7954765cbc59cfd81a2a22dd68bf46538a033986acf5fd12'
POLICY_KEYS = r'^(enc|dyn|dec|pol)/'


def load_policy(agent, path, *, baseline=False):
    """Restore mean-action inference. Set baseline=True for the unscaled RISE targets."""
    with Path(path).open('rb') as stream:
        data = stream.read(4 * 1024 * 1024 + 1)
    if hashlib.sha256(data).hexdigest() != WEIGHTS_SHA256:
        raise ValueError('LC26 weights SHA-256 mismatch. Check the release and download again.')

    # Parse the same bytes we verified. Never deserialize Python objects.
    names = camera_init(0).keys()
    expected = set(agent.policy_keys) | {f'camera/{k}' for k in names} | {
        'projection', 'baseline/w2'}
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(expected):
            raise ValueError('LC26 weights do not match the policy architecture')
        params = {k: archive[k] for k in agent.policy_keys}
        camera = {k: archive[f'camera/{k}'] for k in names}
        if baseline:
            camera['w2'] = archive['baseline/w2']
        adapter = dict(variant=VARIANT, camera=camera, projection=archive['projection'])
    for key, value in params.items():
        if (value.shape != agent.policy_params[key].shape or value.dtype != np.float32
                or not np.isfinite(value).all()):
            raise ValueError(f'Invalid LC26 parameter {key}')
    validate_adapter(adapter, agent.policy_params['pol/mlp/linear0/kernel'].shape[0])

    # The actor's recurrent sampling uses the action counter. Start at step zero.
    agent.load(dict(params=params, counters=dict(updates=0, actions=0)), regex=POLICY_KEYS)
    return PolicyReadout(agent, 'mean', adapter)
