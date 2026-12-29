"""Test the original unfiltered camera estimate at a fixed speed gain."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import portal

from scripts.driver.run import RISE_GAINS
from scripts.evidence.audit_game import sha256, require
from . import drive, check


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gain', required=True, type=float, choices=(1.16, 1.20))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--verify', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--weights', type=Path, default=Path('runs/weights/lc26-rise-v1.npz'))
    p.set_defaults(arm='filtered', url=None)
    a = p.parse_args()
    label = f'gain-{a.gain:.2f}'
    a.out = a.out / label
    original = drive.identity

    def identity(weights):
        return dict(original(weights), target=label, target_sha256=sha256(Path(__file__)))

    # Use the release loader with separate named calibrations for these runs.
    with patch.dict(RISE_GAINS, {label: a.gain}), patch.object(drive, 'BASE', label), \
            patch.object(drive, 'identity', identity):
        if a.verify:
            portal.setup(ipv6=False)
            folder = a.out / f'{a.seed}-{a.arm}'
            row = check.audit(folder, a.weights, replay=True)
            require(row['policy_seed'] == a.seed and row['smoke'] == a.smoke, 'Wrong trial')
            with (folder/'verified.json').open('x') as f:
                json.dump(row, f, indent=2, allow_nan=False)
            print(label, row['native_lap_ms'], row['termination_reason'], row['timed_pct'],
                  row.get('timed',{}).get('mean_abs_100ms'), row['reproduced_actions'])
        else:
            drive.trial(a)
