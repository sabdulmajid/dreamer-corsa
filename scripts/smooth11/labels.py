"""Counterfactual speed labels only. No ghost inputs to a policy or simulator."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.distill.fit_camera import CenterlineTeacher, Pace, envelope, measured_speed, profile
from scripts.evidence.audit_game import sha256, require

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = 'c2b6472934f2722ca021979a879271f0d66b2e08e9a16a455f76915b381a76ea'


def study(motion, ghost):
    road = CenterlineTeacher()
    fitted = json.loads((ROOT/'evidence/limit/d-training.json').read_bytes())['learners']['d']
    cfg = fitted['settings']
    settings = Pace(max_speed_mps=cfg['ceiling'], lateral_accel_mps2=cfg['lateral'],
                    brake_mps2=cfg['braking'], acceleration_mps2=cfg['acceleration'],
                    reserve_m=cfg['reserve'], lookahead_s=cfg['lookahead'])
    meta = json.loads((ROOT/'evidence/pace/high-speed-data.json').read_bytes())
    profiles = []
    for entry in meta['episodes'][1:]:
        p = motion/'high-speed-data'/entry['file']
        drive = motion/p.stem/'drive.jsonl'
        require(sha256(drive) == entry['drive_sha256'] and sha256(p) == entry['sha256'],
                'Motion data mismatch')
        with drive.open() as stream, np.load(p, allow_pickle=False) as data:
            curve,_ = measured_speed(list(map(json.loads, stream)), data, road.length)
            profiles.append(curve)
    require(len(profiles) == 3 and sha256(ghost) == REFERENCE, 'Wrong source recordings')
    a = json.loads(ghost.read_bytes())
    raw = np.array(a['data']).reshape(-1, 14)
    s = raw[:, 1].copy()
    s[-1] += road.length
    require(np.all(np.diff(s)>0) and raw[-1,0] > a['lapTimeMs']/1000, 'Ghost timing error')
    grid = np.arange(road.length)
    # The last sample already crossed the line. Use it only to interpolate the seam.
    leader = np.interp(grid, s, raw[:,9]/3.6)
    old = envelope(road, profiles, settings, cfg['fraction'])
    require(np.allclose(np.percentile(old,[0,25,50,75,100]), fitted['target_percentiles_mps'],
                        atol=1e-6, rtol=0), 'Did not reproduce training targets')
    add = envelope(road, [*profiles, leader], settings, cfg['fraction'])
    replace = envelope(road, [leader], settings, cfg['fraction'])
    limit = profile(road, settings)

    def change(speed):
        delta = (speed-old)*3.6
        return dict(mean_change_kmh=round(delta.mean(),4),
                    changed_at_least_1_kmh_m=int(np.sum(abs(delta)>=1)),
                    faster_at_least_5_kmh_m=int(np.sum(delta>=5)),
                    slower_at_least_5_kmh_m=int(np.sum(delta<=-5)),
                    linked_to_geometry_m=int(np.sum(abs(speed-limit)<1e-6)),
                    median_kmh=round(np.median(speed)*3.6,3))

    markers = json.loads((ROOT/'vendor/librecorsa/public/tracks/rwanda_official_short/track_data.json').read_bytes())['turns']
    turns = []
    for item in markers:
        idx = int(item['sApprox'])
        turns.append(dict(turn=item['number'], m=idx, **{
            key:round(val[idx]*3.6,2) for key,val in
            [('recorded_kmh',leader),('current_kmh',old),('with_fourth_kmh',add),
             ('leader_only_kmh',replace),('geometry_kmh',limit)]}))
    return dict(reference_sha256=REFERENCE, settings=cfg, length_m=len(grid),
                prior_percentiles_verified=True, current=change(old), as_fourth=change(add),
                leader_only=change(replace), markers=turns)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion', type=Path, required=True)
    parser.add_argument('--ghost', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    result = study(a.motion, a.ghost)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
