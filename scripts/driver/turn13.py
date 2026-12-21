"""Match recorded LC26 samples by position around Turn 13, with no interpolation."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[2] / 'evidence/speed8'
MARKS_M = (4623, 4650, 4670, 4693)


def sample(rows, mark):
    # Ignore the run-up, which crosses the end of the same circuit.
    timed = (row for row in rows if not row['info']['native_out_lap'])
    row = min(timed, key=lambda r: abs(r['info']['track_s_m'] - mark), default=None)
    if not row or abs(row['info']['track_s_m'] - mark) > 1:
        return None
    state, info = row['state'], row['info']
    if info['track_id'] != 'rwanda_official_short' or info['teacher_enabled']:
        raise ValueError('Expected an unaided RISE attempt')
    steer, pedal = state['requested_action']
    return dict(step=state['step_id'], position_m=round(info['track_s_m'], 2),
                forward_kmh=round(state['speed_mps'] * 3.6, 2),
                turn_deg_s=round(math.degrees(state['yaw_rate']), 2),
                offset_m=round(info['lateral_offset_m'], 2),
                steering=round(steer, 4), pedal=round(pedal, 4),
                off_track_s=round(info['off_track_time_s'], 3))


def compare(traces):
    records = {}
    for name, path in traces.items():
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        audit = json.loads((EVIDENCE / name / 'audit.json').read_bytes())
        if digest != audit['episodes'][0]['files_sha256']['states.json']:
            raise ValueError(f'{name} does not match the game audit')
        rows = json.loads(raw)
        records[name] = dict(states_sha256=digest,
                             marks={str(m): sample(rows, m) for m in MARKS_M})
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ('rise108', 'rise112', 'apple-m2'):
        parser.add_argument(label, type=Path, metavar=label + '/states.json')
    print(json.dumps(compare(vars(parser.parse_args())), indent=2, allow_nan=False))
