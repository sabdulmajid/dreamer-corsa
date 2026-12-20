"""Distance-aligned RISE analysis after driving. No controller reads this file.

Use the audited Motion 04 drive.jsonl, the original Dreamer 55 states.json,
the student's states.json and the student's independent game audit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACE = ROOT / 'evidence/pace'
LENGTH = 5340
FIELDS = ('speed_kmh', 'yaw_rate_rad_s', 'lateral_offset_m', 'steering', 'signed_pedal')


def read(path):
    return json.loads(path.read_bytes())


def timed(rows):
    """Current sensors with the requested action recorded on the following state."""
    samples = []
    for row, following in zip(rows, rows[1:]):
        info, state = row['info'], row['state']
        nxt = following['state']
        if (info['track_id'] != 'rwanda_official_short' or info['vehicle'] != 'lc26'
                or info['teacher_enabled'] or nxt['tick'] - state['tick'] != 20):
            raise ValueError('Incorrect track, controller or control frequency')
        if info['native_out_lap']:
            continue
        d = info['track_s_m']
        if samples and d <= samples[-1][0]:
            break
        samples.append([d, state['speed_mps'] * 3.6, state['yaw_rate'],
                        info['lateral_offset_m'], *nxt['requested_action']])
    result = np.asarray(samples, np.float64).reshape(-1, len(FIELDS) + 1)
    if (not np.isfinite(result).all() or (len(samples) and
            (result[0, 0] > 5 or result[-1, 0] > LENGTH or np.any(np.diff(result[:, 0]) > 5)))):
        raise ValueError('Incomplete or nonfinite distance series')
    return result


def load(path, audit, motion=False):
    payload = path.read_bytes()
    if motion:
        status, expected = audit, audit['drive_sha256']
    else:
        if not all(audit[k] for k in ('trace_integrity_passed', 'current_fidelity_verified',
                                      'source_artifacts_verified')):
            raise ValueError('Run the independent game audit first')
        status, = audit['episodes']
        expected = status['files_sha256']['states.json']
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError('State log does not match its audit')
    rows = [json.loads(row) for row in payload.splitlines()] if motion else json.loads(payload)
    a = timed(rows)
    clean = status['native_valid_lap']
    if clean and (not len(a) or a[-1, 0] < LENGTH - 5):
        raise ValueError('A valid lap needs continuous forward coverage')
    return a, dict(checkpoint_sha256=audit['checkpoint_sha256'], state_log_sha256=expected,
                   valid_lap=clean, native_ms=status['native_lap_ms'] if clean else None,
                   reason=status['termination_reason'])


def sample(a, stations):
    if not len(a) or np.min(stations) < a[0, 0] or np.max(stations) > a[-1, 0]:
        raise ValueError('Refusing to extrapolate beyond the recorded drive')
    return np.stack([np.interp(stations, a[:, 0], series) for series in a[:, 1:].T], axis=1)


def compare(teacher, baseline, student):
    traces = {'motion04': teacher, 'original55': baseline, 'student': student}
    limit = min((a[-1, 0] if len(a) else 0) for a in traces.values())
    stations = np.arange(5, min(LENGTH, limit + 1e-8), 5)
    summary = dict(stations=len(stations), last_station_m=int(stations[-1]) if len(stations) else None)
    if not len(stations):
        return summary
    values = {k: sample(v, stations) for k, v in traces.items()}
    summary['mean_absolute_difference_from_motion04'] = {}
    for name in ('original55', 'student'):
        delta = np.abs(values[name] - values['motion04'])
        summary['mean_absolute_difference_from_motion04'][name] = dict(zip(FIELDS, delta.mean(0).tolist()))
    return summary


def main(teacher, baseline, student, audit):
    t, t_info = load(teacher, read(PACE / 'race04-audit.json'), motion=True)
    b, b_info = load(baseline, read(PACE / 'dreamer-55-audit.json'))
    s, s_info = load(student, read(audit))
    return dict(kind='rise_distance_aligned_trajectory_comparison',
                motion04=t_info, original55=b_info, student=s_info,
                method=('Exclude the approach and terminal observation. Pair each observation with '
                        'the request at the next physics block. Linearly interpolate onto 5 m stations '
                        'along the track centerline. Stop at the shortest continuously forward trace. '
                        'All stations have equal weight.'),
                limits=('Each policy drove its own line. Differences describe realized trajectories. '
                        'They are not errors on identical inputs. A partial attempt can only be compared '
                        'over the common prefix. Geometry only enters this analysis after driving.'),
                **compare(t, b, s))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('teacher', 'baseline', 'student', 'audit', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    report = main(args.teacher, args.baseline, args.student, args.audit)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
