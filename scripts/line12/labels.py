"""Offline LC26 supervision from TRAIN drives. Never import in the live policy.

Use the demonstrated path over the next 8, 16 and 32 metres of travelled arc.
In vehicle coordinates right is -X and forward is +Z. Neither the global poses
nor track progress used to make these labels are saved in the training arrays.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'evidence/pace/high-speed-data.json'
MANIFEST_SHA = 'f9726a795751ab0f4bbaee0b160612b792ae0d3a19912af4efccbdc57f121532'
HORIZONS = np.array([8., 16., 32.])


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def axes(quats):
    """Rotate the vehicle's right and forward unit vectors into the world frame."""
    check(np.allclose(np.linalg.norm(quats, axis=1), 1, atol=1e-6, rtol=0), 'Quaternion norm')
    x, y, z, w = quats.T
    right = -np.column_stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)))
    forward = np.column_stack((2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)))
    return right, forward


def relative(origin, quat, points):
    delta = points - origin[:, None]
    return tuple(np.einsum('nhk,nk->nh', delta, axis) for axis in axes(quat))


def interpolate(query, steps, values):
    return np.stack([np.interp(query, steps, column) for column in values.T], axis=-1)


def ahead(origin, quat, pos, speed, distance):
    """Interpolate inside one recording only. Mask every unavailable horizon."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    check(np.all(np.diff(arc) > 0), 'Stationary or repeated sample')
    query = distance[:, None] + HORIZONS
    valid = (distance[:, None] >= 0) & (query <= arc[-1])
    locs = interpolate(query, arc, pos)
    line, longitudinal = relative(origin, quat, locs)
    future = np.interp(query, arc, speed)
    out = {key: np.where(valid, arr, 0.).astype(np.float32) for key, arr in
           [('line', line), ('longitudinal', longitudinal), ('lookahead_speed', future)]}
    return dict(**out, valid=valid)


def pose(rows):
    """Read one gated RISE TRAIN drive, including the final state."""
    for i, row in enumerate(rows):
        info, state = row['info'], row['state']
        check(info['track_id'] == 'rwanda_official_short' and info['track_split'] == 'train'
              and info['vehicle'] == 'lc26' and info['mode'] == 'agent'
              and state['tick'] == 20*i and info['native_physics_time_ms'] == 40*i
              and all(info[key] is False for key in
                      ('teacher_enabled', 'teacher_recommendations_allowed', 'ai_autopilot',
                       'native_ai_execution_enabled', 'human_input_enabled', 'auto_recovery_enabled')),
              'Wrong drive, tick, split or control mode')
    pos = np.array([r['state']['position'] for r in rows])
    quat = np.array([r['state']['quaternion'] for r in rows])
    motion = np.array([[r['state']['speed_mps'], r['state']['yaw_rate']] for r in rows], np.float32)
    timed = np.array([not r['info']['native_out_lap'] for r in rows])
    s = np.array([r['info']['track_s_m'] for r in rows]) - (~timed)*5340.
    if rows[-1]['info']['native_last_lap_valid']:
        s[-1] += 5340.
    check(np.all(np.diff(s) > 0) and np.max(np.diff(s)) < 5, 'Reversed or skipped progress')
    step = np.diff(pos, axis=0)
    forward = axes(quat[:-1])[1]
    check(np.all((step*forward).sum(1) > 0), 'Car heading and displacement disagree')
    return pos, quat, motion, timed, s


def teacher(root, entry):
    from scripts.distill.fit_camera import inverse_steer
    archive = root / 'high-speed-data' / entry['file']
    trace = root / archive.stem / 'drive.jsonl'
    check(digest(archive) == entry['sha256'] and digest(trace) == entry['drive_sha256'],
          'Changed Motion drive')
    with trace.open() as f:
        rows = list(map(json.loads, f))
    pos, quat, motion, timed, s = pose(rows)
    n = len(rows)-1
    last = rows[-1]['info']
    check(n == entry['transitions'] and last['native_last_lap_valid']
          and last['native_last_lap_ms'] == entry['native_lap_ms']
          and last['first_failure_tick'] is None and not last['off_track_time_s']
          and not last['wall_contact_time_s'], 'Invalid teacher lap')
    with np.load(archive, allow_pickle=False) as z:
        action = z['action']
        crop = z['image'][:-1,12:36].copy()
        check(crop.shape == (n,24,64,3) and crop.dtype == np.uint8 and
              np.array_equal(z['proprio'], motion) and np.array_equal(
                  np.asarray([r['state']['requested_action'] for r in rows[1:]], np.float32),
                  action), 'Misaligned camera, state or action')
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    future = ahead(pos[:-1], quat[:-1], pos, motion[:,0], arc[:-1])
    bend = (100*inverse_steer(action, motion[:-1])).astype(np.float32)
    speed = motion[:-1,0].copy()
    episode = np.full(n, int(archive.stem[-2:]), np.int8)
    out = dict(crop=crop, proprio=motion[:-1], action=action, bend=bend, speed=speed,
               episode=episode, timed=timed[:-1], lateral_offset=np.zeros(n, np.float32), **future)
    return out, (pos, motion[:,0], s, arc, bend)


def teachers(root):
    check(digest(MANIFEST) == MANIFEST_SHA, 'Wrong Motion manifest')
    entries = json.loads(MANIFEST.read_bytes())['episodes'][1:]
    check([r['file'] for r in entries] == ['race02.npz','race03.npz','race04.npz'], 'Split')
    data, paths = zip(*(teacher(root, entry) for entry in entries))
    return data, paths, entries


# Pin the scored RISE runs separately. No generated circuit is a training input.
STUDENT_AUDITS = (
    ('smooth11/local-verified.json', '17ea57c986275455692be45bc81ad226c4c7883848a607bfd254593602ce0f25'),
    ('wat-smooth/audit/v1/1-825142.json', '3402ef87e9406e70060107ffaa30b795586b12f31d0d7a98c2ca25d969776e89'),
    ('wat-smooth/audit/v1/2-825144.json', 'fbb092d73370e49b521e3f25b61975e2d5a2c21cf0a43becb68ccb5e3711b16c'),
    ('wat-smooth/audit/v1/3-825146.json', 'ae6df042f0c555b00083abef6c2d2ba0f0174e36c9d707019d2e17c7f531bdd5'),
)


def clean_prefix(rows):
    """Also exclude the action immediately before the first unclean observation."""
    for i, row in enumerate(rows):
        info = row['info']
        if (info['off_track_time_s'] or info['wall_contact_time_s']
                or info['first_failure_tick'] is not None or info['native_lap_invalid']):
            return rows[:i]
    return rows


def relabel(paths, origin, quat, progress):
    """Measure each expert's future path relative to the student's current pose.

    Match by route progress only once, then advance by actual expert arc length.
    Right-positive lateral_offset is the position of the expert relative to the car.
    """
    targets = []
    for pos, speed, s, arc, bend in paths:
        check(np.all((progress >= s[0]) & (progress <= s[-2])), 'Teacher coverage')
        at = np.interp(progress, s, arc)
        expert = interpolate(progress, s, pos)
        offset = relative(origin, quat, expert[:, None, :])[0][:,0]
        future = ahead(origin, quat, pos, speed, at)
        targets.append(dict(**future, lateral_offset=offset, speed=np.interp(progress, s, speed),
                            bend=np.interp(progress, s[:-1], bend)))
    valid = np.logical_and.reduce([t['valid'] for t in targets])
    out = {}
    for key in targets[0]:
        if key == 'valid':
            continue
        value = np.median([t[key] for t in targets], axis=0).astype(np.float32)
        if value.ndim == 2:
            value[~valid] = 0.
        out[key] = value
    return dict(**out, valid=valid)


def recovery(folder, result, paths, episode):
    trace, inputs = folder/'trace.jsonl.gz', folder/'inputs.npz'
    check(result['track_id'] == 'rwanda_official_short' and result['driver'] == 'gain-1.12'
          and result['actions'] == result['reproduced_actions'] and not result['smoke']
          and digest(trace) == result['trace_sha256'] and digest(inputs) == result['inputs_sha256'],
          'Unverified RISE recovery drive')
    with gzip.open(trace, 'rt') as f:
        rows = list(map(json.loads, f))
    check(len(rows) == 1+result['actions'], 'Incomplete drive')
    rows = clean_prefix(rows)
    check(len(rows) > 1, 'Empty drive')
    pos, quat, motion, timed, s = pose(rows)
    keep = ((s[:-1] >= max(t[2][0] for t in paths)) &
            (s[:-1] <= min(t[2][-2] for t in paths)))
    targets = relabel(paths, pos[:-1][keep], quat[:-1][keep], s[:-1][keep])
    action = np.asarray([r['action'] for r in rows[:-1]], np.float32)
    check(np.array_equal(action, np.asarray(
        [r['state']['requested_action'] for r in rows[1:]], np.float32)), 'Action misalignment')
    with np.load(inputs, allow_pickle=False) as z:
        crop = z['image'][:len(rows)-1,12:36][keep]
    n = len(crop)
    check(crop.shape == (n,24,64,3) and crop.dtype == np.uint8, 'Camera shape')
    data = dict(crop=crop, proprio=motion[:-1][keep], action=action[keep],
                episode=np.full(n, episode, np.int8), timed=timed[:-1][keep], **targets)
    audit = {key:result[key] for key in ('arm','policy_seed','trace_sha256','inputs_sha256',
                                         'actions','native_valid_lap','termination_reason')}
    audit.update(episode=episode, clean_transitions=len(rows)-1, kept=n)
    return data, audit


def students(root, paths):
    data, sources = [], []
    for idx, (file, sha) in enumerate(STUDENT_AUDITS):
        manifest = root / file
        check(digest(manifest) == sha, 'Changed action replay audit')
        base = root / ('smooth11/local' if idx == 0 else 'wat-smooth/live')
        for result in json.loads(manifest.read_bytes()):
            folder = base / f"{result['policy_seed']}-{result['arm']}"
            arrays, source = recovery(folder, result, paths, 10+len(data))
            source.update(audit_sha256=sha)
            data.append(arrays)
            sources.append(source)
            print(folder.name, 'clean recovery rows', len(arrays['crop']), flush=True)
    check(len(data) == 16 and len({v['trace_sha256'] for v in sources}) == 16, 'Wrong run set')
    return data, sources


def write(folder, name, data, sources):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name+'.npz')
    summary = folder / (name+'.json')
    check(not path.exists() and not summary.exists(), 'Choose a new destination')
    arrays = {key:np.concatenate([row[key] for row in data]) for key in data[0]}
    n = len(arrays['crop'])
    check(all(len(arr) == n and np.isfinite(arr).all() for arr in arrays.values()), 'Invalid array')
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    stats = dict(count=n, timed=int(arrays['timed'].sum()), valid=arrays['valid'].sum(0).tolist(),
                 horizons_m=HORIZONS.tolist(), source_manifest_sha256=MANIFEST_SHA,
                 speed_percentiles_mps=np.percentile(arrays['speed'], [0,25,50,75,100]).tolist(),
                 episodes=sources, sha256=digest(path), code_sha256=digest(Path(__file__)),
                 fields={k:[str(a.dtype), list(a.shape)] for k,a in arrays.items()})
    with summary.open('x') as stream:
        json.dump(stats, stream, allow_nan=False, indent=2)
    print(name, n, 'timed', stats['timed'], 'valid', stats['valid'], 'sha256', stats['sha256'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motion', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--student-root', type=Path, help='Optional parent of smooth11 and wat-smooth')
    a = p.parse_args()
    data, paths, sources = teachers(a.motion)
    write(a.out, 'train', data, sources)
    if a.student_root:
        extra, runs = students(a.student_root, paths)
        write(a.out, 'recover', extra, runs)


if __name__ == '__main__':
    main()
