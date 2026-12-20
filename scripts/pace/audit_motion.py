"""Replay a RISE motion driver and audit its original-game recording.

PYTHONPATH=python python scripts/pace/audit_motion.py RUN --output REPORT --require-lap
A pilot or a failed attempt can be inspected without --require-lap.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from corsa_env import ROOT
from corsa_env.game_lap import valid_native_lap
from corsa_env.transport import JsonProcess, node_binary

sys.path.insert(0, str(ROOT))
from scripts.evidence.audit_game import (
    TRAIN_APP_COMMIT, audit_frames, audit_records, digest_text, read_json,
    require, sha256,
)

TRACK = 'rwanda_official_short'
TRACK_HASH = '3ca057f78bc6d5e0f217873cc8fa38e4809f932cc318c12097e7612571b9b79a'
SOURCES = ('drive.py', 'motion.mjs', 'readout.mjs')
HERE = Path(__file__).resolve().parent


def check_files(folder, start, result):
    require(all(result.get(k) == v for k, v in start.items()), 'Run identity changed')
    require(start['screen_only'] is False and start['controller'] == 'rise-motion-v1'
            and start['inputs'] == ['speed_mps', 'yaw_rate']
            and start['simulator'] == TRAIN_APP_COMMIT and start['training_circuit'] == TRACK
            and digest_text(start['project'], length=40) and type(start['dirty']) is bool
            and (start['action_hz'], start['physics_hz']) == (25, 500), 'Unexpected drive profile')
    track = ROOT / 'vendor/librecorsa/public/tracks' / TRACK / 'track_data.json'
    require(start['track_sha256'] == TRACK_HASH == sha256(track), 'Wrong RISE geometry')
    for name in SOURCES:
        require(start['sources'].get(name) == sha256(HERE / name), f'Execution source changed: {name}')
    for key, filename in [('checkpoint', 'model.json'), ('camera', 'camera.npz'),
                          ('drive', 'drive.jsonl'), ('video', 'native-canvas.mp4')]:
        require(result[key + '_sha256'] == sha256(folder / filename), f'Changed file: {filename}')


def replay(model, records):
    """Start with fresh integrators. Only speed and yaw cross the inference boundary."""
    actor = JsonProcess([node_binary(ROOT), str(HERE / 'readout.mjs'), str(model.resolve())], ROOT)
    try:
        require(actor.receive() == {'sha256': sha256(model)}, 'Different model loaded')
        require(records[-1]['output'] is None, 'Terminal action present')
        actions = np.zeros((len(records), 2), np.float32)
        for i, row in enumerate(records[:-1]):
            s = row['state']
            out = actor.request('act', speed=float(np.float32(s['speed_mps'])),
                                yaw=float(np.float32(s['yaw_rate'])))
            require(out == row['output'], f'Sensor-only replay mismatch at decision {i}')
            actions[i] = out['action']
            nxt = records[i + 1]
            require(nxt['state']['requested_action'] == out['action']
                    and all(c['requested_action'] == out['action']
                            for c in nxt['info']['applied_controls_per_tick']),
                    f'Command substitution at decision {i}')
        return actions
    finally:
        actor.close()


def compare_feedback(model, records, actions):
    """Rebuild the odometer from speed. Remove feedback at those same distances only."""
    w = np.asarray(model['weights'], float)
    require(w.ndim == 2 and w.shape[1] == 6 and np.all(np.isfinite(w))
            and w[0, 0] == 0 and np.all(np.diff(w[:, 0]) > 0), 'Invalid spline')
    speed = np.array([r['state']['speed_mps'] for r in records[:-1]], np.float32).astype(float)
    distance = np.r_[0., np.cumsum(.02 * (speed[:-1] + speed[1:]))]
    logged = np.array([[r['output'][k] for k in ('distance', 'targetV', 'targetR')]
                       for r in records[:-1]])
    values = np.column_stack([np.interp(distance, w[:, 0], w[:, j]) for j in range(5)])
    require(np.allclose(distance, logged[:, 0], rtol=0, atol=1e-8)
            and np.allclose(values[:, 1:3], logged[:, 1:3], rtol=0, atol=1e-8),
            'Saved distance or targets disagree with independent interpolation')
    nominal = np.clip(values[:, 3:5], -1., 1.).astype(np.float32)
    difference = np.abs(actions[:-1].astype(float) - nominal)

    def summary(change):
        return dict(mean_absolute_change=round(float(change.mean()), 7),
                    largest_absolute_change=round(float(change.max()), 7),
                    decisions_with_change_ge_0_01=int((change >= .01).sum()))

    return dict(decisions=len(distance), steering=summary(difference[:, 0]),
                signed_pedal=summary(difference[:, 1]),
                speed_tracking_rmse_kmh=round(float(np.sqrt(np.mean((speed - values[:, 1])**2)) * 3.6), 4),
                scope='All decisions including the approach. Compare bounded commands with and '
                      'without feedback at the same observed distance. This does not measure how '
                      'the car would drive without feedback.')


def drive_profile(records, start, result):
    first, final = records[0]['info'], records[-1]['info']
    require(first['track_id'] == TRACK and first['track_length_m'] == 5340
            and first['valid_progress_m'] == first['route_progress_m'] == 0
            and first['native_out_lap'] is True and first['native_current_lap_ms'] == 0,
            'Expected original RISE reset')
    setup = first['fidelity']['driving_setup']
    require(setup['tireCompound'] == 'soft' and setup['fuelKg'] == 35
            and setup['chassisSetup'] and not any(setup['chassisSetup'].values()),
            'Unexpected tyres, fuel or chassis')
    for row in records:
        info = row['info']
        require(info['seed'] == start['seed'] and info['max_steps'] == start['steps_limit']
                and info['initial_speed_mps'] == 5 and info['track_split'] == 'train'
                and info['backend'] == 'game' and info['venue_id'] == 'rise_motordrome'
                and info['reference_profile']['applies_speed_cap_to_external_actor'] is False,
                'Unexpected session')
    end = records[-1]['state']
    require(result['steps'] == end['step_id'] <= start['steps_limit']
            and result['simulation_seconds'] == end['sim_time']
            and result['reason'] == final['termination_reason'] is not None
            and result['contact_s'] == final['wall_contact_time_s']
            and result['departure_s'] == final['off_track_time_s']
            and result['native_ms'] == final['native_last_lap_ms']
            and result['sectors_ms'] == final['native_sector_times_ms']
            and result['valid_lap'] is valid_native_lap(final), 'Reported outcome mismatch')


def timed_window(records):
    """Return half-open native tick indices. Reset includes an untimed approach."""
    info = [row['info'] for row in records]
    require(valid_native_lap(info[-1]), 'Not a valid game lap')
    require(all(row['state']['speed_mps'] > 0 and row['info']['native_lap_invalid'] is False
                and row['info']['first_failure_tick'] is None for row in records),
            'Reverse, stop or invalid lap segment')
    crossings = [i for i in range(1, len(info))
                 if info[i-1]['track_s_m'] - info[i]['track_s_m'] > 2670]
    require(len(crossings) == 2 and crossings[-1] == len(records) - 1, 'Expected two line crossings')
    a, b = crossings
    begin, end = (i * 40 - info[i]['native_current_lap_ms'] for i in crossings)
    sectors = info[-1]['native_sector_times_ms']
    require(all(isinstance(x, int) and x % 2 == 0 for x in [begin, end, *sectors])
            and 0 < begin < end and end - begin == sum(sectors) == info[-1]['native_last_lap_ms'],
            'Lap clock or sector total mismatch')
    for i, r in enumerate(info):
        elapsed = i * 40
        origin = 0 if i < a else begin if i < b else end
        require(r['native_out_lap'] is (i < a) and r['native_current_lap_ms'] == elapsed - origin
                and (i not in crossings or 0 <= elapsed - origin < 40), 'Discontinuous lap clock')
    return begin // 2, end // 2


def braking_zones(records, begin, end):
    """Group requested brake intervals within 240 ms. Find speed lows up to 1.2 s after release."""
    v = np.array([r['state']['speed_mps'] * 3.6 for r in records])
    brake = np.array([r['output']['action'][1] <= -.05 for r in records[:-1]])
    indices = np.flatnonzero(brake)
    indices = indices[(indices * 20 >= begin) & (indices * 20 < end)]
    if not len(indices):
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 7) + 1)
    zones = []
    for j, group in enumerate(groups):
        i = int(group[0])
        stop = min((end + 19) // 20, int(group[-1]) + 32)
        if j + 1 < len(groups):
            stop = min(stop, int(groups[j+1][0]))
        low = i + int(np.argmin(v[i:stop]))
        if v[i] - v[low] < 25:
            continue
        a, b = records[i]['info'], records[low]['info']
        zones.append(dict(video_seconds=round(i / 25, 2), brake_start_m=round(a['track_s_m'], 1),
                          sampled_minimum_m=round(b['track_s_m'], 1),
                          distance_to_minimum_m=round(b['valid_progress_m'] - a['valid_progress_m'], 1),
                          entry_kmh=round(float(v[i]), 2), minimum_kmh=round(float(v[low]), 2)))
    return zones


def metrics(records):
    begin, end = timed_window(records)
    # Each record after reset contains the controls for the preceding 20 ticks.
    ticks = [c for row in records[1:] for c in row['info']['applied_controls_per_tick']][begin:end]
    require(len(ticks) == end - begin, 'Incomplete timed controls')
    commands = np.array([c['requested_action'][1] for c in ticks])
    speed = np.array([r['state']['speed_mps'] for r in records]) * 3.6
    timed = speed[(begin + 19) // 20:(end + 19) // 20]
    require(len(timed) > 0, 'No timed samples')

    def pct(values):
        return round(float(np.mean(values)) * 100, 3)

    return dict(
        start_ms=begin * 2, finish_ms=end * 2, timed_ticks=len(ticks),
        sectors_ms=records[-1]['info']['native_sector_times_ms'],
        average_kmh=round(5340 * 3.6 * 500 / (end - begin), 3),
        average_basis='5340 m official circuit length divided by game lap time',
        sampled_speed_hz=25, first_sample_kmh=round(float(timed[0]), 3),
        peak_kmh=round(float(timed.max()), 3), minimum_kmh=round(float(timed.min()), 3),
        requested_throttle_ge_95_pct=pct(commands >= .95),
        requested_brake_ge_05_pct=pct(commands <= -.05),
        applied_throttle_ge_95_pct=pct([c['throttle'] >= .95 for c in ticks]),
        applied_brake_ge_05_pct=pct([c['brake'] >= .05 for c in ticks]),
        pedal_basis='Percent of native ticks between the two timing line crossings. Applied values include game aids.',
        braking_zones=braking_zones(records, begin, end),
        braking_basis='Requested brake >=5%, gaps <=240 ms, speed drop >=25 km/h. '
                      'Find the minimum through 1.2 s after release or before the next group. '
                      'Distances follow the track center. Speed minima need not coincide with apexes.')


def check_video(folder, records, images):
    """Also compare each decoded MP4 image to the captured 64 px image at that step."""
    import av
    require(images.shape == (len(records), 64, 64, 3) and images.dtype == np.uint8,
            'Camera dimensions or type changed')
    meta = read_json(folder / 'native-canvas.json')
    first = records[0]['info']
    require(meta['profile'] == {k: first[k] for k in ('environment', 'vehicle', 'track_id',
            'camera', 'renderer', 'fidelity')}, 'Recording profile mismatch')
    proof = audit_frames(folder, records, images)
    mid = next((i for i, r in enumerate(records) if r['info']['valid_progress_m'] >= 2670), None)
    for name, index in [('start', 0), ('midlap', mid), ('end', len(records) - 1)]:
        if index is not None:
            require(read_json(folder / f'native-{name}.json')['frame_index'] == index
                    and f'native-{name}' in proof['lossless_native_snapshots_verified'],
                    'Snapshot at wrong time')
    # The game uses a whole-canvas bilinear sample at pixel centres.
    y = (np.arange(64) + .5) * 720 / 64 - .5
    iy, ix = y.astype(int)[:, None], np.arange(64)[None, :] * 20 + 9
    weight = (y - y.astype(int))[:, None, None]
    worst = 0.
    with av.open(str(folder / 'native-canvas.mp4')) as video:
        for frame, saved in zip(video.decode(video=0), images, strict=True):
            rgb = frame.to_ndarray(format='rgb24')
            rows = [.5 * rgb[iy + j, ix] + .5 * rgb[iy + j, ix + 1] for j in (0, 1)]
            error = np.abs(rows[0] * (1 - weight) + rows[1] * weight - saved).mean()
            worst = max(worst, float(error))
    require(worst <= 12, 'Video inconsistent with camera observations')
    proof['maximum_frame_rgb_mae_0_255'] = round(worst, 4)
    proof['camera_used_by_actor'] = False
    return proof


def check_settings(model):
    expert = dict(model['expert'])
    if 'corner' in expert:
        corners = expert.pop('corner')
        require('front' in expert and isinstance(corners, list) and len(corners) == 7
                and all(type(v) in (int, float) and 0 < v < 2 for v in corners),
                'Invalid training corner targets')
    require(set(model['gain']) == {'speed', 'turn', 'look', 'cross', 'lambda'}
            and set(expert) <= {'grip', 'line', 'front', 'pace', 'cap', 'seed'}
            and all(type(v) in (int, float) and np.isfinite(v)
                    for config in (model['gain'], expert) for v in config.values()),
            'Unexpected model settings')


def audit(folder, require_lap=False):
    start, result = (read_json(folder / name) for name in ('started.json', 'result.json'))
    check_files(folder, start, result)
    model = read_json(folder / 'model.json')
    require(model['kind'] == start['controller'] and digest_text(model['trainingHash']), 'Wrong model')
    check_settings(model)
    with (folder / 'drive.jsonl').open() as file:
        records = [json.loads(line) for line in file]
    drive_profile(records, start, result)
    actions = replay(folder / 'model.json', records)
    proof = audit_records(records, actions=actions)
    require(proof['native_valid_lap'] is result['valid_lap'], 'Lap checks disagree')
    require(not require_lap or result['valid_lap'], 'A clean complete lap is required')
    timed = metrics(records) if result['valid_lap'] else None
    with np.load(folder / 'camera.npz', allow_pickle=False) as archive:
        video = check_video(folder, records, archive['image'])
    return dict(kind='rise_motion_audit_v1', controller=start['controller'], inputs=start['inputs'],
                project=start['project'], project_dirty=start['dirty'], seed=start['seed'],
                vehicle='lc26', camera='tv_pod', assist='semi_pro', realism='full', tyres='soft',
                initial_speed_mps=5, action_hz=25, physics_hz=500, track_length_m=5340,
                initial_fuel_kg=35, automatic_gears=True, automatic_clutch=True,
                max_steps=start['steps_limit'], gains=model['gain'], training_planner=model['expert'],
                offline_feedback=compare_feedback(model, records, actions),
                simulator=start['simulator'], track_sha256=start['track_sha256'],
                checkpoint_sha256=start['checkpoint_sha256'], training_sha256=model['trainingHash'],
                drive_sha256=result['drive_sha256'], camera_sha256=result['camera_sha256'],
                execution_sources={k: start['sources'][k] for k in SOURCES},
                exact_replayed_actions=len(actions)-1, teacher_enabled=False, autopilot_enabled=False,
                off_track_s=result['departure_s'], contact_s=result['contact_s'],
                **proof, timed=timed, video=video,
                scope='Replay uses logged speed and yaw only. The fitted motion profile is circuit-specific. '
                      'The audit checks saved evidence, not a new simulator run. Only retained PNGs allow '
                      'exact verification of full-resolution source pixels.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--require-lap', action='store_true')
    args = parser.parse_args()
    report = audit(args.run, args.require_lap)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
    print(report['native_valid_lap'], report['native_lap_ms'], report['exact_replayed_actions'])
