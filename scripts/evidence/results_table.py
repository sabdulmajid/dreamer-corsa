"""Prepare aggregate game results for publication. Never export raw episode data."""
import argparse
import json
from pathlib import Path

import numpy as np
from game_forecasts import digest, read, verified_windows


def select(mapping, names):
    return {key: mapping[key] for key in names.split()}


def score(episode):
    """Measure error per horizon on the exact action-conditioned comparisons."""
    starts, available, errors, reconstructions = [], [], [], []
    for window, frames in verified_windows(episode):
        starts.append(window['start'])
        if not window['available']:
            continue
        available.append(window['start'])
        reconstructions.extend(float(np.abs(actual.astype(np.float64) - decoded).mean())
            for step, (actual, decoded, _) in frames.items() if step < window['origin'])
        rows = []
        for step in range(window['origin'], window['end_exclusive']):
            actual, estimate, last = frames[step]
            delta = np.stack([estimate, last]).astype(np.float64) - actual
            rows.append(np.stack([np.abs(delta).mean((1, 2, 3)), (delta ** 2).mean((1, 2, 3))]))
        errors.append(rows)
    result = dict(requested_starts=starts, available_starts=available)
    if errors:
        result['observed_reconstruction_mae'] = float(np.mean(reconstructions))
        result['observed_reconstruction_frames'] = len(reconstructions)
        values = np.mean(errors, axis=0)
        for i, name in enumerate(['dreamer', 'repeat_last_observation']):
            result[name] = dict(mae=float(values[:, 0, i].mean()), mse=float(values[:, 1, i].mean()),
                mae_by_step=values[:, 0, i].tolist(), mse_by_step=values[:, 1, i].tolist())
    return result


def summarize(run, report, public):
    record = read(run / 'evaluation.json')
    audit = read(report)
    if (not audit['trace_integrity_passed'] or not audit['current_fidelity_verified']
            or not audit['source_artifacts_verified'] or record['teacher_enabled'] or record['training_writes']
            or audit['checkpoint_sha256'] != record['checkpoint_sha256']
            or audit['evaluation_sha256'] != digest(run / 'evaluation.json')
            or audit['valid_learned_laps'] != record['lap_successes']
            or len(audit['episodes']) != record['episodes']):
        raise ValueError('A complete matching game audit is required')
    result = select(record, 'policy action_readout checkpoint_sha256 training_updates '
        'behavior_cloning_updates lap_successes episodes lap_success_wilson_95 '
        'initial_speed_mps control_limits agent_speed_cap_mps teacher_enabled training_writes')
    result.update(evaluation_commit=audit['source']['project_commit'], app_commit=audit['executed_app_commit'],
                  audit_sha256=digest(report), observation='64x64 RGB, speed and yaw rate', attempts=[])
    for idx, (item, proof) in enumerate(zip(record['evaluation'], audit['episodes'], strict=True)):
        episode = run / f'episode-{idx:03d}'
        info = item['final_info']
        if (item['episode'] != idx or proof['episode'] != idx or read(episode / 'result.json') != item
                or digest(episode / 'trajectory.npz') != proof['files_sha256']['trajectory.npz']
                or item['valid_lap'] != proof['native_valid_lap']):
            raise ValueError('Episode or trajectory mismatch')
        entry = select(item, 'episode policy_seed policy_action_counter_start steps fixed_start '
                            'simulation_time_s valid_lap native_lap_time_ms')
        entry.update(select(info, 'vehicle track_id venue_id track_split track_length_m camera renderer '
            'controller_kind action_dt physics_dt max_steps valid_progress_m route_progress_m '
            'native_sector_times_ms off_track_time_s wall_contact_time_s termination_reason'))
        track = public / 'tracks' / info['track_id'] / 'track_data.json'
        entry['track_data_sha256'] = digest(track)
        entry['assists'] = select(info['fidelity']['driving_setup'],
                                  'assistPreset autoGearbox autoClutch gamepadAssistEnabled')
        entry['prediction_error_rgb_0_255'] = score(episode)
        result['attempts'].append(entry)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--public', type=Path, required=True, help='Original game public directory')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.evaluation, args.audit, args.public)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
