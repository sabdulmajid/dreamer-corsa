"""Check public RISE Short speed records with Python 3.11+. No model or GPU required."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.limit.verify import attempt
from scripts.showcase.mux import ROOT, check, digest, read, synchronized

DATA = ROOT / 'evidence/speed8'
PREVIOUS = ROOT / 'evidence/speed'
CONTROL = PREVIOUS / 'higher-target'


def column_hash(original, gain):
    """Match float32 multiplication of the camera's 16 speed weights."""
    scale, = struct.unpack('<f', struct.pack('<f', gain))
    return hashlib.sha256(struct.pack('<16f', *(x * scale for x in original))).hexdigest()


def check_replay(folder, steps, *, local_cpu=False):
    report = read(folder / 'policy-replay-audit.json')
    reference = read(CONTROL / 'policy-replay-audit.json')
    run, = report['attempts']
    runtime = report['recorded_runtime']
    if local_cpu:
        device, = runtime['policy_devices']
        check(device['platform'] == 'cpu' and runtime['compute_dtype'] == 'float32',
              'Expected the separate CPU replication')
    else:
        check(runtime == reference['recorded_runtime'], 'Different GPU runtime')
    check(runtime == report['replay_runtime']
          and report['matched_runtime'] and report['input_files_unchanged']
          and report['visual_actor_variant'] == reference['visual_actor_variant']
          and report['action_readout'] == 'mean' and report['comparison_mode'] == 'exact'
          and run['executed_control_alignment_passed'] and run['selected_action_carry_matches']
          and run['previous_proposals_replayed_exactly'] and run['all_recorded_outputs_exact']
          and run['replayed_observations'] == run['policy_counter_end'] == steps + 1,
          f'{folder.name} replay conditions')
    sizes = {'action': 2, 'dyn/deter': 512, 'dyn/stoch': 128}
    check(set(run['comparisons']) == set(sizes), 'Incomplete replay')
    for key, width in sizes.items():
        comp = run['comparisons'][key]
        check(comp['exact_equal'] and comp['values'] == width * (steps + 1)
              and comp['unequal_values'] == comp['max_absolute_error'] == 0,
              f'{folder.name} replay mismatch in {key}')


def check_result(folder, plan, fit, profile_key='rise', *, local_cpu=False):
    # Share the original archive, action, timing and checkpoint checks with v0.7.
    previous = read(PREVIOUS / 'plan.json')
    previous['profiles']['rise'] = read(PREVIOUS / 'calibration.json')['settings']
    lap = attempt(profile_key, fit, previous, {}, folder)
    audit = read(folder / 'audit.json')
    reference = read(CONTROL / 'audit.json')
    result = read(folder / 'results.json')
    row = read(folder / 'compact.json')
    run, = result['attempts']
    ep, = audit['episodes']
    control, = read(CONTROL / 'results.json')['attempts']
    check(all(run[k] == control[k] for k in ('track_data_sha256', 'camera', 'renderer', 'assists')),
          f'{folder.name} game profile')
    check(audit['verified_archives'] == reference['verified_archives']
          and audit['source_manifest_sha256'] == reference['source_manifest_sha256']
          and audit['source']['project_commit'] == result['evaluation_commit'] == plan['runner']
          and audit['executed_app_commit'] == result['app_commit'] == plan['game']
          and result['episodes'] == plan['attempts_per_new_gain'] == 1
          and result['behavior_cloning_updates'] == fit['actor_updates']
          and run['track_split'] == 'train' and run['controller_kind'] == 'external_agent'
          and run['track_id'] == ep['track_id'] == 'rwanda_official_short'
          and run['vehicle'] == 'lc26' and run['policy_seed'] == plan['seed'] == 1
          and run['action_dt'] == .04 and run['physics_dt'] == .002 and run['max_steps'] == 9000
          and result['initial_speed_mps'] == plan['initial_speed_mps'] == 5
          and row['sim_seconds'] == ep['simulation_seconds'] == run['simulation_time_s']
          and run['simulation_time_s'] == run['steps'] * run['action_dt']
          and row['off_track_s'] == run['off_track_time_s'] >= 0
          and row['wall_contact_s'] == run['wall_contact_time_s'] >= 0 and row['exact_replay']
          and result['lap_successes'] == audit['valid_learned_laps'] == int(lap is not None),
          f'{folder.name} game or timing')
    check_replay(folder, run['steps'], local_cpu=local_cpu)
    if lap is None:
        check(row['terminated'] != 'lap_complete' and ep['native_lap_ms'] is None
              and run['native_lap_time_ms'] is None and row['sectors_ms'] is None
              and row['peak_timed_kmh'] is None and row['mean_timed_kmh'] is None,
              'Rejected attempt reported as a timed lap')
        return None
    profile = read(folder / 'profile.json')
    splits = read(folder / 'splits.json')
    check(row['terminated'] == 'lap_complete' and len(row['sectors_ms']) == 3
          and min(row['sectors_ms']) > 0 and splits['lap_ms'] == lap
          and splits['sector_ms'] == row['sectors_ms'] and splits['peak_kmh'] == row['peak_timed_kmh']
          and splits['states_sha256'] == profile['source_sha256']
          and splits['checkpoint_sha256'] == row['checkpoint_sha256']
          and splits['lap_pedals_pct'] == [profile['throttle_at_least_95pct_time_share_pct'],
                                          profile['braking_at_least_5pct_time_share_pct']]
          and run['track_length_m'] == 5340
          and row['mean_timed_kmh'] == profile['nominal_average_kmh'] == round(5340 * 3600 / lap, 2)
          and splits['gap_to_board_ms'] == lap - read(ROOT / 'evidence/limit/leader.json')['lap_ms'],
          f'{folder.name} speed or splits')
    return lap


def check_film(folder, path, *, name='RISE 1.08'):
    audit = read(folder / 'audit.json')
    ep, = audit['episodes']
    film = read(folder / 'film.json')
    title, sound = film['relabel'], film['replay']
    check(title['name'] == name and title['checkpoint_sha256'] == audit['checkpoint_sha256']
          and title['audit_sha256'] == digest(folder / 'audit.json')
          and title['original_sha256'] == sound['video_sha256'] == ep['native_video_sha256']
          and sound['source_sha256'] == ep['files_sha256']['states.json']
          and sound['track'] == ep['track_id'] and not sound['reference'], 'Wrong film source')
    check(title['fps'] == 25 and title['verification']['checked_frames'] == title['frames']
          == film['frames'] == sound['frames'] == ep['native_video_frames_verified']
          and film['duration_s'] == sound['duration_s'] == film['frames'] / 25
          and synchronized(sound) and film['channels'] == 2 and film['audio_hz'] == 48000
          and -60 < film['mono_rms_db'] < 0, 'Film length or audio mismatch')
    if path is not None:
        check(path.stat().st_size == film['bytes'] and digest(path) == film['sha256'], 'Wrong MP4')


def verify_cpu(folder=DATA / 'apple-m2', film=None):
    """Keep this result separate from the planned GPU comparison."""
    plan = read(DATA / 'plan.json')
    weights = read(DATA / 'calibrations.json')['runs']['rise112']
    settings = read(PREVIOUS / 'calibration.json')['settings']
    build = read(folder / 'local-app.json')
    audit = read(folder / 'audit.json')
    check(build['app_commit'] == plan['game'] and build['kind'] == 'local_next_dev'
          and build['archive_sha256'] == audit['verified_archives']['app_archive_sha256']
          and build['tracked_changes'] is False and build['next_public_online_api'] == ''
          and build['next_public_hosted_content'] == 0, 'Unexpected local game')
    lap = check_result(folder, plan, {**weights, 'settings': settings}, local_cpu=True)
    portable = read(folder / 'portable.json')
    ep, = audit['episodes']
    check(portable['driver'] == 'gain-1.12' and portable['seed'] == plan['seed']
          and portable['fixed_observations'] == ep['actions'] + 1
          and portable['reference_trajectory_sha256'] == ep['files_sha256']['trajectory.npz']
          and portable['equal_outputs'] and portable['max_abs_command_error'] == 0,
          'Portable CPU replay mismatch')
    check_film(folder, film, name='RISE 1.12')
    return lap


def verify(data=DATA, film=None, gpu_film=None):
    plan = read(data / 'plan.json')
    settings = read(data / 'calibrations.json')
    control = read(PREVIOUS / 'calibration.json')
    training = read(ROOT / 'evidence/limit/d-training.json')
    original = training['learners']['d']
    check(settings['plan_sha256'] == digest(data / 'plan.json')
          and plan['source_sha256'] == original['checkpoint_sha256'] == control['source_checkpoint']
          and control['original_camera_sha256'] == original['camera_sha256']
          and control['script_sha256'] == digest(ROOT / 'scripts/limit/calibrate.py')
          and control['frozen_digest'] == training['frozen_digest']
          and control['additional_updates'] == 0 and control['pivot_mps'] == 20
          and control['gain'] == plan['control_gain'] == 1.04 and plan['new_gains'] == [1.08, 1.12]
          and set(settings['runs']) == {'rise108', 'rise112'}, 'Plan or baseline changed')
    results = {'1.04': check_result(CONTROL, plan, control)}
    check(results['1.04'] == plan['control_time_ms'] == 107380, 'Wrong control time')
    for gain in plan['new_gains']:
        key = f'rise{round(gain * 100)}'
        folder = data / key
        run = settings['runs'][key]
        fit = read(folder / 'checked.json')
        check(fit['gain'] == gain and fit['source_checkpoint'] == plan['source_sha256']
              and fit['checkpoint_sha256'] == run['checkpoint_sha256']
              and fit['camera_sha256'] == run['camera_sha256']
              and run['config_sha256'] == original['config_sha256']
              and fit['frozen_digest'] == training['frozen_digest']
              and fit['actor_sha256'] == control['actor_sha256'] and fit['additional_updates'] == 0
              and fit['camera_frames_checked'] == 111 and 0 <= fit['max_residual_error_mps'] < .0001
              and column_hash(settings['original_speed_weights'], gain) == run['speed_weights_sha256'],
              f'{key} calibration')
        protocol = read(folder / 'evaluation-protocol.json')
        check(run['status'] == 'complete' and read(folder / 'compact.json')['job_id'] == run['job_id']
              and protocol['status'] == 'frozen_before_evaluation'
              and protocol['checkpoint_sha256'] == fit['checkpoint_sha256']
              and protocol['track_id'] == 'rwanda_official_short' and protocol['episodes'] == 1
              and protocol['action_readout'] == 'mean' and protocol['policy_seed'] == plan['seed']
              and protocol['policy_hz'] == 25 and protocol['max_episode_steps'] == 9000
              and protocol['initial_speed_mps'] == plan['initial_speed_mps']
              and all(protocol[k] is False for k in ('teacher_enabled', 'training_enabled',
                                                    'success_selected_retry', 'test_venue_exposed')),
              f'{key} evaluation protocol')
        results[str(gain)] = check_result(folder, plan, {**fit, **run, 'settings': original['settings']})
    check_film(data / 'rise108', film)
    check_film(data / 'rise112', gpu_film, name='RISE 1.12')
    check(read(data / 'rise112/film.json')['replay']['recorded_pose'] is True,
          'GPU replay must identify recorded pose corrections')
    traces = read(data / 'turn13.json')
    check(set(traces) == {'rise108', 'rise112', 'apple-m2'}, 'Missing Turn 13 drive')
    for name, trace in traces.items():
        episode, = read(data / name / 'audit.json')['episodes']
        check(trace['states_sha256'] == episode['files_sha256']['states.json']
              and set(trace['marks']) == {'4623', '4650', '4670', '4693'}, 'Wrong Turn 13 trace')
        for mark, sample in trace['marks'].items():
            if sample is not None:
                check(abs(sample['position_m'] - int(mark)) <= 1
                      and 0 < sample['step'] <= episode['actions']
                      and max(abs(sample[k]) for k in ('pedal', 'steering')) <= 1,
                      'Invalid Turn 13 sample')
    near = traces['rise108']['marks']['4670']
    far = traces['apple-m2']['marks']['4670']
    check((near['turn_deg_s'], far['turn_deg_s']) == (5.49, 66.1)
          and (near['offset_m'], far['offset_m']) == (-2.55, -2.53), 'Changed Turn 13 comparison')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--film', type=Path, help='Check a local copy of rise-1.08.mp4')
    parser.add_argument('--cpu-film', type=Path, help='Check a local copy of rise-1.12.mp4')
    parser.add_argument('--gpu-film', type=Path, help='Check a local copy of rise-1.12-gpu.mp4')
    args = parser.parse_args()
    times = verify(film=args.film, gpu_film=args.gpu_film)
    local = verify_cpu(film=args.cpu_film)
    print('Separate Apple M2 recording, 1.12 setting:', 'no valid lap' if local is None else f'{local} ms')
    print('Checked WATcloud records (lap ms, null for failed attempts)', json.dumps(times))
    count = sum(bool(x) for x in (args.film, args.gpu_film, args.cpu_film))
    print('Checked public film and sound records.')
    if count:
        print(f'Local MP4 files verified: {count}')
