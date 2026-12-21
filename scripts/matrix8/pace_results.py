"""Check the fixed cruise target, training criteria, repeats and North Loop film."""
import argparse
import hashlib
import json
from pathlib import Path

if __name__ == '__main__':
    from results import check, check_trace, digest, read
else:
    from .results import check, check_trace, digest, read


def fingerprint(record):
    return hashlib.sha256((json.dumps(record, indent=2) + '\n').encode()).hexdigest()


def verify(development, repeat):
    plan = read('matrix8/pace/plan.json')
    freeze = read('matrix8/pace/freeze.json')
    original = read('transfer/freeze.json')
    source = read('transfer/calibration.json')
    prev = read('matrix8/roads.json')['attempts']
    expected = {**source, 'cruise': plan['new_cruise_mps']}
    check(plan['camera_sha256'] == fingerprint(source) == original['calibration_sha256']
          and source['cruise'] == 29.85 and expected['cruise'] == 31.85
          and freeze['calibration_sha256'] == fingerprint(expected)
          and freeze['checkpoint'] == original['checkpoint']
          and freeze['source_sha256'] == original['source_sha256']
          and freeze['launcher_sha256'] == digest('scripts/matrix8/pace.py')
          and freeze['plan_sha256'] == digest('evidence/matrix8/pace/plan.json'),
          'Calibration, policy or source differs')
    check(development['protocol'] == {k: v for k, v in freeze.items() if k != 'passed_training'}
          and repeat['protocol'] == freeze, 'Different trial protocol')
    total = 0
    for batch, keys, offset in [(development, ['park', 'switch'], 0), (repeat, ['north', 'south'], 2)]:
        check(batch['camera'] == expected and set(batch['attempts']) == set(keys),
              'Missing trial or changed camera')
        for key, ref in zip(keys, prev[offset:offset+2], strict=True):
            run = batch['attempts'][key]
            trace = run['audit']
            course = ref['audited']
            check(trace['frozen_protocol_sha256'] == fingerprint(batch['protocol'])
                  and trace['checkpoint_sha256'] == plan['checkpoint_sha256']
                  and trace['action_readout'] == 'mean' and trace['seed'] == 1
                  and trace['zero_rewards'] and not trace['teacher_enabled'] and trace['replay_exact']
                  and trace['driver'] == 'calibrated' and trace['actions'] <= plan['max_actions'],
                  'Unexpected driver or control profile')
            check(run['bundle_sha256'] == ref['bundle_sha256']
                  and all(trace[k] == course[k] for k in ('parent_id', 'split', 'track_id',
                                                          'track_sha256', 'track_length_m', 'approach_m')),
                  'Different game or course')
            if not offset:
                limit = plan['training_roads'][ref['layout_seed']]['beat_ms']
                check(trace['native_valid_lap'] and 0 < trace['native_lap_ms'] < limit
                      and fingerprint(trace) == freeze['passed_training'][ref['circuit']],
                      'Training criterion failed')
            else:
                check(trace['native_video_frames_verified'] == trace['actions']+1,
                      'Incomplete repeat recording')
            check(trace['replay_sha256'] == fingerprint(run['replay']), 'Replay hash mismatch')
            total += check_trace(trace, run['replay'], 'lap_complete')
            check(trace['timed_pct'] == 100 and trace['crossed_start']
                  and trace['native_lap_ms'] < trace['simulation_seconds'] * 1000,
                  'Incomplete lap or incorrect time')
    return total


def verify_film(audit, film, video=None):
    audio = film['replay']
    labels = film['relabel']
    check(audio['source_sha256'] == audit['state_log_sha256']
          and labels['audit_sha256'] == fingerprint(audit)
          and labels['original_sha256'] == audit['native_video_sha256'] == audio['video_sha256']
          and audio['track'] == audit['track_id'] and not audio['reference'],
          'Wrong source for the film')
    check(labels['verification']['checked_frames'] == audio['frames'] == labels['frames']
          == film['frames'] == audit['native_video_frames_verified']
          and labels['fps'] == 25 and film['duration_s'] == audio['duration_s'] == film['frames']/25,
          'Incomplete or retimed film')
    check(0 <= audio['max_speed_error_mps'] < 1e-5 and 0 <= audio['max_yaw_error_rad_s'] < 1e-5
          and film['channels'] == 2 and film['audio_hz'] == 48000 and -60 < film['mono_rms_db'] < 0,
          'Invalid sound or replay drift')
    if video is not None:
        check(video.stat().st_size == film['bytes'] and digest(video.resolve()) == film['sha256'],
              'Different film')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, help='Optional local copy of north-loop-faster.mp4')
    args = parser.parse_args()
    repeat = read('matrix8/pace/repeats.json')
    count = verify(read('matrix8/pace/development.json'), repeat)
    verify_film(repeat['attempts']['north']['audit'], read('matrix8/pace/film.json'), args.video)
    print(f'Checked the speed setting, two faster training laps and two repeats, {count} applied commands.')
    print('Verified local film hash.' if args.video else 'Checked the North Loop film record.')
