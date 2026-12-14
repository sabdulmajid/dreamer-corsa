"""Audit saved original-game evaluations without running the policy or simulator.

This checks retained evidence, not the honesty of an arbitrary trace author.
Every policy RGB frame is checked. Full-resolution source hashes can only be
recomputed for retained lossless PNGs; lossy video does not recover those bytes.
"""
import argparse
import hashlib
import json
import math
import re
from itertools import zip_longest
from fractions import Fraction
from pathlib import Path

import numpy as np

ENVIRONMENT = 'actual_librecorsa_drive_session_v1'
TRAIN_APP_COMMIT = '910669354127b71c3905c8cae0d31aefb695532a'
HELDOUT_APP_COMMIT = '47db3940edf4cdb6ff3582a185070c948f8a32ac'
HELDOUT_PROFILE = 'spielberg_inner_test_v1'
HELDOUT_FILES = {
    'src/lib/research/bridge.ts': '02952c867c2cd86f9176ee18d29cb0b95eecf67941f77307f533f63e09db8320',
    'src/lib/drive-session.ts': 'f504a31376d9005652c08f2c50d13f4a94abc4fad94767c95bfec5cbe95f630b',
    'src/lib/render/physical-sky.ts': 'a61dc36c3daf3c90e219fb9d1587ee36c40a713b6b9ad760adcadf561c48f16b',
    'src/lib/sim/f12026-car/F12026CarSim.ts': 'fb3ca214c112a8947fc472a817e0240cbeadcf03c413d7c8a7a7111817436b14',
    'src/lib/sim/f12026-car/VehiclePhysics.ts': 'c1e0c46657ac92009e9f3a40703cb84402a9f9b5296684f7c72c77356adcb9c5',
    'public/cars/f12026/model/f12026.glb': '573d77d7f511e5c32bf55d82c1f8b98a2d1f197349c7f4f2fecce5b78328d553',
    'public/tracks/spielberg_inner/track_data.json': 'ceef64e2f4e431223e5827453b3f6bc4e02a39983f0836500e15c62b8c947b76',
    'public/tracks/spielberg/spielberg.shared.1502e47b.glb': '9fbd960f93d449698da11cb5762529cdfe722e9c12cab5cefa78ccf83f4b3065',
    'public/tracks/spielberg_inner/spielberg_inner.layout.1502e47b.glb': 'd7fcb32c72a8c6f7b7431755a509eafbf541a5128f8d2449da3bee0375338395',
}
SKY = dict(physical_sky_exists=True, atmosphere_ready=True, blue_noise_ready=True,
           physical_sky_showing=True, cloud_seed=0)


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def read_json(path):
    def bad(value):
        raise AuditError(f'Nonfinite JSON value: {value}')
    return json.loads(Path(path).read_text(), parse_constant=bad)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest_text(value, length=64):
    return isinstance(value, str) and re.fullmatch(f'[0-9a-f]{{{length}}}', value) is not None


def near(a, b, tolerance=1e-7):
    return (isinstance(a, (int, float)) and not isinstance(a, bool)
            and math.isfinite(a) and abs(a - b) <= tolerance)


def native_lap(info):
    summary = info.get('native_lap_summary') or {}
    sectors = info.get('native_sector_times_ms') or []
    positive = len(sectors) == 3 and all(near(x, x) and x > 0 for x in sectors)
    start, end = info.get('native_lap_count_at_reset'), info.get('native_lap_count')
    return bool(type(start) is int and type(end) is int and end == start + 1
        and info.get('lap_count') == 1 and info.get('lap_valid') is True
        and info.get('native_last_lap_valid') is True
        and info.get('off_track_time_s') == 0 and info.get('wall_contact_time_s') == 0
        and info.get('first_failure_tick') is None
        and info.get('valid_progress_m', -1) >= info.get('track_length_m', math.inf)
        and summary.get('valid') is True and summary.get('autopilot') is False
        and summary.get('lapNumber') == start and positive
        and summary.get('sectorTimesMs') == sectors
        and near(summary.get('lapTimeMs'), sum(sectors), 2)
        and near(info.get('native_last_lap_ms'), summary.get('lapTimeMs', -1), 1e-6))


def expected_app_commit(summary):
    profile = summary.get('game_evaluation_profile', 'training')
    if profile == 'training':
        return summary['evaluation_source']['simulator_commit']
    require(profile == HELDOUT_PROFILE, 'Unknown held-out evaluation profile')
    source = summary.get('heldout_app_source', {})
    require(source.get('expected_app_commit') == HELDOUT_APP_COMMIT
            and source.get('observed_git_commit') in (None, HELDOUT_APP_COMMIT)
            and source.get('files_sha256') == HELDOUT_FILES, 'Held-out app does not match its separate pinned identity')
    return HELDOUT_APP_COMMIT


def audit_frozen_test(args, summary, training):
    require(args.frozen_protocol is not None, 'Held-out audit needs the original --frozen-protocol file')
    frozen = read_json(args.frozen_protocol)
    saved = read_json(args.evaluation / 'frozen-test-protocol.json')
    declared = read_json(args.declared_protocol)
    require(frozen.get('schema_version') == 1 and frozen.get('status') == 'frozen_before_test'
            and saved.get('record') == frozen and saved.get('declared_protocol') == declared, 'Frozen test record mismatch')
    require(summary.get('frozen_test_protocol_sha256') == sha256(args.frozen_protocol) == saved.get('sha256')
            and frozen.get('protocol_sha256') == sha256(args.declared_protocol), 'Frozen test protocol hash mismatch')
    require(summary.get('checkpoint_unchanged') is True, 'Held-out checkpoint changed during evaluation')
    require(read_json(args.evaluation / 'heldout-app-source.json') == summary['heldout_app_source'], 'Held-out app sidecar mismatch')
    require(training.get('tracks') == 'rwanda_official_short'
            and training.get('source', {}).get('simulator_commit') == TRAIN_APP_COMMIT
            and declared['training']['app_commit'] == TRAIN_APP_COMMIT
            and declared['test']['app_commit'] == HELDOUT_APP_COMMIT, 'Held-out training/test source pins differ')
    segments = training.get('training_source_segments', [])
    require(all(s.get('source', {}).get('simulator_commit') == TRAIN_APP_COMMIT
                and s.get('environment', {}).get('backend', 'game') == 'game' for s in segments), 'Undeclared training source segment')
    expected = dict(checkpoint_sha256=summary['checkpoint_sha256'], checkpoint_id=summary['checkpoint_id'],
        training_project_commit=training['source']['project_commit'],
        evaluation_project_commit=summary['evaluation_source']['project_commit'],
        native_dreamer_update_count=summary['training_updates'],
        imitation_update_count=summary.get('behavior_cloning_updates', 0),
        training_dataset_manifest_sha256=sorted({s['import']['dataset_manifest_sha256'] for s in segments
            if s.get('import', {}).get('dataset_manifest_sha256')}))
    require(all(frozen.get(k) == v for k, v in expected.items()), 'Frozen checkpoint/source/data/update identity differs')
    test = declared['test']
    require(summary.get('episodes') == test['episodes'] and summary.get('action_readout') == test['action_readout']
            and summary.get('initial_speed_mps') == test['initial_speed_mps'], 'Held-out test settings changed')
    for row in summary['evaluation']:
        require(row.get('track_id') == 'spielberg_inner' and row.get('policy_seed') == test['policy_seed']
                and row.get('final_info', {}).get('max_steps') == test['max_episode_steps']
                and row.get('frozen_test_protocol_sha256') == saved['sha256'], 'Held-out episode differs from frozen settings')
    selected = frozen.get('selected_rise_development_result', {})
    path = (args.frozen_protocol.parent / selected.get('path', '')).resolve()
    require(path.is_relative_to(args.frozen_protocol.parent.resolve()) and path.is_file()
            and sha256(path) == selected.get('sha256'), 'Selected RISE development artifact is missing or changed')
    development = read_json(path)
    require(selected.get('track_id') == 'rwanda_official_short'
            and selected.get('checkpoint_sha256') == summary['checkpoint_sha256']
            and development.get('checkpoint_sha256') == summary['checkpoint_sha256']
            and development.get('backend') == 'game' and development.get('action_readout') == test['action_readout']
            and development.get('evaluation')
            and all(r.get('track_id') == 'rwanda_official_short' for r in development['evaluation']), 'Model selection was not the frozen RISE result')
    return {'sha256': saved['sha256'], 'checkpoint_unchanged': True,
        'selected_rise_development_sha256': selected['sha256']}


def audit_records(records, actions=None, reference=False, allow_legacy_sky=False):
    require(len(records) >= 2, 'Need reset and at least one action')
    if actions is not None:
        require(actions.shape == (len(records), 2) and np.isfinite(actions).all(), 'Invalid actor action array')
    first = records[0]
    identity = (first['state']['episode_id'], first['info']['native_run_id'], first['info']['track_id'])
    expected_mode = 'native_reference' if reference else 'agent'
    expected_controller = 'native_planner_reference' if reference else 'external_agent'
    profile = None
    legacy_sky = False
    length = first['info']['track_length_m']
    require(near(length, length) and length > 0, 'Invalid track length')
    for index, row in enumerate(records):
        s, info = row['state'], row['info']
        label = f'observation {index}'
        require(info.get('environment') == ENVIRONMENT, f'{label}: synthetic or undeclared environment')
        require((s['episode_id'], info.get('native_run_id'), info.get('track_id')) == identity, f'{label}: episode/run/track changed')
        require(info.get('mode') == expected_mode and info.get('controller_kind') == expected_controller, f'{label}: wrong controller')
        require(info.get('teacher_enabled') is reference and info.get('teacher_recommendations_allowed') is reference,
                f'{label}: teacher permission differs from evidence class')
        for key in ('ai_autopilot', 'native_ai_execution_enabled', 'auto_recovery_enabled', 'human_input_enabled'):
            require(info.get(key) is False, f'{label}: {key} is not disabled')
        require(info.get('main_thread') is True and info.get('physics_advances_only_on_step') is True, f'{label}: uncontrolled clock')
        require(info.get('action_dt') == .04 and info.get('physics_dt') == .002, f'{label}: wrong time contract')
        require(type(s['step_id']) is int and type(s['tick']) is int
                and s['step_id'] == index and s['tick'] == index * 20, f'{label}: missing step/tick')
        require(near(s['sim_time'], index * .04) and info.get('native_physics_ticks') == index * 20
                and near(info.get('native_physics_time_ms'), index * 40), f'{label}: native time mismatch')
        require(np.isfinite(np.asarray([*s['position'], *s['quaternion'], s['speed_mps'], s['yaw_rate']], float)).all(), f'{label}: nonfinite pose')
        require(len(s['position']) == 3 and len(s['quaternion']) == 4, f'{label}: wrong pose shape')
        require(info.get('track_length_m') == length, f'{label}: track length changed')
        require(near(info.get('track_s_m'), info.get('track_s_m')) and 0 <= info['track_s_m'] < length,
                f'{label}: track position is not within one circuit')
        if index < len(records) - 1:
            require(info.get('termination_reason') is None, f'{label}: continued after termination')
        f = info.get('fidelity', {})
        require(info.get('vehicle') == 'lc26' and info.get('renderer') == 'original_DriveSession_WebGL_postFX', f'{label}: not original renderer/car')
        require(info.get('camera') in (('cockpit', 'tv_pod') if reference else ('tv_pod',)), f'{label}: wrong camera')
        for key in ('original_car_mesh_loaded', 'original_track_mesh_loaded', 'actual_main_thread'):
            require(f.get(key) is True, f'{label}: missing native fidelity {key}')
        require(f.get('procedural_fallback_visible') is False and f.get('racing_line_visible') is False
                and f.get('authored_track_children', 0) > 0, f'{label}: fallback or privileged overlay')
        require(f.get('actual_car_id') == 'lc26' and f.get('actual_track_id') == identity[2], f'{label}: wrong loaded content')
        require((f.get('canvas_width'), f.get('canvas_height'), f.get('pixel_ratio')) == (1280, 720, 1), f'{label}: canvas profile changed')
        g, plan = f.get('configured_graphics', {}), f.get('effective_graphics_plan', {})
        require(g.get('quality') == 'high' and g.get('autoQuality') is False and g.get('renderScale') == 1, f'{label}: graphics config changed')
        require(all(plan.get(k) == v for k, v in dict(quality='high', renderScale=1, reflections=True,
                msaa=True, bloom=True, shadows='full').items()), f'{label}: effective graphics plan changed')
        require(isinstance(f.get('webgl_renderer'), str) and not re.search('swiftshader|llvmpipe|software', f['webgl_renderer'], re.I), f'{label}: no hardware renderer')
        if f.get('sky') != SKY:
            require(allow_legacy_sky and 'sky' not in f, f'{label}: physical sky readiness is unverified')
            legacy_sky = True
        setup = f.get('driving_setup', {})
        require(all(setup.get(key) == value for key, value in dict(assistPreset='semi_pro',
            gamepadAssistEnabled=False, autoGearbox=True, autoClutch=True, autoOvertake=False,
            realism='full', inputDevice='keyboard').items()), f'{label}: driving setup differs from the fixed profile')
        stable = {**f, 'driving_setup': {k: v for k, v in f.get('driving_setup', {}).items() if k != 'fuelKg'}}
        current = (info['camera'], stable)
        if profile is None:
            profile = current
        require(current == profile, f'{label}: native observation/control profile changed')
        controls = info.get('applied_controls_per_tick', [])
        if not index:
            require(not controls and info.get('requested_action_held_for_ticks') == 0, 'Reset contains executed controls')
            require(np.array_equal(np.asarray(s['requested_action']), [0, 0]), 'Reset action is not neutral')
            continue
        requested = np.asarray(s['requested_action'], np.float32)
        require(requested.shape == (2,) and np.isfinite(requested).all() and np.all(np.abs(requested) <= 1), f'{label}: invalid executed action')
        if actions is not None:
            require(np.array_equal(requested, np.clip(actions[index - 1].astype(np.float32), -1, 1)), f'{label}: actor action[t] does not match observation[t+1]')
        require(info.get('requested_action_held_for_ticks') == 20 and len(controls) == 20, f'{label}: missing native tick history')
        for offset, control in enumerate(controls):
            require(control.get('tick') == (index - 1) * 20 + offset + 1, f'{label}: missing/reordered applied tick')
            require(np.array_equal(np.asarray(control.get('requested_action'), np.float32), requested), f'{label}: native tick action mismatch')
            for key, low in [('steer', -1), ('throttle', 0), ('brake', 0), ('ignitionCut', 0)]:
                value = control.get(key)
                require(near(value, value) and low <= value <= 1, f'{label}: invalid processed control {key}')
        previous = records[index - 1]
        ds = info['track_s_m'] - previous['info']['track_s_m']
        ds = (ds + length / 2) % length - length / 2
        displacement = float(np.linalg.norm(np.array(s['position']) - previous['state']['position']))
        require(displacement <= 10.00001 and abs(ds) <= displacement * 1.5 + .60001, f'{label}: implausible route progress')
        dp = info['valid_progress_m'] - previous['info']['valid_progress_m']
        require(near(info.get('route_progress_m'), info['valid_progress_m']), f'{label}: route metrics disagree')
        if info.get('off_track_time_s') == 0 and info.get('first_failure_tick') is None:
            require(near(dp, ds, 1e-5), f'{label}: progress differs from continuous track position')
        require(info.get('off_track_time_s', -1) >= previous['info'].get('off_track_time_s', 0), f'{label}: departure time decreased')
    final = records[-1]['info']
    complete = native_lap(final) and final.get('termination_reason') == 'lap_complete'
    if final.get('termination_reason') == 'lap_complete':
        require(complete, 'False native full-lap claim')
    if complete:
        require(all(r['info'].get('lap_valid') is True and r['info'].get('off_track_time_s') == 0
                    and r['info'].get('wall_contact_time_s') == 0 for r in records), 'A failed segment was hidden by the final lap record')
        timed = next((r for r in records if r['info'].get('native_out_lap') is False), None)
        require(timed is not None, 'Missing timed-lap start')
        start_ms = timed['state']['sim_time'] * 1000 - timed['info']['native_current_lap_ms']
        finish_ms = records[-1]['state']['sim_time'] * 1000 - final['native_current_lap_ms']
        require(near(finish_ms - start_ms, final['native_last_lap_ms'], 2), 'Native lap clock differs from trace time')
    return {'actions': len(records) - 1, 'native_ticks': (len(records) - 1) * 20,
        'simulation_seconds': records[-1]['state']['sim_time'], 'native_valid_lap': complete,
        'native_lap_ms': final.get('native_last_lap_ms'), 'termination_reason': final.get('termination_reason'),
        'legacy_sky_profile': legacy_sky, 'current_fidelity_verified': not legacy_sky,
        'track_id': identity[2], 'episode_id': identity[0], 'native_run_id': identity[1]}


def audit_frames(folder, records, images):
    import av
    from PIL import Image
    path = folder / 'native-canvas-frames.jsonl'
    frames = [json.loads(line) for line in path.read_text().splitlines() if line]
    meta = read_json(folder / 'native-canvas.json')
    require(len(frames) == len(records) == len(images), 'Capture/observation counts differ')
    require(meta.get('frames') == len(frames) and meta.get('fps') == 25
            and meta.get('presentation_geometry_substitution') is False
            and meta.get('source') == 'Original LibreCorsa DriveSession canvas, captured during policy execution', 'Undeclared native video source')
    require(meta.get('profile', {}).get('environment') == ENVIRONMENT, 'Synthetic native-video metadata')
    for i, (frame, record, image) in enumerate(zip(frames, records, images)):
        require(frame.get('frame_index') == i, 'Missing/reordered canvas frame')
        require(all(frame.get(k) == record['state'][k] for k in ('episode_id', 'step_id', 'tick', 'sim_time')), 'Frame/state identity mismatch')
        require((frame.get('width'), frame.get('height'), frame.get('channels'), frame.get('dtype')) == (1280, 720, 3, 'uint8'), 'Wrong native frame format')
        require(digest_text(frame.get('source_frame_sha256')) and digest_text(frame.get('png_sha256')), 'Missing native source hash')
        require(frame.get('policy_rgb_sha256') == hashlib.sha256(image.tobytes()).hexdigest(), 'Policy RGB hash mismatch')
    snapshots = []
    for name in ('native-start', 'native-midlap', 'native-end'):
        png = folder / f'{name}.png'
        if not png.exists():
            require(name == 'native-midlap', f'Missing {name} snapshot')
            continue
        row = read_json(folder / f'{name}.json')
        require(row == frames[row['frame_index']], 'Snapshot/index identity mismatch')
        require(sha256(png) == row['png_sha256'], 'Lossless PNG hash mismatch')
        rgb = np.asarray(Image.open(png).convert('RGB'), np.uint8)
        require(hashlib.sha256(rgb.tobytes()).hexdigest() == row['source_frame_sha256'], 'Lossless native RGB hash mismatch')
        snapshots.append(name)
    count = 0
    with av.open(str(folder / 'native-canvas.mp4')) as container:
        stream = container.streams.video[0]
        require(stream.average_rate == Fraction(25), 'Native video does not run at 25 Hz')
        for i, frame in enumerate(container.decode(stream)):
            require(frame.width == 1280 and frame.height == 720 and frame.time is not None
                    and near(float(frame.time), i / 25, 1e-6), 'Native video frame geometry/time mismatch')
            count += 1
    require(count == len(records), 'Native video frame count mismatch')
    return {'policy_rgb_hashes_verified': len(images), 'lossless_native_snapshots_verified': snapshots,
        'native_video_frames_verified': count, 'native_video_sha256': sha256(folder / 'native-canvas.mp4'),
        'unretained_full_resolution_rgb_hashes_recomputed': False}


def audit_annotation(folder, path, records, images, summary):
    """Check the separate presentation product against its preserved native video."""
    import av
    from PIL import Image
    metadata = read_json(path.with_suffix('.json'))
    require(metadata.get('kind') == 'annotated_original_game_capture'
            and metadata.get('physics_reexecuted') is False
            and metadata.get('replacement_geometry') is False
            and metadata.get('frame_interpolation') is False, 'Annotation substitutes or reruns the scene')
    for field, file in [('source_video_sha256', folder / 'native-canvas.mp4'),
                        ('capture_sidecar_sha256', folder / 'native-canvas-frames.jsonl'),
                        ('states_sha256', folder / 'states.json'), ('video_sha256', path)]:
        require(metadata.get(field) == sha256(file), f'Annotation hash mismatch: {field}')
    require(metadata.get('checkpoint_sha256') == summary.get('checkpoint_sha256')
            and metadata.get('native_training_updates') == summary.get('training_updates')
            and metadata.get('result') == read_json(folder / 'result.json'), 'Annotation result/model identity mismatch')
    require(metadata.get('frames') == len(records) and metadata.get('fps') == 25, 'Annotation count/rate mismatch')
    maximum_native_mae = maximum_inset_mae = 0.
    with av.open(str(folder / 'native-canvas.mp4')) as source, av.open(str(path)) as output:
        stream = output.streams.video[0]
        require(stream.average_rate == Fraction(25), 'Annotation changed frame rate')
        count = 0
        for i, (native, annotated) in enumerate(zip_longest(source.decode(video=0), output.decode(stream))):
            require(native is not None and annotated is not None and i < len(records), 'Annotation added/dropped frames')
            require(annotated.width == 1520 and annotated.height == 816 and annotated.time is not None
                    and near(float(annotated.time), i / 25, 1e-6), 'Annotation changed geometry/time')
            rgb = annotated.to_ndarray(format='rgb24').astype(np.float32)
            native_mae = float(np.abs(rgb[64:784, :1280] - native.to_ndarray(format='rgb24')).mean())
            inset = np.asarray(Image.fromarray(images[i]).resize((192, 192), Image.Resampling.NEAREST), np.float32)
            inset_mae = float(np.abs(rgb[112:304, 1296:1488] - inset).mean())
            require(native_mae < 12 and inset_mae < 12, 'Annotation pixels differ beyond the declared lossy re-encode tolerance')
            maximum_native_mae = max(maximum_native_mae, native_mae)
            maximum_inset_mae = max(maximum_inset_mae, inset_mae)
            count += 1
    require(count == len(records), 'Annotation ended early')
    return {'frames': count, 'sha256': sha256(path), 'maximum_native_region_mae': maximum_native_mae,
        'maximum_policy_inset_mae': maximum_inset_mae,
        'comparison': 'Decoded native video and exact policy RGB, allowing only lossy presentation re-encoding'}


def audit_evaluation(args):
    folder = args.evaluation
    summary = read_json(folder / 'evaluation.json')
    require(summary.get('backend') == 'game' and summary.get('teacher_enabled') is False
            and summary.get('training_writes') is False, 'Not an isolated actual-game learned evaluation')
    require(type(summary.get('training_updates')) is int and summary['training_updates'] > 0, 'No native Dreamer training updates')
    checkpoint = args.checkpoint
    files = sorted(checkpoint.glob('agent*.pkl'))
    require(bool(files), 'Pass the exact checkpoint directory containing agent*.pkl')
    digest = hashlib.sha256()
    for file in files:
        with file.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    require(digest.hexdigest() == summary.get('checkpoint_sha256'), 'Checkpoint identity mismatch')
    require(checkpoint.name == summary.get('checkpoint_id'), 'Checkpoint directory identity mismatch')
    training_path = args.training_run or checkpoint.parent.parent / 'run.json'
    training = read_json(training_path)
    require(training.get('backend') == 'game', 'Checkpoint training used a synthetic or undeclared environment')
    require(training.get('source') == summary.get('training_source'), 'Checkpoint training source identity mismatch')
    require(training.get('dreamer_sha') == summary.get('dreamer_sha'), 'Checkpoint Dreamer source differs from evaluation')
    manifest = read_json(args.source_manifest)
    source = summary.get('evaluation_source', {})
    for key in ('project_commit', 'simulator_commit', 'dreamer_commit'):
        require(digest_text(source.get(key), 40) and source[key] == manifest.get(key), f'Source identity mismatch: {key}')
    require(source.get('project_has_uncommitted_changes') is False, 'Evaluation source is not a frozen clean revision')
    require(source.get('dreamer_commit') == summary.get('dreamer_sha'), 'Dreamer source identities differ')
    require(source.get('snapshot_sha256') == manifest.get('snapshot_sha256'), 'Source snapshot identities differ')
    app_commit = expected_app_commit(summary)
    frozen = audit_frozen_test(args, summary, training) if summary.get('game_evaluation_profile') == HELDOUT_PROFILE else None
    archives = {}
    if args.source_archive:
        require(sha256(args.source_archive) == manifest.get('snapshot_sha256'), 'Source archive hash mismatch')
        archives['project_archive_sha256'] = sha256(args.source_archive)
    if args.app_build:
        build = read_json(args.app_build)
        require(build.get('app_commit') == app_commit, 'Built app differs from evaluation app')
        require(build.get('next_public_online_api') == '', 'Online reporting was not disabled')
        if args.app_archive:
            require(sha256(args.app_archive) == build.get('archive_sha256'), 'App archive hash mismatch')
            archives['app_archive_sha256'] = sha256(args.app_archive)
    require(not args.app_archive or args.app_build, '--app-archive needs --app-build')
    results = []
    for index, declared in enumerate(summary.get('evaluation', [])):
        episode = folder / f'episode-{index:03d}'
        result = read_json(episode / 'result.json')
        require(result == declared, 'Episode result differs from evaluation summary')
        records = read_json(episode / 'states.json')
        with np.load(episode / 'trajectory.npz', allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        require(all(len(value) == len(records) for value in arrays.values()), 'Trajectory field lengths differ')
        images, actions = arrays['image'], arrays['action']
        require(images.dtype == np.uint8 and images.shape == (len(records), 64, 64, 3), 'Wrong policy image format')
        for key in ('is_first', 'is_last', 'is_terminal'):
            require(arrays[key].shape == (len(records),) and arrays[key].dtype == np.bool_, f'Wrong episode flag: {key}')
        require(arrays['is_first'][0] and not arrays['is_first'][1:].any()
                and not arrays['is_last'][:-1].any() and arrays['is_last'][-1]
                and not arrays['is_terminal'][:-1].any(), 'Episode boundary flags are invalid')
        audit = audit_records(records, actions, allow_legacy_sky=args.allow_legacy_sky)
        for i, row in enumerate(records):
            require(np.array_equal(arrays['proprio'][i], np.asarray([row['state']['speed_mps'], row['state']['yaw_rate']], np.float32)), 'Onboard observation differs from state')
        require(result.get('steps') == audit['actions'] and near(result.get('simulation_time_s'), audit['simulation_seconds']), 'Result clock/steps mismatch')
        require(result.get('final_info') == records[-1]['info'], 'Final result/state mismatch')
        require(result.get('terminated') is bool(arrays['is_terminal'][-1]), 'Terminal flag mismatch')
        require(not audit['native_valid_lap'] or bool(arrays['is_terminal'][-1]), 'Native full lap is not a terminal episode')
        require(result.get('valid_lap') is audit['native_valid_lap'], 'False learned lap claim')
        require(arrays['reward'].shape == (len(records),) and np.isfinite(arrays['reward']).all()
                and arrays['reward'][0] == 0 and near(result.get('return'), float(arrays['reward'].sum(dtype=np.float64)), 1e-5), 'Reward/return mismatch')
        require(result.get('policy_action_counter_end') - result.get('policy_action_counter_start') == len(records), 'Policy RNG counter count mismatch')
        require(result.get('policy_action_counter_start') == index * 1000000, 'Policy RNG start differs from declared schedule')
        require(result.get('environment_seed') == records[0]['info'].get('reset_seed'), 'Reset/environment seed identity mismatch')
        audit.update(audit_frames(episode, records, images))
        if args.annotation_name:
            require(Path(args.annotation_name).name == args.annotation_name, '--annotation-name must be a filename inside each episode')
            audit['annotation'] = audit_annotation(episode, episode / args.annotation_name, records, images, summary)
        audit['episode'] = index
        audit['files_sha256'] = {name: sha256(episode / name) for name in ('states.json', 'trajectory.npz', 'result.json', 'native-canvas-frames.jsonl', 'native-canvas.json')}
        results.append(audit)
    require(results and len(results) == summary.get('episodes'), 'Wrong number of evaluation episodes')
    count = sum(r['native_valid_lap'] for r in results)
    require(count == summary.get('lap_successes'), 'Evaluation lap count mismatch')
    current = all(r['current_fidelity_verified'] for r in results)
    source_artifacts = set(archives) == {'project_archive_sha256', 'app_archive_sha256'}
    return {'kind': 'independent_actual_game_learned_evidence_audit', 'trace_integrity_passed': True,
        'current_fidelity_verified': current, 'source_artifacts_verified': source_artifacts,
        'native_lap_successes': count, 'valid_learned_laps': count if current and source_artifacts else 0,
        'lap_claim_ready': current and source_artifacts and count > 0, 'checkpoint_sha256': digest.hexdigest(),
        'evaluation_sha256': sha256(folder / 'evaluation.json'), 'training_run_sha256': sha256(training_path),
        'source_manifest_sha256': sha256(args.source_manifest),
        'source': source, 'executed_app_commit': app_commit, 'frozen_test': frozen,
        'verified_archives': archives, 'episodes': results,
        'limitations': ['Actor execution is checked from saved actions and the declared immutable source; the actor is not rerun.',
            'Every policy RGB hash is recomputed. Full-resolution RGB hashes are recomputed only for retained lossless PNGs; lossy MP4 cannot recover the other source bytes.',
            *(['Pinned source/app archives were not both supplied and rehashed.'] if not source_artifacts else []),
            *(['Legacy sky readiness is missing. This run is software evidence only, never a final fidelity/lap result.'] if not current else [])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--evaluation', type=Path)
    modes.add_argument('--reference-report', type=Path)
    parser.add_argument('--reference-trace', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--training-run', type=Path, help='Defaults to run.json two directories above the exact checkpoint')
    parser.add_argument('--source-manifest', type=Path)
    parser.add_argument('--source-archive', type=Path)
    parser.add_argument('--app-build', type=Path)
    parser.add_argument('--app-archive', type=Path)
    parser.add_argument('--frozen-protocol', type=Path, help='Original pre-test freeze record; required for held-out audit')
    parser.add_argument('--declared-protocol', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'docs/protocols/actual-game-v2.json')
    parser.add_argument('--annotation-name', help='Optional presentation filename inside each episode; checked separately from driving validity')
    parser.add_argument('--allow-legacy-sky', action='store_true', help='Audit old software traces; never qualify them as final learned-lap evidence')
    parser.add_argument('--require-lap', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.evaluation:
        if not (args.checkpoint and args.source_manifest):
            parser.error('--checkpoint and --source-manifest are required')
        report = audit_evaluation(args)
    else:
        require(args.reference_trace is not None, '--reference-trace is required')
        saved = read_json(args.reference_report)
        rows = [json.loads(line) for line in args.reference_trace.read_text().splitlines() if line]
        require(rows[-1] == saved['final'], 'Reference report/trace final mismatch')
        audit = audit_records([saved['initial'], *rows], reference=True, allow_legacy_sky=True)
        require(rows[-1].get('terminated') is True and audit['native_valid_lap'], 'Reference did not complete a valid terminal lap')
        report = {'kind': 'privileged_native_reference_audit_not_learned', 'trace_integrity_passed': True,
            'valid_learned_laps': 0, 'lap_claim_ready': False, 'reference': audit,
            'trace_sha256': sha256(args.reference_trace), 'report_sha256': sha256(args.reference_report)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ('kind', 'trace_integrity_passed', 'valid_learned_laps', 'lap_claim_ready')}))
    if args.require_lap and not report['lap_claim_ready']:
        raise SystemExit('No final-ready learned full lap in this evidence')


if __name__ == '__main__':
    main()
