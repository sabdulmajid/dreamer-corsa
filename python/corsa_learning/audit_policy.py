"""Replay a frozen RISE policy over recorded observations, without a simulator.

Example: PYTHONPATH=python python -m corsa_learning.audit_policy
  --checkpoint /path/learner/ckpt --evaluation /path/evaluation
  --platform cpu --comparison auto --output /path/separate-audit.json

Exact comparisons require the recorded runtime and policy-source hashes to
match. Otherwise auto reports numerical differences as diagnostics only.
Categorical latent sampling can diverge across devices or precision modes.
This audit checks recorded controls; it does not independently establish a lap.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
from pathlib import Path
from types import SimpleNamespace
import elements
import jax
import jaxlib
import numpy as np
import portal
from corsa_env import ROOT
from .common import agent_for, UPSTREAM_SHA
from .policy import PolicyReadout, executed_action_carry

OBSERVATIONS = ('image', 'proprio', 'reward', 'is_first', 'is_last', 'is_terminal')
RISE, HELDOUT = 'rwanda_official_short', 'spielberg_inner'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def policy_runtime(agent, config):
    """Record this in evaluation.json before comparing exact replay results."""
    from jax.extend import backend
    files = ('python/corsa_learning/policy.py', 'python/corsa_learning/visual_actor.py',
             'vendor/dreamerv3/embodied/jax/agent.py', 'vendor/dreamerv3/dreamerv3/agent.py',
             'vendor/dreamerv3/dreamerv3/rssm.py')
    return {'schema_version': 1, 'python': platform.python_version(), 'jax': jax.__version__,
        'jaxlib': jaxlib.__version__, 'numpy': np.__version__,
        'ninjax': importlib.metadata.version('ninjax'),
        'policy_devices': [{'platform': d.platform, 'kind': d.device_kind} for d in agent.policy_devices],
        'backend_runtime': backend.get_backend().platform_version,
        'compute_dtype': str(config.jax.compute_dtype),
        'jax_enable_x64': bool(jax.config.jax_enable_x64),
        'jax_default_matmul_precision': jax.config.jax_default_matmul_precision,
        'jax_default_prng_impl': str(jax.config.jax_default_prng_impl),
        'xla_flags_sha256': hashlib.sha256(os.environ.get('XLA_FLAGS', '').encode()).hexdigest(),
        'dreamer_upstream_sha': UPSTREAM_SHA,
        'policy_source_sha256': {name: sha256(ROOT / name) for name in files if (ROOT / name).exists()}}


def comparison_mode(requested, recorded, current):
    matched = bool(recorded) and recorded == current
    if requested == 'exact' and not matched:
        raise ValueError('Exact replay requires matching recorded policy_runtime; use diagnostic mode for other runtimes')
    return 'exact' if requested != 'diagnostic' and matched else 'diagnostic'


def observation_spaces():
    return {'image': elements.Space(np.uint8, (64, 64, 3)),
        'proprio': elements.Space(np.float32, (2,)), 'reward': elements.Space(np.float32),
        **{key: elements.Space(bool) for key in ('is_first', 'is_last', 'is_terminal')}}


def load_adapter(saved, training_run, evaluation):
    variant = training_run.get('visual_actor_variant')
    if evaluation.get('visual_actor_variant') != variant:
        raise ValueError('Evaluation and training record disagree about the visual actor')
    adapter = saved.get('visual_adapter')
    if bool(variant) != (adapter is not None):
        raise ValueError('Checkpoint visual adapter and declared variant differ')
    if variant:
        from .visual_actor import VARIANT
        if variant != VARIANT or adapter.get('variant') != variant:
            raise ValueError('Unsupported visual actor variant')
        if evaluation['action_readout'] != 'mean':
            raise ValueError('Visual actor requires its declared mean readout')
    return adapter


def evaluation_record(directory, allow_heldout, training):
    """Read existing attempts only. A running test can lack its final summary."""
    summary = directory / 'evaluation.json'
    if summary.exists():
        return json.loads(summary.read_text()), sorted(directory.glob('episode-*')), [summary], False, []
    if not allow_heldout:
        raise ValueError('RISE audit requires the saved evaluation.json')
    frozen_path = directory / 'frozen-test-protocol.json'
    bundle = json.loads(frozen_path.read_text())
    record, test = bundle['record'], bundle['declared_protocol']['test']
    folders = sorted(directory.glob('episode-*'))
    pending = [folder.name for folder in folders if not (folder / 'result.json').exists()]
    folders = [folder for folder in folders if (folder / 'result.json').exists()]
    if not folders:
        raise ValueError('No saved held-out attempt is available for replay')
    results = [json.loads((folder / 'result.json').read_text()) for folder in folders]
    runtimes = [row.get('policy_runtime') for row in results]
    runtime = runtimes[0] if all(row == runtimes[0] for row in runtimes) else None
    # This view is labelled partial. It derives identity from the saved freeze;
    # it is not a replacement evaluation artifact or a lap-result summary.
    evaluation = {'backend': 'game', 'teacher_enabled': False, 'training_writes': False,
        'checkpoint_id': record['checkpoint_id'], 'checkpoint_sha256': record['checkpoint_sha256'],
        'training_updates': record['native_dreamer_update_count'],
        'action_readout': test['action_readout'], 'episodes': len(results), 'evaluation': results,
        'policy_runtime': runtime, 'game_evaluation_profile': 'spielberg_inner_test_v1',
        'frozen_test_protocol_sha256': bundle['sha256']}
    if training.get('visual_actor_variant'):
        evaluation['visual_actor_variant'] = training['visual_actor_variant']
    return evaluation, folders, [frozen_path], True, pending


def validate_heldout_replay(directory, evaluation, training, attempts, digest):
    """Verify frozen selection before any inference on existing TEST images."""
    from corsa_env.game_profiles import TRAIN_APP_COMMIT, HELDOUT_APP_COMMIT
    bundle_path = directory / 'frozen-test-protocol.json'
    bundle = json.loads(bundle_path.read_text())
    record = bundle.get('record', {})
    declared_path = ROOT / 'docs/protocols/actual-game-v2.json'
    declared = json.loads(declared_path.read_text())
    test = declared['test']
    if (bundle.get('declared_protocol') != declared or record.get('schema_version') != 1
            or record.get('status') != 'frozen_before_test'
            or record.get('protocol_sha256') != sha256(declared_path)
            or declared['training']['app_commit'] != TRAIN_APP_COMMIT
            or test['app_commit'] != HELDOUT_APP_COMMIT
            or training.get('source', {}).get('simulator_commit') != TRAIN_APP_COMMIT):
        raise ValueError('Held-out replay requires the saved, declared native freeze protocol')
    segments = training.get('training_source_segments', [])
    if any(s.get('source', {}).get('simulator_commit') != TRAIN_APP_COMMIT for s in segments):
        raise ValueError('Undeclared app source in training history')
    datasets = sorted({s['import']['dataset_manifest_sha256'] for s in segments
        if s.get('import', {}).get('dataset_manifest_sha256')})
    identities = {'checkpoint_sha256': digest, 'checkpoint_id': evaluation['checkpoint_id'],
        'training_project_commit': training['source']['project_commit'],
        'training_dataset_manifest_sha256': datasets,
        'native_dreamer_update_count': evaluation['training_updates'],
        'imitation_update_count': training.get('behavior_cloning_updates', 0)}
    if any(record.get(key) != value for key, value in identities.items()):
        raise ValueError('Held-out replay checkpoint, source, dataset or update identity differs from its freeze')
    if evaluation.get('evaluation_source', {}).get('project_commit', record.get('evaluation_project_commit')) != record.get('evaluation_project_commit'):
        raise ValueError('Held-out evaluation source differs from its freeze')
    artifact = bundle.get('selected_development_artifact', {})
    selected = record.get('selected_rise_development_result', {})
    path = (directory / artifact.get('path', '')).resolve()
    if (not path.is_relative_to(directory.resolve()) or not path.is_file()
            or artifact.get('sha256') != selected.get('sha256') or sha256(path) != selected.get('sha256')
            or selected.get('checkpoint_sha256') != digest or selected.get('track_id') != RISE):
        raise ValueError('Missing or changed frozen RISE selection artifact')
    development = json.loads(path.read_text())
    if (development.get('checkpoint_sha256') != digest or development.get('backend') != 'game'
            or development.get('action_readout') != test['action_readout']
            or not development.get('evaluation')
            or any(row.get('track_id') != RISE for row in development['evaluation'])):
        raise ValueError('Frozen development result does not select this RISE actor')
    freeze_hash = bundle.get('sha256', '')
    if (len(freeze_hash) != 64 or any(c not in '0123456789abcdef' for c in freeze_hash)
            or evaluation.get('frozen_test_protocol_sha256') != freeze_hash
            or evaluation.get('game_evaluation_profile') != 'spielberg_inner_test_v1'
            or evaluation['action_readout'] != test['action_readout']
            or not 1 <= len(attempts) <= test['episodes']):
        raise ValueError('Held-out replay settings differ from the frozen test')
    seen = set()
    for folder, result, data, _, _ in attempts:
        index = result['episode']
        if (type(index) is not int or not 0 <= index < test['episodes'] or index in seen
                or folder.name != f'episode-{index:03d}'
                or result.get('track_id') != HELDOUT
                or result.get('game_evaluation_profile') != 'spielberg_inner_test_v1'
                or result.get('frozen_test_protocol_sha256') != freeze_hash
                or result['policy_seed'] != test['policy_seed']
                or result['policy_action_counter_start'] != index * 1000000
                or result.get('environment_seed') != test['policy_seed'] + index * 100000
                or len(data['image']) > test['max_episode_steps'] + 1):
            raise ValueError('Stored held-out attempt differs from its fixed episode identity')
        seen.add(index)
    return [bundle_path, declared_path, path], {'track_id': HELDOUT,
        'frozen_test_protocol_sha256': freeze_hash, 'expected_attempts': test['episodes'],
        'checkpoint_selection_changed': False, 'only_existing_observations_replayed': True}


def load_attempt(folder, expected_track=RISE):
    result = json.loads((folder / 'result.json').read_text())
    states = json.loads((folder / 'states.json').read_text())
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    count = len(data['image'])
    if not count or len(states) < count or any(len(value) != count for value in data.values()):
        raise ValueError('Stored trajectory/state lengths differ')
    incomplete = result.get('status') == 'incomplete'
    if len(states) != count and not (incomplete and len(states) == count + 1):
        raise ValueError('Only an incomplete attempt can have one accepted observation without an actor output')
    for key, space in observation_spaces().items():
        value = data[key]
        if value.dtype != space.dtype or value.shape != (count, *space.shape) or not np.isfinite(value).all():
            raise ValueError(f'Invalid recorded observation: {key}')
    if (data['action'].shape != (count, 2) or data['action'].dtype != np.float32
            or not np.isfinite(data['action']).all()):
        raise ValueError('Invalid recorded actions')
    if not data['is_first'][0] or data['is_first'][1:].any():
        raise ValueError('Replay must begin at the actual reset and contain one episode')
    if data['is_last'][:-1].any() or np.any(data['is_terminal'] & ~data['is_last']):
        raise ValueError('Invalid recorded episode boundaries')
    from corsa_env.game_profiles import TRANSFER_PROFILE, TRANSFER_TRACKS
    allowed = (RISE, HELDOUT)
    if result.get('game_evaluation_profile') == TRANSFER_PROFILE:
        allowed = TRANSFER_TRACKS
    if expected_track not in allowed or result.get('track_id') != expected_track:
        raise ValueError('Stored track differs from the allowed replay scope')
    if result.get('action_readout') not in ('mean', 'sample'):
        raise ValueError('Missing or unsupported action readout')
    for key in ('policy_seed', 'policy_action_counter_start', 'policy_action_counter_end'):
        if type(result.get(key)) is not int or result[key] < 0:
            raise ValueError(f'Missing nonnegative recorded {key}')
    extra_calls = result['policy_action_counter_end'] - result['policy_action_counter_start'] - count
    if extra_calls != 0 and not (incomplete and extra_calls == 1):
        raise ValueError('Recorded policy counter does not match the trajectory length')
    for index, row in enumerate(states[:count]):
        state, info = row['state'], row['info']
        if (info.get('track_id') != expected_track or info.get('mode') != 'agent'
                or info.get('controller_kind') != 'external_agent'
                or any(info.get(key) is not False for key in ('teacher_enabled',
                    'teacher_recommendations_allowed', 'native_ai_execution_enabled',
                    'ai_autopilot', 'human_input_enabled', 'auto_recovery_enabled'))
                or info.get('physics_advances_only_on_step') is not True):
            raise ValueError(f'Recorded attempt is not an isolated learned controller at observation {index}')
        if (state['step_id'] != index or state['tick'] != index * 20
                or abs(state['sim_time'] - index * .04) > 1e-5
                or info['native_physics_ticks'] != index * 20
                or abs(info['native_physics_time_ms'] - index * 40) > 1e-5):
            raise ValueError(f'Recorded fixed-step timing differs at observation {index}')
        if not np.array_equal(data['proprio'][index], np.asarray([state['speed_mps'], state['yaw_rate']], np.float32)):
            raise ValueError(f'Recorded motion input differs from native state at observation {index}')
    # This relation is independent of JAX and of categorical latent draws.
    for index in range(min(count - 1, len(states) - 1)):
        applied = np.asarray(states[index+1]['state']['requested_action'], np.float32)
        if not np.array_equal(applied, np.clip(data['action'][index], -1, 1)):
            raise ValueError(f'Recorded executed control differs from preceding actor proposal at step {index}')
    observations = folder / 'observations.npz'
    if observations.exists():
        with np.load(observations, allow_pickle=False) as archive:
            for key in OBSERVATIONS:
                if not np.array_equal(archive[key][:count], data[key]):
                    raise ValueError('Accepted observations and actor trajectory differ')
    return result, data, states, extra_calls


def add_comparison(stats, key, actual, expected, index):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f'Invalid replay output for {key} at observation {index}')
    item = stats.setdefault(key, {'values': 0, 'unequal_values': 0, 'absolute_error_sum': 0.,
                                 'max_absolute_error': 0., 'first_unequal_observation': None})
    unequal = int(np.count_nonzero(actual != expected))
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    item['values'] += actual.size
    item['unequal_values'] += unequal
    item['absolute_error_sum'] += float(error.sum())
    item['max_absolute_error'] = max(item['max_absolute_error'], float(error.max(initial=0)))
    if unequal and item['first_unequal_observation'] is None:
        item['first_unequal_observation'] = index


def replay_attempt(agent, policy, result, data):
    """Condition on recorded prior proposals; compare before replacing carry.

    Recorded sampled proposals can exceed control limits. The native RSSM
    applies the same clipping as the environment. Keep the raw proposal here
    to reproduce the evaluation carry, and check its clipped sidecar outside.
    """
    start = result['policy_action_counter_start']
    with agent.n_actions.lock:
        agent.n_actions.value = start
    carry = agent.init_policy(1)
    stats = {}
    entry_keys = sorted(key for key in data if key.startswith(('enc/', 'dyn/', 'dec/')))
    for index in range(len(data['image'])):
        previous = np.asarray(jax.device_get(carry[3]['action'][0]))
        expected_previous = np.zeros(2, np.float32) if index == 0 else data['action'][index-1]
        if not np.array_equal(previous, expected_previous):
            raise RuntimeError('Audit failed to supply the recorded previous action')
        obs = {key: data[key][index][None] for key in OBSERVATIONS}
        carry, actions, outputs = policy(carry, obs)
        add_comparison(stats, 'action', actions['action'][0], data['action'][index], index)
        selected_carry = np.asarray(jax.device_get(carry[3]['action'][0]))
        if not np.array_equal(selected_carry, actions['action'][0]):
            raise RuntimeError('Policy carry does not contain its selected action')
        for key in entry_keys:
            if key not in outputs:
                raise ValueError(f'Recorded recurrent entry no longer exists: {key}')
            add_comparison(stats, key, outputs[key][0], data[key][index], index)
        # Stop action differences from contaminating the next recorded input.
        # Latent differences can still propagate, and are reported honestly.
        carry = executed_action_carry(carry, data['action'][index][None])
    for item in stats.values():
        item['mean_absolute_error'] = item.pop('absolute_error_sum') / max(item['values'], 1)
        item['exact_equal'] = item['unequal_values'] == 0
    if int(agent.n_actions) != start + len(data['image']):
        raise RuntimeError('Replay policy counter advanced incorrectly')
    return {'comparisons': stats, 'all_recorded_outputs_exact': all(x['exact_equal'] for x in stats.values()),
        'recurrent_entry_keys': entry_keys, 'recurrent_entries_available': bool(entry_keys),
        'previous_proposals_replayed_exactly': True, 'selected_action_carry_matches': True,
        'replayed_observations': len(data['image']), 'policy_counter_end': int(agent.n_actions)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Source learner ckpt directory')
    parser.add_argument('--evaluation', required=True, help='Recorded evaluation directory')
    parser.add_argument('--output', required=True, help='New JSON file outside source directories')
    parser.add_argument('--platform', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--comparison', choices=('auto', 'exact', 'diagnostic'), default='auto')
    parser.add_argument('--allow-frozen-heldout', action='store_true',
                        help='Replay existing Spielberg attempts only after verifying their saved freeze records')
    args = parser.parse_args(argv)
    checkpoint_root, directory, output = map(lambda p: Path(p).resolve(),
                                            (args.checkpoint, args.evaluation, args.output))
    if output.exists() or output.is_relative_to(checkpoint_root.parent) or output.is_relative_to(directory):
        raise ValueError('Use a new audit file outside the learner and evaluation directories')
    training_path = checkpoint_root.parent / 'run.json'
    config_path = checkpoint_root.parent / 'config.yaml'
    training = json.loads(training_path.read_text())
    evaluation, folders, record_paths, partial, pending = evaluation_record(directory, args.allow_frozen_heldout, training)
    if evaluation.get('backend') != 'game' or evaluation.get('teacher_enabled') is not False:
        raise ValueError('Expected a recorded actual-game learned-policy evaluation with teacher disabled')
    checkpoint_id = evaluation['checkpoint_id']
    if Path(checkpoint_id).name != checkpoint_id:
        raise ValueError('Invalid recorded checkpoint ID')
    selected = checkpoint_root / checkpoint_id
    # Import lazily so the evaluator can import policy_runtime without a cycle.
    from .evaluate import checkpoint_digest
    digest = checkpoint_digest(selected)
    if digest != evaluation['checkpoint_sha256']:
        raise ValueError('Checkpoint bytes differ from the recorded evaluation')
    if training.get('backend') != 'game' or training.get('tracks') != 'rwanda_official_short':
        raise ValueError('Expected a native RISE source learner')
    with (selected / 'agent.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    adapter = load_adapter(saved, training, evaluation)
    if len(folders) != evaluation['episodes'] or not folders:
        raise ValueError('Evaluation attempt count differs from stored folders')
    inputs = [*record_paths, training_path, config_path, *selected.glob('agent*.pkl')]
    attempts = []
    recorded_results = evaluation.get('evaluation', [])
    if len(recorded_results) != len(folders):
        raise ValueError('Evaluation result rows differ from stored attempts')
    for folder, recorded_result in zip(folders, recorded_results):
        result, data, states, extra_calls = load_attempt(folder, HELDOUT if args.allow_frozen_heldout else RISE)
        if result != recorded_result:
            raise ValueError('Attempt result differs from its evaluation summary row')
        if result['action_readout'] != evaluation['action_readout']:
            raise ValueError('Attempt and evaluation readouts differ')
        attempts.append((folder, result, data, states, extra_calls))
        inputs.extend(folder / name for name in ('result.json', 'trajectory.npz', 'states.json'))
        if (folder / 'observations.npz').exists():
            inputs.append(folder / 'observations.npz')
    heldout = None
    if args.allow_frozen_heldout:
        extra_paths, heldout = validate_heldout_replay(directory, evaluation, training, attempts, digest)
        inputs.extend(extra_paths)
    inputs = list(dict.fromkeys(inputs))
    seeds = {item[1]['policy_seed'] for item in attempts}
    if len(seeds) != 1:
        raise ValueError('Expected one recorded policy seed per evaluation')
    hashes_before = {str(p): sha256(p) for p in inputs}
    config = elements.Config.load(config_path).update({'logdir': str(output.parent),
        'seed': seeds.pop(), 'jax.platform': args.platform, 'jax.prealloc': False})
    if args.platform == 'cpu':
        config = config.update({'jax.compute_dtype': 'float32'})
    portal.setup(ipv6=False)
    shape = SimpleNamespace(obs_space=observation_spaces(),
        act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    agent = agent_for(config, shape)
    agent.load(saved)
    if int(agent.n_updates) != evaluation['training_updates']:
        raise ValueError('Native training count differs from the evaluation')
    runtime = policy_runtime(agent, config)
    mode = comparison_mode(args.comparison, evaluation.get('policy_runtime'), runtime)
    policy = PolicyReadout(agent, evaluation['action_readout'], adapter)
    results = []
    for folder, result, data, states, extra_calls in attempts:
        replay = replay_attempt(agent, policy, result, data)
        results.append({'attempt': folder.name, 'recorded_status': result.get('status', 'complete'),
            'recorded_extra_calls_without_transition': extra_calls,
            'executed_control_alignment_passed': True, **replay})
    hashes_after = {str(p): sha256(p) for p in inputs}
    if hashes_before != hashes_after or checkpoint_digest(selected) != digest:
        raise RuntimeError('A source checkpoint or evaluation input changed during the audit')
    exact = all(item['all_recorded_outputs_exact'] for item in results)
    report = {'schema_version': 1, 'comparison_mode': mode,
        'comparison_definition': 'Elementwise numeric equality with zero tolerance; checkpoint identity uses file bytes',
        'status': ('exact_reproduction_passed' if exact else 'exact_reproduction_failed') if mode == 'exact' else 'diagnostic_only',
        'matched_runtime': evaluation.get('policy_runtime') == runtime,
        'exact_reproduction_passed': exact if mode == 'exact' else None,
        'all_recorded_outputs_exact': exact, 'checkpoint_sha256': digest,
        'checkpoint_id': checkpoint_id, 'action_readout': evaluation['action_readout'],
        'visual_actor_variant': training.get('visual_actor_variant'),
        'recorded_runtime': evaluation.get('policy_runtime'), 'replay_runtime': runtime,
        'attempts': results, 'input_files_unchanged': True,
        'frozen_heldout_replay': heldout, 'final_evaluation_summary_available': not partial,
        'pending_attempts_not_replayed': pending,
        'input_sha256': [{'name': p.name, 'scope': 'attempt' if p.parent in folders else 'source',
                          'attempt': p.parent.name if p.parent in folders else None, 'sha256': hashes_before[str(p)]} for p in inputs],
        'notes': ['No simulator connection, teacher call, training update, or checkpoint selection performed.',
            'Replay uses saved observations and the previous recorded raw action proposal. Native RSSM clips its action input.',
            'Each proposed action is compared before the recorded action replaces the carry for the next step.',
            'Different devices or numerical precision can change categorical latent draws; diagnostic mismatches are not policy failures.',
            'Matching runtime fields does not guarantee deterministic GPU kernels. An exact replay mismatch is a reproducibility finding, not proof of a different controller.',
            'Matching outputs supports policy provenance; this audit does not establish a valid lap.']}
    report['notes'].append('Use the separate native trace audit for every applied_controls_per_tick entry and strict lap validity.')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': report['status'], 'comparison_mode': mode,
                      'all_recorded_outputs_exact': exact, 'attempts': len(results)}), flush=True)
    return 1 if mode == 'exact' and not exact else 0


if __name__ == '__main__':
    raise SystemExit(main())
