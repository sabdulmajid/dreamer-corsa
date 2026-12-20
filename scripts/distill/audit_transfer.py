"""Check the frozen experiment offline. No simulator, route planner or training step."""
import argparse
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import elements
import numpy as np
import portal

from corsa_env.game_profiles import (TRANSFER_PROFILE, validate_evaluation_profile, transfer_venues)
from corsa_learning.audit_policy import (load_attempt, observation_spaces, load_adapter, policy_runtime,
                                         replay_attempt, comparison_mode)
from corsa_learning.common import agent_for
from corsa_learning.policy import PolicyReadout
from corsa_learning.transfer import PROTOCOL, digest, identity, read, pins, validate_actor, validate_data
from scripts.evidence.audit_game import audit_records, audit_frames, require


def measure(records):
    """Exclude the run-up when reporting on-road timed distance."""
    start = records[0]['info']
    end = records[-1]['info']
    length = start['track_length_m']
    approach = length - start['track_s_m'] if start['native_out_lap'] else 0.
    progress = end['valid_progress_m']
    distance = min(length, max(0., progress - approach)) if not end['native_out_lap'] else 0.
    return dict(track_length_m=length, approach_m=round(approach, 3),
                crossed_start=not end['native_out_lap'], on_road_from_reset_m=round(progress, 3),
                on_road_timed_m=round(distance, 3), timed_pct=round(100*distance/length, 3),
                peak_from_reset_kmh=round(3.6*max(r['state']['speed_mps'] for r in records), 2),
                first_failure_tick=end['first_failure_tick'], off_track_s=end['off_track_time_s'],
                contact_s=end['wall_contact_time_s'])


def verify_run(directory, role, track, learner, frozen, freeze_sha, agent, config, saved):
    spec = read(PROTOCOL)
    settings = spec['settings']
    train = read(learner/'run.json')
    enrolled = frozen['learners'][role]
    bundle = read(directory/'frozen-test-protocol.json')
    require(bundle == dict(record=frozen, declared_protocol=spec, role=role, sha256=freeze_sha),
            'Run used a different protocol or checkpoint pair')
    evaluation = read(directory/'evaluation.json')
    app = read(directory/'heldout-app-source.json')
    venue = transfer_venues()['tracks'][track]
    require(app == evaluation['heldout_app_source'] and app['role'] == venue['role']
            and app['files_sha256'] == transfer_venues()['files_sha256']
            and app['base_commit'] == transfer_venues()['source_commit'], 'Different app pin')
    require(evaluation['game_evaluation_profile'] == TRANSFER_PROFILE
            and evaluation['checkpoint_unchanged'] and evaluation['checkpoint_sha256'] == enrolled['checkpoint_sha256']
            and evaluation['evaluation_source'] == frozen['evaluation_source']
            and evaluation['training_source'] == train['source']
            and evaluation['frozen_test_protocol_sha256'] == freeze_sha
            and evaluation['teacher_enabled'] is False and evaluation['training_writes'] is False
            and evaluation['episodes'] == 1 and evaluation['action_readout'] == 'mean', 'Run identity mismatch')
    folder = directory/'episode-000'
    result, data, records, extra = load_attempt(folder, track)
    require(not extra and [result] == evaluation['evaluation']
            and result['episode'] == result['policy_action_counter_start'] == 0
            and result['action_readout'] == 'mean' and result['game_evaluation_profile'] == TRANSFER_PROFILE
            and result['policy_seed'] == result['environment_seed'] == settings['seed']
            and result['final_info'] == records[-1]['info'] and result['return'] == 0
            and np.all(data['reward'] == 0) and data['is_last'][-1]
            and result['frozen_test_protocol_sha256'] == freeze_sha, 'Invalid controls, scope or rewards')
    for r in records:
        info = r['info']
        require(info['venue_id'] == venue['venue_id'] and info['track_split'] == venue['role']
                and abs(info['track_length_m']-venue['length_m']) < .01 and info['assets_ready']
                and info['track_profile']['native_reference_allowed'] is False
                and info['max_steps'] == settings['max_episode_steps']
                and info['initial_speed_mps'] == settings['initial_speed_mps'], 'Track, teacher or start mismatch')
    validate_evaluation_profile(train['actual_game_profile'], result['actual_game_profile'], TRANSFER_PROFILE)
    proof = audit_records(records, data['action'])
    require(proof['native_valid_lap'] is result['valid_lap'] and proof['actions'] == result['steps']
            and proof['native_valid_lap'] == bool(evaluation['lap_successes']), 'Lap claim mismatch')
    proof.update(audit_frames(folder, records, data['image']))
    comparison_mode('exact', evaluation['policy_runtime'], policy_runtime(agent, config))
    policy = PolicyReadout(agent,'mean',load_adapter(saved,train,evaluation))
    replay = replay_attempt(agent,policy,result,data)
    require(replay['all_recorded_outputs_exact'], 'Actor replay failed')
    return dict(role=role, split=venue['role'], policy_seed=settings['seed'],
                checkpoint_sha256=enrolled['checkpoint_sha256'], track_sha256=app['files_sha256'][venue['assets'][0]],
                evaluation_sha256=digest(directory/'evaluation.json'), states_sha256=digest(folder/'states.json'),
                trajectory_sha256=digest(folder/'trajectory.npz'), native_teacher_enabled=False,
                zero_reward_verified=True, exact_replay=True, **proof, **measure(records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('baseline','student','freeze','drives','out'):
        p.add_argument('--'+arg, type=Path, required=True)
    args = p.parse_args()
    frozen = read(args.freeze)
    spec = read(PROTOCOL)
    require(frozen['status'] == 'frozen_before_transfer'
            and all(frozen[k] == v for k,v in pins(frozen['evaluation_source']).items())
            and frozen['learners']['baseline']['checkpoint_sha256'] == spec['frozen_baseline_sha256'],
            'Wrong freeze record')
    student = read(args.student/'run.json')
    validate_data(student)
    validate_actor(student)
    portal.setup(ipv6=False)
    results = []
    shape = SimpleNamespace(obs_space=observation_spaces(),
        act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    for role in spec['policy_roles']:
        learner = getattr(args,role).resolve()
        enrolled = frozen['learners'][role]
        require(enrolled == identity(learner), 'Learner changed')
        config = elements.Config.load(learner/'config.yaml').update({'logdir':str(args.out.parent.resolve()),
            'seed':spec['settings']['seed'],'jax.platform':'cpu','jax.prealloc':False,
            'jax.compute_dtype':'float32'})
        agent = agent_for(config, shape)
        with (learner/'ckpt'/enrolled['checkpoint_id']/'agent.pkl').open('rb') as stream:
            saved = pickle.load(stream)
        agent.load(saved)
        for track in spec['exposed'] + spec['tests']:
            record = verify_run(args.drives/f'{role}-{track}', role, track, learner, frozen,
                                digest(args.freeze), agent, config, saved)
            results.append(record)
            print(track, role, record['termination_reason'], record['on_road_from_reset_m'], flush=True)
        require(enrolled == identity(learner), 'Learner changed during replay')
    with args.out.open('x') as stream:
        json.dump(dict(freeze_sha256=digest(args.freeze), evaluation_source=frozen['evaluation_source'],
                       approach_note='Timed distance subtracts the measured approach from on-road progress and clips to one lap.',
                       results=results),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
