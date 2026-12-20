"""Check reset only, or run a frozen two-driver study with fresh process state per attempt."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from corsa_env.game import GameEnv
from corsa_env.game_profiles import TRANSFER_PROFILE, validate_evaluation_profile
from corsa_learning.transfer import PROTOCOL, identity, read, pins
from corsa_learning.common import source_provenance


def url(server, venue):
    return f'{server}/play?sim=main&lc26engine=rigid&track={venue}&research=1'


def preflight(app, server, baseline, venue, spec):
    """Never instantiate an agent or permit a step during this check."""
    training = read(baseline/'run.json')
    env = GameEnv(seed=spec['seed'], tracks=(venue,), game_url=url(server,venue),
                  max_steps=spec['max_episode_steps'], evaluation_profile=TRANSFER_PROFILE,
                  game_app_root=app)
    try:
        sensors = env.step(dict(reset=True, action=np.zeros(2, np.float32)))
        validate_evaluation_profile(training['actual_game_profile'], env.profile, TRANSFER_PROFILE)
        if (env.allow_test_actions or env.state['tick'] or env.info['track_id'] != venue
                or not sensors['is_first'] or sensors['reward'] != 0):
            raise RuntimeError('Expected only a fresh reset')
        print(json.dumps(dict(reset=venue, actions=0, ticks=0,
                              role=env.info['track_split'], length=env.info['track_length_m'])), flush=True)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--app', type=Path, required=True)
    p.add_argument('--server', default='http://127.0.0.1:32923')
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--student', type=Path)
    p.add_argument('--freeze', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--role', choices=['baseline','student'])
    args = p.parse_args()
    plan = read(PROTOCOL)
    spec = plan['settings']
    tracks = plan['exposed'] + plan['tests']
    if args.preflight:
        for track in tracks:
            preflight(args.app, args.server, args.baseline, track, spec)
        return
    if not all([args.student, args.output, args.freeze]):
        p.error('Supply both learners, the freeze file and a fresh output directory')
    frozen = read(args.freeze)
    if (any(frozen[k] != v for k,v in pins(source_provenance()).items())
            or any(identity(getattr(args,k)) != frozen['learners'][k] for k in plan['policy_roles'])):
        raise ValueError('Different code, checkpoint or training manifest')
    args.output.mkdir(parents=True, exist_ok=True)
    for role in ([args.role] if args.role else plan['policy_roles']):
        for track in tracks:
            target = args.output / f'{role}-{track}'
            if target.exists():
                raise FileExistsError(target)
            cmd = [sys.executable, '-u', '-m', 'corsa_learning.evaluate',
                   '--backend', 'game', '--tracks', track, '--checkpoint', getattr(args,role)/'ckpt',
                   '--logdir', target, '--game-app-root', args.app, '--game-url',url(args.server,track),
                   '--game-evaluation-profile', TRANSFER_PROFILE, '--heldout-protocol',args.freeze,
                   '--platform',spec['platform'], '--action-readout',spec['action_readout'],
                   '--seed',str(spec['seed']), '--episodes',str(spec['episodes']),
                   '--initial-speed-mps',str(spec['initial_speed_mps']),
                   '--max-episode-steps',str(spec['max_episode_steps']), '--predictions',
                   '--prediction-start-steps',','.join(map(str,spec['prediction_start_steps']))]
            print('Starting', target.name, flush=True)
            with target.with_suffix('.log').open('x') as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            result, = read(target/'evaluation.json')['evaluation']
            print(target.name, result['steps'], result['final_info']['termination_reason'],
                  round(result['final_info']['valid_progress_m'],1), flush=True)


if __name__ == '__main__':
    main()
