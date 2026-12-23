"""Run one matched memory study driver in the original game. Retain all outcomes."""
import argparse
from contextlib import contextmanager, redirect_stdout
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import elements
import numpy as np
import portal

from corsa_env.game import GAME_TRACK, GameEnv
from corsa_learning.audit_policy import observation_spaces
from corsa_learning.common import agent_for, configuration
from scripts.distill.audit_transfer import measure
from scripts.driver.roads import ARCHIVE, ROADS, receive, unpack
from scripts.driver.run import GAME, NODE, ROOT, game_server
from scripts.driver.setup import GAME_REV, check_game, chrome
from scripts.evidence.audit_game import audit_records, require
from scripts.memory9.policy import load_arm
from scripts.variants.development import observation

PLAN = ROOT / 'evidence/closed9/plan.json'
TRAIN = ROOT / 'evidence/memory9/plan.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def session(road, out, limit, archive):
    if road == 'rise':
        path = GAME / 'public/tracks' / GAME_TRACK / 'track_data.json'
        with game_server(out, False) as (_, url):
            env = GameEnv(seed=1, max_steps=limit, game_url=url)

            def advance(cmd):
                obs = env.step(dict(reset=cmd is None, action=np.zeros(2) if cmd is None else cmd))
                return obs, env.state, env.info

            try:
                yield advance, GAME_TRACK, digest(path)
            finally:
                env.close()
        return
    with TemporaryDirectory() as temp:
        track, meta = unpack(archive, road, Path(temp))
        mode = 'smoke' if limit == 25 else ('test' if meta['split'] == 'test' else 'pilot')
        command = [NODE, ROOT / 'scripts/transfer6/drive.mjs', track, mode]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              env=dict(os.environ, CORSA_CHROME_PATH=chrome())) as game:
            launch = receive(game)
            require(launch['teacher_blocked'] and launch['manifest'] == meta, 'Wrong session')

            def advance(cmd):
                if cmd is not None:
                    game.stdin.write((json.dumps(cmd.tolist(), allow_nan=False) + '\n').encode())
                    game.stdin.flush()
                row = receive(game)
                return observation(row), row['state'], row['info']

            yield advance, track.name, meta['files']['track_data.json']
            game.stdin.close()
            require(game.wait(timeout=40) == 0, 'Generated circuit session failed')


def drive(args):
    plan = json.loads(PLAN.read_bytes())
    require(GAME_REV == plan['game_commit'], 'Game revision changed')
    check_game()
    if args.smoke:
        require(args.seed == 367 and args.road in ('rise', 'arc-park'), 'Smoke protocol')
    path = args.fits / f'{args.arm}-{args.seed}.npz'
    fit = json.loads(path.with_suffix('.json').read_bytes())
    require(fit['weights_sha256'] == digest(path) and fit['arm'] == args.arm
            and fit['fit_seed'] == args.seed and fit['updates'] == (100 if args.smoke else 9500)
            and fit['plan_sha256'] == digest(TRAIN), 'Mismatched training record')
    out = args.out.resolve() / f'{args.seed}-{args.arm}-{args.road}'
    out.mkdir(parents=True, exist_ok=False)
    limit = 25 if args.smoke else plan['max_steps']
    portal.setup(ipv6=False)
    shape = SimpleNamespace(obs_space=observation_spaces(),
                            act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    cfg = configuration(SimpleNamespace(model='size1m', logdir=out, seed=1,
                                        platform='cpu', batch_size=8, batch_length=64))
    with (out / 'driver.log').open('x') as log, redirect_stdout(log):
        agent = agent_for(cfg, shape)
        policy = load_arm(agent, path)
        carry = agent.init_policy(1)
    records, actions = [], []
    cmd = None
    with session(args.road, out, limit, args.archive) as (advance, track, track_sha):
        for step in range(limit + 1):
            obs, state, info = advance(cmd)
            require(info['track_id'] == track and info['mode'] == 'agent'
                    and not info['teacher_enabled'] and not info['ai_autopilot']
                    and info['seed'] == 1 and info['initial_speed_mps'] == 5
                    and info['max_steps'] == limit, 'Wrong road, driver or reset')
            records.append(dict(state=state, info=info))
            carry, controls, _ = policy(carry, {k: v[None] for k, v in obs.items()})
            cmd = np.asarray(controls['action'][0], np.float32)
            actions.append(cmd)
            if obs['is_last']:
                break  # Retain the final output for the audit. Never apply it.
            if step % 500 == 0:
                print(out.name, step, 'steps', flush=True)
        else:
            raise RuntimeError('No terminal state')
    with gzip.open(out / 'trace.jsonl.gz', 'xt', compresslevel=3) as log:
        for record, action in zip(records, actions, strict=True):
            log.write(json.dumps(dict(**record, action=action.tolist()), allow_nan=False) + '\n')
    proof = audit_records(records, np.stack(actions))
    result = dict(road=args.road, arm=args.arm, fit_seed=args.seed, smoke=args.smoke,
                  plan_sha256=digest(PLAN), weights_sha256=fit['weights_sha256'],
                  track_sha256=track_sha, driver_sha256=digest(Path(__file__)),
                  policy_sha256=digest(ROOT / 'scripts/memory9/policy.py'),
                  renderer=records[0]['info']['fidelity']['webgl_renderer'],
                  **proof, **measure(records))
    (out / 'result.json').write_text(json.dumps(result, allow_nan=False, indent=2) + '\n')
    print(out.name, result['termination_reason'], result['timed_pct'], flush=True)


if __name__ == '__main__':
    spec = json.loads(PLAN.read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=spec['fit_seeds'], required=True)
    parser.add_argument('--arm', choices=spec['arms'], required=True)
    parser.add_argument('--road', choices=spec['roads'], required=True)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--smoke', action='store_true')
    drive(parser.parse_args())
