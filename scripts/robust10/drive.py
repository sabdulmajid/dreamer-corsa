"""Run one paired camera fault trial, preserving the original LC26 game clock."""
import argparse
from contextlib import contextmanager, redirect_stdout
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
from urllib.parse import urlparse

import elements
import numpy as np
import portal

from corsa_env.game import GAME_TRACK, GameEnv
from corsa_learning.audit_policy import observation_spaces
from corsa_learning.common import agent_for, configuration
from scripts.distill.audit_transfer import measure
from scripts.driver.run import GAME, ROOT, game_server
from scripts.driver.setup import GAME_REV
from scripts.evidence.audit_game import audit_records, require
from scripts.memory9.policy import load_arm
from .sensor import Controller, Faults

EVIDENCE = ROOT / 'evidence/robust10'
PLAN = EVIDENCE / 'plan.json'
MODEL = 'robust-v1.npz'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def initialize(path, out):
    shape = SimpleNamespace(obs_space=observation_spaces(),
                            act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    cfg = configuration(SimpleNamespace(model='size1m', logdir=out, seed=1,
                                        platform='cpu', batch_size=8, batch_length=64))
    with (out / 'driver.log').open('x') as log, redirect_stdout(log):
        agent = agent_for(cfg, shape)
        base = load_arm(agent, path)
        carry = agent.init_policy(1)
    return base, carry


@contextmanager
def server(out, url):
    os.environ.update(DC_RUN_DIR=str(out), CORSA_SHOW_GAME='0')
    if url:
        require(urlparse(url).hostname in ('localhost', '127.0.0.1')
                and os.environ.get('DC_GAME_COMMIT') == GAME_REV,
                'Use a locally verified game server')
        yield url
    else:
        with game_server(out, False) as (_, local):
            yield local


def identity(args, plan):
    base = args.weights / f'full-{args.seed}.npz'
    actor = digest(base)
    expected = read(ROOT / 'evidence/memory9/replay.json')['weights_sha256'][base.stem]
    require(actor == expected, 'Wrong recurrent driver')
    model = digest(args.weights / MODEL) if args.arm in ('robust', 'memory') else None
    track = Path(os.environ.get('DC_TRACK_FILE', GAME / 'public/tracks' / GAME_TRACK / 'track_data.json'))
    require(digest(track) == plan['track_sha256'] and GAME_REV == plan['game_commit'], 'Wrong game')
    source = os.environ.get('DC_SOURCE_COMMIT')
    if not source:
        source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    require(bool(re.fullmatch('[0-9a-f]{40}', source)), 'Source revision needed')
    if not args.smoke:
        frozen = read(EVIDENCE / 'freeze.json')
        require(frozen['plan_sha256'] == digest(PLAN)
                and frozen['weights_sha256'][str(args.seed)] == actor
                and (model is None or model == frozen['model_sha256']), 'Unfrozen model or schedule')
        for rel, sha in frozen['files_sha256'].items():
            require(digest(ROOT / rel) == sha, f'Changed source {rel}')
        if args.url:
            require(source == frozen['source_commit'], 'Unexpected cluster source')
    return base, dict(weights_sha256=actor, model_sha256=model, track_sha256=digest(track),
                      plan_sha256=digest(PLAN), source_commit=source)


def trial(args):
    plan = read(PLAN)
    base_path, ids = identity(args, plan)
    out = args.out.resolve() / f'{args.seed}-{args.case}-{args.arm}'
    out.mkdir(parents=True, exist_ok=False)
    portal.setup(ipv6=False)
    base, carry = initialize(base_path, out)
    driver = Controller(args.arm, base, args.weights / MODEL)
    events = plan['cases'][args.case]['events']
    if args.smoke:
        events = [dict(start=5+i*5, steps=3, kind=k)
                  for i, k in enumerate(('black', 'stuck', 'band', 'blur'))]
    faults = Faults(events)
    limit = 25 if args.smoke else plan['max_steps']
    records, actions = [], []
    cmd = np.zeros(2, np.float32)
    with server(out, args.url) as url:
        env = GameEnv(seed=1, max_steps=limit, game_url=url)
        try:
            for step in range(limit + 1):
                obs = env.step(dict(reset=step == 0, action=cmd))
                i = env.info
                require(i['track_id'] == GAME_TRACK and i['mode'] == 'agent'
                        and not i['teacher_enabled'] and not i['ai_autopilot']
                        and not i['teacher_recommendations_allowed'] and i['seed'] == 1
                        and i['initial_speed_mps'] == 5 and i['max_steps'] == limit, 'Wrong reset')
                if obs['is_last']:
                    # The terminal row has no applied action.
                    cmd, bad, fault = np.zeros(2, np.float32), False, None
                else:
                    image, fault = faults.apply(step, obs['image'])
                    carry, cmd, bad = driver.step(carry, dict(obs, image=image, reward=np.float32(0)))
                records.append(dict(state=env.state, info=i, bad=bad, fault=fault))
                actions.append(cmd)
                if obs['is_last']:
                    break
                if step % 500 == 0:
                    print(out.name, step, 'decisions', flush=True)
            else:
                raise RuntimeError('Missing termination')
        finally:
            env.close()
    trace = out / 'trace.jsonl.gz'
    with gzip.open(trace, 'xt', compresslevel=2) as log:
        for record, action in zip(records, actions, strict=True):
            log.write(json.dumps(dict(**record, action=action.tolist()), allow_nan=False) + '\n')
    proof = audit_records(records, np.stack(actions))
    live = records[:-1]
    reached = []
    for e in events:
        segment = live[e['start']:e['start']+e['steps']]
        if segment:
            reached.append(dict(start=e['start'], kind=e['kind'], steps=len(segment),
                                detected=sum(r['bad'] for r in segment)))
    result = dict(arm=args.arm, fit_seed=args.seed, case=args.case, smoke=args.smoke,
                  policy_seed=1, environment_seed=1, **ids, trace_sha256=digest(trace),
                  renderer=records[0]['info']['fidelity']['webgl_renderer'],
                  sector_ms=records[-1]['info']['native_sector_times_ms'] if proof['native_valid_lap'] else None,
                  fault_steps=sum(r['fault'] is not None for r in live),
                  detected_fault_steps=sum(r['bad'] and r['fault'] is not None for r in live),
                  detected_clean_steps=sum(r['bad'] and r['fault'] is None for r in live),
                  events=reached, **proof, **measure(records))
    if not result['native_valid_lap']:
        result['native_lap_ms'] = None
    tmp = out / 'result.partial'
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    tmp.rename(out / 'result.json')
    print(out.name, result['termination_reason'], result['timed_pct'], result['native_lap_ms'], flush=True)


if __name__ == '__main__':
    spec = read(PLAN)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--arm', choices=spec['arms'], required=True)
    parser.add_argument('--case', type=int, choices=range(len(spec['cases'])), required=True)
    parser.add_argument('--seed', type=int, choices=spec['fit_seeds'], required=True)
    parser.add_argument('--url', help='Loopback address of a verified cluster game build')
    parser.add_argument('--smoke', action='store_true')
    trial(parser.parse_args())
