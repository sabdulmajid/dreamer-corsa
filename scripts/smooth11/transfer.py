"""Apply the locked output filters on a generated layout outside the training split."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import elements
import numpy as np
import portal
from corsa_learning.audit_policy import observation_spaces
from scripts.driver.roads import NODE, ROOT, WEIGHTS, check_game, chrome, observation, receive
from scripts.evidence.audit_game import audit_records, require, sha256
from scripts.distill.audit_transfer import measure
from .drive import BASE, decide, load_driver, GAME_REV
from .control import ARMS
from .check import movement

TRACK = 'dc_arc_9507af3427471739'


def trial(track, arm, base, out):
    meta = json.loads((track/'manifest.json').read_bytes())
    require(meta['track_id'] == track.name == TRACK and meta['seed'] == 85689
            and meta['split'] == 'test' and meta['librecorsa_commit'] == GAME_REV,
            'Wrong held-out layout')
    out.mkdir(parents=True, exist_ok=False)
    env = SimpleNamespace(obs_space=observation_spaces(),
                          act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    args = SimpleNamespace(seed=1, weights=WEIGHTS, driver=base)
    policy, carry = load_driver(env, args, out)
    cmd = [NODE, ROOT / 'scripts/transfer6/drive.mjs', track, 'test']
    log = []
    last = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, CORSA_CHROME_PATH=chrome())) as game:
        launch = receive(game)
        require(launch['teacher_blocked'] and launch['manifest'] == meta, 'Wrong session')
        for step in range(6501):
            row = receive(game)
            state, info = row['state'], row['info']
            require(info['track_id'] == TRACK and info['mode']=='agent' and info['seed']==1
                    and info['initial_speed_mps']==5 and info['max_steps']==6500
                    and not info['teacher_enabled'] and not info['ai_autopilot'], 'Game conditions')
            obs = observation(row)
            if obs['is_last']:
                raw = last = np.zeros(2, np.float32)
            else:
                carry, raw, last = decide(policy, carry, obs, last, arm)
            log.append(dict(state=state,info=info,proposal=raw.tolist(),action=last.tolist()))
            if obs['is_last']:
                break
            game.stdin.write((json.dumps(last.tolist(),allow_nan=False)+'\n').encode())
            game.stdin.flush()
        else:
            raise ValueError('Game did not terminate')
        game.stdin.close()
        require(game.wait(timeout=40)==0, 'Unexpected browser exit')
    proof = audit_records(log, np.array([r['action'] for r in log], np.float32))
    trace = out/'trace.jsonl.gz'
    with gzip.open(trace, 'xt', compresslevel=2) as f:
        for row in log:
            f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    result = dict(driver=base, arm=arm, environment_seed=1, policy_seed=1,
                  trace_sha256=sha256(trace), weights_sha256=sha256(WEIGHTS),
                  track_sha256=meta['files']['track_data.json'], **proof, **measure(log))
    if base=='adaptive-fast':
        result['camera_selection'] = policy.stats()
    if result['native_valid_lap']:
        finish = info['native_physics_time_ms'] - info['native_current_lap_ms']
        start = finish - info['native_last_lap_ms']
        u = [[t['steer'], t['throttle']-t['brake']] for r in log
             for t in r['info']['applied_controls_per_tick'] if start < 2*t['tick'] <= finish]
        require(len(u)*2==info['native_last_lap_ms'], 'Incomplete timed lap')
        result['timed'] = movement(np.asarray(u))
    else:
        result['native_lap_ms'] = None
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(base,arm,result['termination_reason'],result['timed_pct'],result['native_lap_ms'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--driver',choices=[BASE,'adaptive-fast'],required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    a=p.parse_args()
    check_game()
    portal.setup(ipv6=False)
    trial(a.track.resolve(),a.arm,a.driver,a.out / (a.driver+'-'+a.arm))
