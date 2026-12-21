"""Repeat a generated-circuit evaluation with the public LC26 weights in headless Chrome."""
import argparse
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zipfile

import elements
import numpy as np
import portal

from corsa_env import ROOT
from corsa_learning.audit_policy import observation_spaces
from corsa_learning.common import write_json
from corsa_learning.portable import WEIGHTS_SHA256
from scripts.distill.audit_transfer import measure
from scripts.driver.run import NODE, URL, WEIGHTS, fetch, load_driver
from scripts.driver.setup import GAME_REV, check_game, chrome
from scripts.evidence.audit_game import audit_records, require
from scripts.variants.development import observation

ARCHIVE = WEIGHTS.with_name('lc26-roads-v1.zip')
ARCHIVE_URL = URL.rsplit('/', 1)[0] + '/' + ARCHIVE.name
ARCHIVE_SHA256 = 'b1fe8484d9e33efb3f85e74ef2ecc220eec6c540e565d209cd7d4faefb124033'
# Use the actual four meshes. Regenerating on a different platform can change rounding.
ROADS = {
    'arc-park': ('dc_arc_b929ad63d39b0c50', 'train'),
    'switchback': ('dc_arc_fce3902a4cd7464d', 'train'),
    'north': ('dc_arc_7d38a2f92844d770', 'test'),
    'south': ('dc_arc_4b01c932f7a757d3', 'test'),
}


def unpack(path, road, dest):
    """Write just three named files into a new directory. Never extract arbitrary members."""
    track_id, split = ROADS[road]
    with path.open('rb') as stream:
        data = stream.read(4 * 1024 * 1024 + 1)
    require(hashlib.sha256(data).hexdigest() == ARCHIVE_SHA256, 'Road archive SHA-256 mismatch')
    track = dest / track_id
    track.mkdir()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        raw = archive.read(track_id + '/manifest.json')
        meta = json.loads(raw)
        require(meta['track_id'] == track_id and meta['split'] == split
                and meta['librecorsa_commit'] == GAME_REV, 'Unexpected generated road')
        (track / 'manifest.json').write_bytes(raw)
        for name in ('track_data.json', track_id + '.glb'):
            raw = archive.read(track_id + '/' + name)
            require(hashlib.sha256(raw).hexdigest() == meta['files'][name], 'Changed road geometry')
            (track / name).write_bytes(raw)
    return track, meta


def receive(game):
    raw = game.stdout.readline()
    if not raw:
        raise RuntimeError('The generated road session stopped. Check the Chrome diagnostics above.')
    return json.loads(raw)


def drive(args, track, meta, out):
    """Use the original study's isolated browser session and its teacher guard."""
    shape = SimpleNamespace(obs_space=observation_spaces(),
                            act_space={'action': elements.Space(np.float32, (2,), -1, 1)})
    policy, carry = load_driver(shape, args, out)
    mode = 'smoke' if args.smoke else ('test' if meta['split'] == 'test' else 'pilot')
    limit = 25 if args.smoke else 6500
    records, actions = [], []
    command = [NODE, ROOT / 'scripts/transfer6/drive.mjs', track, mode]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, CORSA_CHROME_PATH=chrome())) as game:
        launch = receive(game)
        require(launch['teacher_blocked'] and launch['manifest'] == meta, 'Wrong session')
        with (out / 'controls.jsonl').open('x') as log:
            for step in range(limit + 1):
                row = receive(game)
                state, info = row['state'], row['info']
                require(info['track_id'] == track.name and info['mode'] == 'agent'
                        and not info['teacher_enabled'] and not info['ai_autopilot']
                        and info['seed'] == 1 and info['initial_speed_mps'] == 5
                        and info['max_steps'] == limit, 'Wrong road, driver or reset')
                sensors = observation(row)
                records.append(dict(state=state, info=info))
                carry, controls, _ = policy(carry, {k: v[None] for k, v in sensors.items()})
                action = controls['action'][0]
                actions.append(action)
                if sensors['is_last']:
                    break  # The terminal output is retained for the audit but never applied.
                game.stdin.write((json.dumps(action.tolist(), allow_nan=False) + '\n').encode())
                game.stdin.flush()
                speed = state['speed_mps'] * 3.6
                log.write(json.dumps(dict(step=step, speed_kmh=speed, steer=float(action[0]),
                                          pedal=float(action[1])), allow_nan=False) + '\n')
                if step % 250 == 0:
                    print(f"{state['sim_time']:.0f} s · {speed:.0f} km/h", flush=True)
            else:
                raise RuntimeError('Game did not stop at the step limit')
        game.stdin.close()
        require(game.wait(timeout=40) == 0, 'Generated circuit session failed')
    proof = audit_records(records, np.stack(actions))
    guidance = {'guidance': policy.stats()} if args.driver == 'adaptive' else {}
    return dict(road=args.road, split=meta['split'], driver=args.driver, policy_seed=args.seed,
                environment_seed=1, teacher_enabled=False, game_commit=GAME_REV,
                weights_sha256=WEIGHTS_SHA256, archive_sha256=ARCHIVE_SHA256,
                track_sha256=meta['files']['track_data.json'], **guidance, **proof, **measure(records))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--road', choices=ROADS)
    parser.add_argument('--driver', choices=['adjusted', 'baseline', 'edges', 'edges-fast', 'adaptive'],
                        default='edges')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--smoke', action='store_true', help='Check 25 steps on Arc Park')
    args = parser.parse_args(argv)
    args.seed = 1
    args.road = args.road or ('arc-park' if args.smoke else 'north')
    if args.smoke and args.road != 'arc-park':
        parser.error('Use Arc Park for the short check')
    for path, default in ((args.weights, WEIGHTS), (args.archive, ARCHIVE)):
        if path != default and not path.is_file():
            parser.error(f'File not found: {path}')
    return args


def main():
    args = arguments()
    check_game()
    if not NODE.is_file():
        raise SystemExit('Run make setup before starting the game.')
    fetch(args.weights)
    fetch(args.archive, url=ARCHIVE_URL, expected=ARCHIVE_SHA256)
    out = ROOT / 'runs' / datetime.now().strftime('roads-%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    print(f'LC26 · {args.road} · {args.driver}\nResults in {out}', flush=True)
    portal.setup(ipv6=False)
    with TemporaryDirectory(dir=out) as folder:
        track, meta = unpack(args.archive, args.road, Path(folder))
        result = drive(args, track, meta, out)
    write_json(out / 'result.json', result)
    print(json.dumps(result, indent=2))
    if args.smoke:
        require(result['actions'] == 25 and result['termination_reason'] == 'time_limit',
                'The one-second check did not complete')
        print('Short check complete. No lap claimed.')
    elif result['native_valid_lap']:
        minutes, ms = divmod(result['native_lap_ms'], 60000)
        print(f'Clean lap · {minutes}:{ms/1000:06.3f}')
    else:
        print('No clean finish. The attempt was saved.')
        raise SystemExit(2)


if __name__ == '__main__':
    main()
