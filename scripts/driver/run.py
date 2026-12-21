"""Watch or evaluate a frozen camera driver in LibreCorsa's original LC26."""
import argparse
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace

import numpy as np
import portal

from corsa_env.game import GameEnv
from corsa_env.game_lap import valid_native_lap
from corsa_learning.common import agent_for, configuration, write_json
from corsa_learning.portable import load_policy, WEIGHTS_SHA256
from scripts.compute.drive_local import GAME, NEXT, NODE, ROOT, ROUTE, wait_for_local_server
from scripts.driver.setup import chrome, check_game, GAME_REV

WEIGHTS = ROOT / 'runs/weights/lc26-rise-v1.npz'
URL = 'https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.0/' + WEIGHTS.name
RISE_GAINS = {'gain-1.08': 1.08, 'gain-1.12': 1.12, 'adaptive-fast': 1.08}
ADAPTIVE = ('adaptive', 'adaptive-fast')
ROAD_DRIVERS = ('adjusted', 'baseline', 'edges', 'edges-fast', *ADAPTIVE)
DRIVERS = (*ROAD_DRIVERS, 'gain-1.08', 'gain-1.12')


def fetch(path, *, url=URL, expected=WEIGHTS_SHA256, max_bytes=4 * 1024 * 1024):
    if path.is_file():
        with path.open('rb') as stream:
            if path.stat().st_size > max_bytes or hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected file at {path}. Move this file aside and retry.')
        return
    import requests
    print('Downloading', path.name, 'from GitHub…', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                digest = hashlib.sha256()
                for block in response.iter_content(65536):
                    stream.write(block)
                    digest.update(block)
                    if stream.tell() > max_bytes:
                        raise ValueError('LC26 archive exceeds the expected size')
                if digest.hexdigest() != expected:
                    raise ValueError(f'Download did not match the expected digest for {path.name}')
                stream.flush()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)


@contextmanager
def game_server(out, show):
    check_game()
    if not NODE.is_file() or not NEXT.is_file():
        raise SystemExit('Run make setup before starting the game.')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    os.environ.update(CORSA_CHROME_PATH=chrome(), DC_RUN_DIR=str(out),
                      CORSA_SHOW_GAME='1' if show else '0')
    env = dict(os.environ, NEXT_PUBLIC_HOSTED_CONTENT='0', NEXT_PUBLIC_ONLINE_API='',
               NEXT_TELEMETRY_DISABLED='1')
    with (out / 'server.log').open('w') as log:
        server = subprocess.Popen([NODE, NEXT, 'dev', '--hostname', '127.0.0.1',
                                   '--port', str(port)], cwd=GAME, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for_local_server(server, port)
            yield server, f'http://127.0.0.1:{port}{ROUTE}'
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


def load_driver(env, args, out):
    cfg = configuration(SimpleNamespace(model='size1m', logdir=out, seed=args.seed,
                                        platform='cpu', batch_size=8, batch_length=64))
    with (out / 'driver.log').open('w') as log, redirect_stdout(log):
        agent = agent_for(cfg, env)
        policy = load_policy(agent, args.weights, baseline=args.driver not in ('adjusted', 'adaptive'))
        if args.driver in RISE_GAINS:
            import jax
            # Always start from the unadjusted camera. Never compound multipliers.
            kernel = np.array(policy.adapter['camera']['w2'], copy=True)
            kernel[:, 1] *= RISE_GAINS[args.driver]
            policy.adapter['camera']['w2'] = jax.device_put(kernel)
        if args.driver in ('edges', 'edges-fast', *ADAPTIVE):
            from scripts.transfer6.camera import apply_calibration
            folder = ROOT / 'evidence/transfer'
            data = (folder / 'calibration.json').read_bytes()
            expected = json.loads((folder / 'freeze.json').read_bytes())['calibration_sha256']
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError('Road-edge calibration mismatch')
            calibration = json.loads(data)
            if args.driver in ('edges-fast', 'adaptive-fast'):
                plan = json.loads((ROOT / 'evidence/matrix8/pace/plan.json').read_bytes())
                calibration['cruise'] = plan['new_cruise_mps']
                frozen = json.loads((ROOT / 'evidence/matrix8/pace/freeze.json').read_bytes())
                raw = (json.dumps(calibration, indent=2) + '\n').encode()
                if hashlib.sha256(raw).hexdigest() != frozen['calibration_sha256']:
                    raise ValueError('Faster road-edge calibration mismatch')
            if args.driver in ADAPTIVE:
                from scripts.guidance8.camera import GuidedPolicy
                policy = GuidedPolicy(policy, calibration)
            else:
                apply_calibration(policy, calibration)
        return policy, agent.init_policy(1)


def latency(values):
    # The initial JAX compilation is distinct from the steady-state loop.
    if len(values) < 2:
        return None
    median, p95 = np.percentile(values[1:], [50, 95])
    return dict(median_ms=round(float(median), 3), p95_ms=round(float(p95), 3),
                over_40_ms=sum(t > 40 for t in values[1:]), samples=len(values)-1)


def drive(env, policy, carry, out, record=False, *, forecast_start=None, samples=None):
    from corsa_learning.native_video import NativeCanvasRecorder
    if forecast_start is not None and samples is None:
        raise ValueError('A forecast needs an observation buffer')
    obs = env.step(dict(reset=True, action=np.zeros(2, np.float32)))
    renderer = env.info['fidelity']['webgl_renderer']
    print('LibreCorsa ready ·', renderer, flush=True)
    initial_image = obs['image'].copy()
    recorder = NativeCanvasRecorder(out) if record else None
    speeds, policy_ms, loop_ms = [], [], []
    try:
        with (out / 'controls.jsonl').open('x') as log:
            while True:
                if recorder:
                    recorder.add(env.capture_native(), env.state, env.info, obs['image'])
                speeds.append(float(obs['proprio'][0]) * 3.6)
                if obs['is_last']:
                    break
                step = env.state['step_id']
                started = time.perf_counter()
                carry, actions, _ = policy(carry, {k: v[None] for k, v in obs.items()})
                cmd = np.asarray(actions['action'][0], np.float32)
                policy_ms.append((time.perf_counter()-started)*1000)
                if forecast_start is not None and forecast_start <= step < forecast_start + 64:
                    samples.append(dict(image=obs['image'].copy(), proprio=obs['proprio'].copy(),
                                        action=cmd.copy()))
                obs = env.step(dict(reset=False, action=cmd))
                loop_ms.append((time.perf_counter()-started)*1000)
                log.write(json.dumps(dict(step=step, speed_kmh=speeds[-1], steer=float(cmd[0]),
                                          pedal=float(cmd[1]), policy_ms=policy_ms[-1],
                                          loop_ms=loop_ms[-1]), allow_nan=False)+'\n')
                if (step+1) % 250 == 0:
                    print(f"{env.state['sim_time']:.0f} s · {obs['proprio'][0]*3.6:.0f} km/h",
                          flush=True)
    finally:
        if recorder:
            recorder.close()
    info = env.info
    if not policy_ms or env.state['tick'] != 20 * len(policy_ms):
        raise ValueError('Control count and physics ticks do not agree')
    if len(policy_ms) >= 25 and np.array_equal(initial_image, obs['image']):
        raise ValueError('The game camera did not advance')
    valid = bool(obs['is_terminal'] and valid_native_lap(info))
    return dict(clean_lap=valid, lap_ms=info['native_last_lap_ms'] if valid else None,
                reason=info['termination_reason'], peak_kmh_including_approach=round(max(speeds), 2),
                actions=len(policy_ms), ticks=env.state['tick'], sim_seconds=env.state['sim_time'],
                contact_s=info['wall_contact_time_s'], off_track_s=info['off_track_time_s'],
                policy=latency(policy_ms), policy_to_next_observation=latency(loop_ms),
                first_policy_ms=round(policy_ms[0], 3), renderer=renderer)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--driver', choices=DRIVERS, default='adjusted')
    p.add_argument('--weights', type=Path, default=WEIGHTS)
    p.add_argument('--steps', type=int, default=9000)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--show', action='store_true')
    p.add_argument('--record', action='store_true')
    p.add_argument('--forecast-start', type=int, metavar='STEP',
                   help='After driving, compare 32 predicted frames with the game after 32 context frames')
    p.add_argument('--prepare', action='store_true', help='Download and check weights only')
    args = p.parse_args()
    if not 1 <= args.steps <= 9000 or not 0 <= args.seed < 2**31:
        p.error('Use 1–9000 steps and a nonnegative 31-bit seed')
    if args.forecast_start is not None and not 0 <= args.forecast_start <= args.steps - 64:
        p.error('Choose a nonnegative forecast start with room for 64 decisions')
    if args.weights != WEIGHTS and not args.weights.is_file():
        p.error('The given --weights file does not exist')
    fetch(args.weights)
    if args.prepare:
        print('LC26 weights verified. Run make smoke, make demo or make evaluate.')
        return
    out = ROOT / 'runs' / datetime.now().strftime('lc26-%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    print(f'LC26 · RISE Short · {args.driver} · seed {args.seed}\nResults in {out}', flush=True)
    portal.setup(ipv6=False)
    samples = []
    with game_server(out, args.show) as (server, url):
        env = GameEnv(seed=args.seed, max_steps=args.steps, game_url=url)
        try:
            print('Loading Dreamer and the original game. First compilation can take a minute.')
            policy, carry = load_driver(env, args, out)
            if server.poll() is not None:
                raise SystemExit(f'Game server stopped. Run one RISE demo per checkout. See {out / "server.log"}')
            result = drive(env, policy, carry, out, args.record,
                           forecast_start=args.forecast_start, samples=samples)
            if args.driver in ADAPTIVE:
                result['guidance'] = policy.stats()
        finally:
            env.close()
    result.update(driver=args.driver, seed=args.seed, game_commit=GAME_REV,
                  weights_sha256=WEIGHTS_SHA256, step_limit=args.steps, recording=args.record,
                  track=env.track_id, show=args.show, device='cpu')
    write_json(out / 'result.json', result)
    print(json.dumps(result, indent=2))
    if args.forecast_start is not None:
        if len(samples) == 64:
            from scripts.driver.predict import predict
            predict(args.weights, samples, out, args.seed)
            print('Forecast comparison saved to', out / 'forecast.png')
        else:
            print('The game ended before the prediction window was complete.')
        result.update(forecast_start=args.forecast_start, forecast_complete=len(samples) == 64)
        write_json(out / 'result.json', result)
    if result['clean_lap']:
        minutes, ms = divmod(result['lap_ms'], 60000)
        print(f'Clean lap · {minutes}:{ms/1000:06.3f}')
    elif result['reason'] == 'time_limit' and args.steps < 9000:
        print('Short check complete. No lap claimed.')
    else:
        print('No clean finish. The attempt was saved.')
        raise SystemExit(2)


if __name__ == '__main__':
    main()
