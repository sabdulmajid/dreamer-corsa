"""Run a saved actor in the original LC26 on RISE, keeping all files local."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
GAME = ROOT / 'vendor/librecorsa'
NODE = ROOT / 'node_modules/node/bin/node'
NEXT = GAME / 'node_modules/next/dist/bin/next'
ROUTE = '/play?sim=main&lc26engine=rigid&track=rwanda_official_short&research=1'


def wait_for_local_server(server, port):
    for _ in range(300):
        if server.poll() is not None:
            break
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=.2):
                return
        except OSError:
            time.sleep(.2)
    raise RuntimeError('The local game did not start. See server.log in the new run directory.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path, help='Trusted trained ckpt/ directory')
    p.add_argument('--show', action='store_true', help='Open a separate live Chrome window')
    p.add_argument('--output', type=Path, help='New run folder. Default runs/local-TIMESTAMP')
    p.add_argument('--steps', default=9000, type=int, help='Decision limit. Use 25 for a one-second check.')
    p.add_argument('--seed', default=0, type=int)
    args = p.parse_args()
    checkpoint = args.checkpoint.resolve()
    if not (checkpoint / 'latest').is_file() or not (checkpoint.parent / 'run.json').is_file():
        p.error('Expected a trusted learner with run.json and ckpt/latest. Pass its ckpt/ folder.')
    if not 1 <= args.steps <= 9000:
        p.error('--steps must be in 1..9000')
    if not NEXT.is_file() or not NODE.is_file():
        p.error('Install the root and game dependencies first. See docs/RUN_GAME.md.')
    out = (args.output or ROOT / 'runs' / datetime.now().strftime('local-%Y%m%d-%H%M%S-%f')).resolve()
    if out.exists():
        p.error('Choose a new output directory to preserve earlier recordings.')
    env = os.environ.copy()
    env.pop('DC_SOURCE_STATE_FILE', None)
    env.pop('DC_GAME_VERIFY_GPU', None)
    chrome = Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if chrome.is_file():
        env.setdefault('CORSA_CHROME_PATH', str(chrome))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env.update(NEXT_PUBLIC_HOSTED_CONTENT='0', NEXT_PUBLIC_ONLINE_API='', NEXT_TELEMETRY_DISABLED='1',
               DC_RUN_DIR=str(out), CORSA_SHOW_GAME='1' if args.show else '0',
               CORSA_GAME_URL=f'http://127.0.0.1:{port}{ROUTE}', PYTHONPATH=str(ROOT / 'python'))
    out.mkdir(parents=True)
    print('Saving this drive in', out, flush=True)
    with (out / 'server.log').open('w') as log:
        server = subprocess.Popen([NODE, NEXT, 'dev', '--hostname', '127.0.0.1', '--port', str(port)],
            env=env, cwd=GAME, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_for_local_server(server, port)
            evaluation = out / 'evaluation'
            print('Loading the policy and original game. The first compile may take a minute.', flush=True)
            cmd = [sys.executable, '-u', '-m', 'corsa_learning.evaluate', '--backend', 'game',
                   '--tracks', 'rwanda_official_short', '--checkpoint', checkpoint, '--logdir', evaluation,
                   '--platform', 'cpu', '--episodes', '1', '--seed', str(args.seed),
                   '--max-episode-steps', str(args.steps), '--initial-speed-mps', '5',
                   '--action-readout', 'mean', '--predictions',
                   '--prediction-start-steps', '0,400,800,1200,1600,2000']
            with (out / 'driver.log').open('w') as log_actor:
                code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=log_actor, stderr=subprocess.STDOUT)
            if code:
                raise SystemExit(f'Driver stopped. See {out / "driver.log"}')
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                server.wait(timeout=20)
    row = json.loads((evaluation / 'evaluation.json').read_text())['evaluation'][0]
    print('Recorded', row['steps'], 'actions in', row['simulation_time_s'], 'simulated seconds.')
    if row['valid_lap']:
        print('Game lap', row['native_lap_time_ms'] / 1000, 's')
    else:
        print('No valid lap.', row['final_info']['termination_reason'])
    print('Original game recording', evaluation / 'episode-000/native-canvas.mp4')


if __name__ == '__main__':
    main()
