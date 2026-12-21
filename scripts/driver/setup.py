"""Install the local CPU demo without changing the system Python or Node."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / 'vendor/librecorsa'
GAME_REV = '910669354127b71c3905c8cae0d31aefb695532a'


def chrome():
    custom = os.environ.get('CORSA_CHROME_PATH')
    paths = [custom] if custom else [
        '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
        'google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser']
    for name in paths:
        if path := shutil.which(name):
            return str(Path(path).resolve())
    raise SystemExit('Install Chrome or set CORSA_CHROME_PATH to its executable.')


def check_game():
    if not (APP / '.git').exists():
        raise SystemExit('Run git submodule update --init --recursive first.')
    rev = subprocess.check_output(['git', '-C', APP, 'rev-parse', 'HEAD'], text=True).strip()
    if rev != GAME_REV:
        raise SystemExit('Game version mismatch. Use a clean recursive clone of Dreamer Corsa.')
    edits = subprocess.check_output(
        ['git', '-C', APP, 'status', '--porcelain', '--untracked-files=no'], text=True)
    if edits:
        raise SystemExit('The game has local edits. Use a clean checkout to run the published driver.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--venv', type=Path, required=True)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise SystemExit('Use Python 3.11, e.g. make setup PYTHON=python3.11')
    if not shutil.which('npm'):
        raise SystemExit('Install Node.js with npm before running make setup.')
    check_game()
    print('Found Chrome at', chrome(), flush=True)
    venv = args.venv.resolve()
    if not venv.exists():
        subprocess.run([sys.executable, '-m', 'venv', venv], check=True)
    if not (venv / 'pyvenv.cfg').is_file():
        raise SystemExit('Choose a project virtual environment with VENV=...')
    py = venv / 'bin/python'
    subprocess.run([py, '-c', 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'], check=True)
    requirements = ROOT / 'python/requirements-macos-arm64.lock'
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        # Use the same direct dependencies as training, without the Linux CUDA wheels.
        requirements = venv / 'requirements-cpu.txt'
        lines = (ROOT / 'python/requirements.txt').read_text().splitlines()
        requirements.write_text('requests==2.34.2\n' + ''.join(
            line.split(';')[0] + '\n' for line in lines if not line.startswith(('jax[', 'nvidia-', '#'))))
    print('Installing Python dependencies in', venv, flush=True)
    subprocess.run([py, '-m', 'pip', 'install', '-q', '-r', requirements], check=True)
    env = os.environ.copy()
    for folder, binary in [(ROOT, 'node/bin/node'), (APP, 'next/dist/bin/next')]:
        if not (folder / 'node_modules' / binary).is_file():
            print('Installing Node dependencies in', folder, flush=True)
            subprocess.run(['npm', 'ci', '--include=dev', '--no-fund', '--no-audit'],
                           cwd=folder, env=env, check=True)
        env['PATH'] = str(ROOT / 'node_modules/node/bin') + os.pathsep + env['PATH']


if __name__ == '__main__':
    main()
