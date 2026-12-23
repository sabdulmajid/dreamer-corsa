"""Execute a balanced subset of the frozen LC26 matrix in one Slurm allocation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ARMS = ('original', 'fallback', 'robust', 'memory')


def trials(slot):
    if not 0 <= slot < 11:
        raise ValueError('Unknown slot')
    for index, seed in enumerate((367, 368, 369)):
        case = (slot + 4 * index) % 11
        start = (case + index) % len(ARMS)
        for arm in ARMS[start:] + ARMS[:start]:
            yield seed, case, arm


def device(folder):
    files = list(folder.glob('game-browser-*.device-private.json'))
    if not files:
        return None
    if len(files) != 1:
        raise RuntimeError('Expected one browser per trial')
    record = json.loads(files[0].read_bytes())
    if not record['verified'] or len(record['visibleUuids']) != 1:
        raise RuntimeError('Wrong GPU device for browser')
    return record


def browser_mib(record):
    """Sample graphics memory only for the verified Chrome GPU process."""
    raw = subprocess.check_output(['nvidia-smi', '-q', '-x'], timeout=10)
    pids = set(record['gpuPids'])
    values = []
    for gpu in ET.fromstring(raw).findall('gpu'):
        if gpu.findtext('uuid') not in record['visibleUuids']:
            continue
        for process in gpu.findall('./processes/process_info'):
            if int(process.findtext('pid')) in pids:
                value = process.findtext('used_memory', '').split()
                if len(value) == 2 and value[1] == 'MiB':
                    values.append(int(value[0]))
    return sum(values) if values else None


def conduct(root, seed, case, arm):
    key = f'{seed}-{case}-{arm}'
    folder = root / 'live' / key
    if folder.exists():
        raise FileExistsError(f'Trial folder exists: {key}')
    command = [sys.executable, '-B', '-u', '-m', 'scripts.robust10.drive',
               '--weights', root / 'weights', '--out', folder.parent, '--seed', str(seed),
               '--case', str(case), '--arm', arm, '--url', os.environ['CORSA_GAME_URL']]
    start = time.monotonic()
    samples = []
    print(f'Begin {key}', flush=True)
    with subprocess.Popen(command) as child:
        while True:
            try:
                status = child.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                try:
                    record = device(folder)
                    if record and (value := browser_mib(record)) is not None:
                        samples.append(value)
                except (OSError, ValueError, subprocess.SubprocessError, ET.ParseError) as error:
                    # A missed measurement must not trigger another driving attempt.
                    print(f'Memory sample unavailable: {error}', flush=True)
    if status:
        raise RuntimeError(f'{key} exited with {status}')
    data = json.loads((folder / 'result.json').read_bytes())
    with (folder / 'trace.jsonl.gz').open('rb') as stream:
        trace = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (not device(folder) or 'RTX 3090' not in data['renderer']
            or (seed, case, arm) != (data['fit_seed'], data['case'], data['arm'])
            or data['smoke'] or data['trace_sha256'] != trace):
        raise RuntimeError(f'Trial audit failed: {key}')
    metrics = dict(trial=key, seconds=round(time.monotonic() - start, 3),
                   job_id=os.environ['SLURM_JOB_ID'], samples=len(samples),
                   sampled_browser_peak_mib=max(samples, default=None))
    with (folder / 'worker.json').open('x') as stream:
        json.dump(metrics, stream)
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    for trial in trials(int(sys.argv[2])):
        conduct(Path(sys.argv[1]), *trial)
