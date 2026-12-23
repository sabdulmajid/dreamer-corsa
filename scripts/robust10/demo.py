"""Inspect matched results or run a new fallback versus memory comparison."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.robust10.verify import (ARMS, FREEZE, PLAN, ROOT, SEEDS, check, digest, read,
                                    verify, verify_freeze)

NAMES = {'original': 'Original', 'fallback': 'Simple fallback',
         'robust': 'Basic repair', 'memory': 'Memory repair'}
MODEL = 'robust-v1.npz'
URL = 'https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/' + MODEL


def display(rows):
    for r in rows:
        reason = r['termination_reason']
        outcome = 'invalid lap' if reason == 'invalid_lap_complete' else reason.replace('_', ' ')
        if r['native_valid_lap']:
            m, ms = divmod(r['native_lap_ms'], 60000)
            outcome = f'{m}:{ms/1000:06.3f}'
        n = r['fault_steps']
        print(f"{NAMES[r['arm']]:25} {outcome:>13}   {r['timed_pct']:7.3f}%   "
              f"{r['detected_fault_steps']}/{n} fault frames flagged")
    if len(rows) == 2:
        f, m = rows
        if f['native_valid_lap'] and m['native_valid_lap']:
            delta = (m['native_lap_ms'] - f['native_lap_ms']) / 1000
            print(f'Both finished. Memory minus fallback time {delta:+.3f} s.')
        elif m['native_valid_lap'] or f['native_valid_lap']:
            print('Only', 'memory' if m['native_valid_lap'] else 'the fallback', 'finished.')
        else:
            print('Neither finished. The percentages exclude the approach.')


def summary(report):
    from collections import Counter
    rows = report['attempts']
    print('Valid finishes on RISE Short. Each fault column has six drives.')
    print(f"{'Driver':25}  Clean    80ms   160ms   320ms   640ms  1280ms    All faults")
    for arm in ARMS:
        items = [r for r in rows if r['arm'] == arm]
        counts = Counter((r['case']+1)//2 for r in items if r['native_valid_lap'])
        columns = [f"{counts[i]}/{6 if i else 3}" for i in range(6)]
        print(f"{NAMES[arm]:25} "+''.join(f'{x:>8}' for x in columns)
              +f"        {sum(counts[i] for i in range(1,6))}/30")
    p = report['scores']['memory_vs']['fallback']
    print(f"Both finished {p['both_valid']} · Memory only {p['candidate_only']} · "
          f"Fallback only {p['reference_only']} · Neither {p['neither']}")


def install(repair, archive):
    from scripts.driver.run import fetch
    from scripts.memory9.archive import install as install_fits
    from scripts.memory9.verify import verify as verify_fits
    freeze = read(FREEZE)
    verify_freeze(read(PLAN), freeze)
    verify_fits()
    weights = ROOT / 'runs/weights/memory9'
    install_fits(weights, read(ROOT / 'evidence/memory9/replay.json'), archive)
    if repair:
        check(digest(repair) == freeze['model_sha256'], 'Unexpected repair archive')
        path = weights / MODEL
        if not path.exists():
            with path.open('xb') as out:
                out.write(repair.read_bytes())
    fetch(weights / MODEL, url=URL, expected=freeze['model_sha256'], max_bytes=1024*1024)
    print('Checked the recurrent actors and both repair models.', flush=True)
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true', help='Drive both policies in fresh Chrome sessions')
    mode.add_argument('--prepare', action='store_true', help='Install and verify the published weights')
    parser.add_argument('--case', type=int, choices=range(11), help='0 is clean. 1–10 use four faults.')
    parser.add_argument('--seed', type=int, choices=SEEDS, default=367, help='Base actor fit')
    parser.add_argument('--archive', type=Path, help='Local memory-drivers-v1.zip')
    parser.add_argument('--repair', type=Path, help='Local robust-v1.npz')
    args = parser.parse_args()
    if not (args.live or args.prepare):
        verify()
        report = read(ROOT / 'evidence/robust10/results.json')
        if args.case is None:
            summary(report)
        else:
            matches = {r['arm']: r for r in report['attempts']
                       if r['fit_seed'] == args.seed and r['case'] == args.case}
            print(f'RISE Short, case {args.case}, actor {args.seed}. Percent of timed lap completed.')
            display([matches[arm] for arm in ARMS])
        return
    weights = install(args.repair, args.archive)
    if not args.live:
        return
    case = 7 if args.case is None else args.case
    out = ROOT / 'runs' / datetime.now().strftime('duel-%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True, exist_ok=False)
    print(f'RISE Short, case {case}, actor {args.seed}. Results in {out}', flush=True)
    rows = []
    for arm in ('fallback', 'memory'):
        subprocess.run([sys.executable, '-B', '-u', '-m', 'scripts.robust10.drive',
                        '--out', out, '--weights', weights, '--case', str(case),
                        '--seed', str(args.seed), '--arm', arm], cwd=ROOT, check=True)
        rows.append(read(out / f'{args.seed}-{case}-{arm}/result.json'))
    print('Local diagnostic. The car received only the corrupted sensor stream during the faults.')
    display(rows)


if __name__ == '__main__':
    main()
