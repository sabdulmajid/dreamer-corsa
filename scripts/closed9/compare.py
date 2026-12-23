"""Drive with three matched policies. Each gets a fresh game and model state."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

from scripts.closed9.verify import PLAN, REPLAY, ROOT, read
from scripts.memory9.archive import install


NAMES = {'full': 'Dreamer with history', 'reset': 'Dreamer reset each step',
         'road': 'Road and motion only'}


def compare(out, fits, seed, road):
    plan = read(PLAN)
    start = plan['fit_seeds'].index(seed)
    order = plan['arms'][start:] + plan['arms'][:start]
    rows = []
    for arm in order:
        print(f'\n{NAMES[arm]} · {road} · fit {seed}', flush=True)
        subprocess.run([sys.executable, '-u', '-m', 'scripts.closed9.drive', '--out', out,
                        '--fits', fits, '--arm', arm, '--road', road, '--seed', str(seed)],
                       cwd=ROOT, check=True)
        row = read(out / f'{seed}-{arm}-{road}/result.json')
        if (row['arm'], row['fit_seed'], row['road'], row['smoke']) != (arm, seed, road, False):
            raise ValueError('Mismatched trial')
        rows.append(row)

    print('\nTimed distance excludes the approach to the starting line.')
    for row in rows:
        outcome = row['termination_reason']
        if row['native_valid_lap']:
            minutes, ms = divmod(row['native_lap_ms'], 60000)
            outcome = f'clean finish {minutes}:{ms/1000:06.3f}'
        print(f"{NAMES[row['arm']]:<26} {row['timed_pct']:7.3f}%   {outcome}")
    print('Local diagnostic only. Results and compressed traces in', out)


def main():
    plan = read(PLAN)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=plan['fit_seeds'], default=367,
                        help='Training seed. The game and policy seeds stay fixed at 1.')
    parser.add_argument('--road', choices=plan['roads'], default='rise')
    parser.add_argument('--archive', type=Path, help='Local copy of memory-drivers-v1.zip')
    args = parser.parse_args()
    from scripts.driver.setup import check_game, chrome
    from scripts.memory9.verify import verify
    check_game()
    chrome()
    verify()
    fits = ROOT / 'runs/weights/memory9'
    print('Checking the nine driver files. The first run downloads them from GitHub.', flush=True)
    install(fits, read(REPLAY), args.archive)
    if args.road != 'rise':
        from scripts.driver.roads import ARCHIVE, ARCHIVE_SHA256, ARCHIVE_URL, fetch
        fetch(ARCHIVE, url=ARCHIVE_URL, expected=ARCHIVE_SHA256)
    out = ROOT / 'runs' / datetime.now().strftime('compare-%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True, exist_ok=False)
    compare(out, fits, args.seed, args.road)


if __name__ == '__main__':
    main()
