"""Check the published controls study without installing LibreCorsa or JAX."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1] / 'scripts/smooth11'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def reduction(pair, field):
    original, filtered = pair
    return 100 * (1 - float(filtered[field]) / float(original[field]))


def check(movie):
    meta = json.loads((HERE / 'manifest.json').read_bytes())
    for name, digest in meta['source_sha256'].items():
        require(sha(SCRIPTS / name) == digest, f'Changed experiment source: {name}')
    table = HERE / 'trials.csv'
    require(sha(table) == meta['trials_sha256'], 'Changed trial data')
    with table.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len({r['trace_sha256'] for r in rows}) == 33, 'Incomplete trial list')
    for r in rows:
        clean = r['valid'] == '1'
        fault = int(r['off_track_ms']) + int(r['contact_ms'])
        require(clean == (r['result'] == 'lap_complete') == bool(r['lap_ms'])
                == (not r['failure_tick']) == (fault == 0), 'Inconsistent finish')
        track = meta['tracks'][r['track']]
        require(clean == (float(r['timed_m']) == track['length_m']), 'Invalid distance')
        require(int(r['simulation_ms']) == int(r['commands']) * 40, 'Invalid clock')
        if track['split'] == 'train':
            require(r['replayed_commands'] == r['commands'] and r['inputs_sha256'],
                    'Missing RISE replay')
        else:
            require(not r['replayed_commands'] and not r['inputs_sha256'], 'Unexpected replay')

    rise = [r for r in rows if r['study'] != 'new road']
    require(len(rise) == 25 and sum(int(r['valid']) for r in rise) == 7
            and sum(int(r['commands']) for r in rise) == 54592, 'Incorrect RISE totals')
    pairs = []
    for hw in ('M2', 'RTX 4090'):
        for seed in ('1', '2', '3'):
            both = [r for r in rise if r['hardware'] == hw and r['policy_seed'] == seed
                    and not r['speed_test']]
            arms = {r['controls']: r for r in both}
            expected = {'stock', 'filtered'}
            if hw == 'RTX 4090' or seed == '1':
                expected.update(('exit', 'pace'))
            require(set(arms) == expected and len(both) == len(arms), 'Wrong test group')
            pairs.append((arms['stock'], arms['filtered']))
    require([sum(int(pair[i]['valid']) for pair in pairs) for i in (0, 1)] == [2, 2],
            'Wrong finish counts')
    joint = [p for p in pairs if all(r['lap_ms'] for r in p)]
    require(len(joint) == 1 and [r['lap_ms'] for r in joint[0]] == ['105688', '105900'],
            'Incorrect joint finish')
    for signal, full, partial in [('steer', 23.4, 22.9), ('pedal', 14.2, 17.0)]:
        key = signal + '_100ms'
        require(round(reduction(joint[0], key), 1) == full, 'Incorrect lap comparison')
        changes = [reduction(p, 'first_3km_' + key) for p in pairs]
        require(round(median(changes), 1) == partial, 'Incorrect partial comparison')
    require(median(int(b['first_3km_ms']) - int(a['first_3km_ms']) for a, b in pairs)
            == 172.5, 'Incorrect partial time')
    road = [r for r in rows if r['study'] == 'new road']
    edges = [r for r in road if r['camera'] == 'adaptive-fast']
    require(len(road) == 8 and len(edges) == 4 and sum(int(r['valid']) for r in road) == 4
            and all(r['edge_frames'] == r['commands'] and r['lap_ms'] for r in edges),
            'Incorrect road-edge results')

    film = meta['replay']
    run, = [r for r in rise if r['trace_sha256'] == film['trace_sha256']]
    require(int(run['lap_ms']) == film['native_lap_ms'] == 106108
            and run['hardware'] == 'M2' and run['controls'] == 'filtered'
            and int(run['commands']) * 20 == film['control_samples_checked']
            and not any(film['max'].values()), 'Wrong replay source')
    if movie:
        require(sha(movie) == film['sha256'], 'Changed replay')
    print('Smoothing: 33 starts. Both drivers finished 2/6 paired trials. '
          'The filter cost 0.212 s on their only shared finish.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, help='Check the downloaded Mac replay too.')
    check(parser.parse_args().video)
