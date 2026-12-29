"""Check the public line study without installing Dreamer or the game."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check_file(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    require(actual == expected, f'Changed file {path.name}')


def driving(data):
    rows = data['trials']
    require(Counter(r['study'] for r in rows) == {
        'paired': 6, 'baseline only': 3, 'bounded exploration': 1, 'Mac development': 5,
        'transfer': 4, 'edge comparison': 2}, 'Missing trials')
    for key in ('trace_sha256', 'inputs_sha256'):
        require(len({r[key] for r in rows}) == 21, f'Reused {key}')
    require(sum(r['actions'] for r in rows) == 37603, 'Decision count')
    for r in rows:
        track = data['tracks'][r['track']]
        require(r['replayed_actions'] == r['actions'] > 0 and r['native_ticks'] == r['actions'] * 20
                and abs(r['simulation_seconds'] - r['native_ticks'] / 500) < 1e-9, 'Clock or replay')
        if r['native_valid_lap']:
            require(r['termination_reason'] == 'lap_complete' and r['first_failure_tick'] is None
                    and r['contact_s'] == r['off_track_s'] == 0 and r['native_lap_ms'] > 0
                    and r['on_road_timed_m'] == track['track_length_m'], 'Invalid finish')
            if r['track'] == 'RISE Short':
                require(sum(r['sector_ms']) == r['native_lap_ms'], 'Sector times')
        else:
            require(r['termination_reason'] in ('collision', 'off_track') and r['native_lap_ms'] is None
                    and 0 < r['first_failure_tick'] <= r['native_ticks'], 'Failure record')

    tests = [t for t in data['tracks'].values() if t['split'] == 'test']
    require(len({t['parent_id'] for t in tests}) == 3 and data['tracks']['RISE Short']['split'] == 'train',
            'Track split')
    for seed, distances in [('120269', [143.807, 148.325]), ('120279', [154.111, 165.127])]:
        pair = sorted((r for r in rows if r['track'] == seed), key=lambda r: r['proposal_weight'])
        require([r['on_road_timed_m'] for r in pair] == distances and
                all(r['termination_reason'] == 'collision' and r['policy_seed'] == 1 for r in pair),
                'New road result')
    edges = {r['driver']:r for r in rows if r['track'] == '120289'}
    a, b = edges['edges'], edges['edges-line']
    require(b['native_lap_ms'] - a['native_lap_ms'] == 192 and b['proposal_weight'] == .15,
            'Road-edge comparison')
    require([round(100 * (1 - y/x), 2) for x, y in zip(a['mean_abs_100ms'], b['mean_abs_100ms'])]
            == [1.38, 6.56], 'Road-edge control changes')


def paired(data):
    rows = [r for r in data['trials'] if r['study'] == 'paired']
    require(data['paired_initial_images_equal'] and sum(r['actions'] for r in rows) == 12528, 'Paired starts')
    pairs = []
    for seed in (4, 5, 6):
        old, new = sorted((r for r in rows if r['policy_seed'] == seed), key=lambda r: r['proposal_weight'])
        require(old['driver'] == 'gain-1.12' and new['driver'] == 'line' and new['proposal_weight'] == .4
                and old['device'] == new['device'] == ('2080' if seed == 4 else '1080')
                and old['track'] == new['track'] == 'RISE Short', 'Pair mismatch')
        require(old['native_valid_lap'] == (seed == 6) and not new['native_valid_lap'], 'Finish count')
        require(min(old['first_pass_m'], new['first_pass_m']) >= 3000, 'Short drive')
        pairs.append((old['first_3000m'], new['first_3000m']))

    winner = next(r for r in rows if r['native_valid_lap'])
    board = data['leaderboard']
    require(winner['native_lap_ms'] == 105642 and board['lapTimeMs'] == sum(board['sectorTimesMs']) == 85688
            and board['conditions']['physicsVersion'] == 538, 'Timing reference')
    require([a-b for a,b in zip(winner['sector_ms'], board['sectorTimesMs'])] == [6030, 4778, 9146],
            'Sector differences')
    require([round(a['elapsed_ms']-b['elapsed_ms']) for a,b in pairs] == [1703, 1447, 1500], '3 km splits')
    for key, expected in [('elapsed_ms', 1.55), ('line_error_m', 39.2), ('steer_100ms', 14.7), ('pedal_100ms', 6.2)]:
        old, new = [mean(row[key] for row in group) for group in zip(*pairs)]
        if key == 'line_error_m':
            require([round(old, 2), round(new, 2)] == [2.26, 1.37], 'Line distances')
        result = round((old-new)/1000, 2) if key == 'elapsed_ms' else round(100*(1-new/old), 1)
        require(result == expected, key)


def camera(data):
    fit, recorded, video = data['fit'], data['recorded_camera'], data['film']
    require(fit['updates'] == 4000 and fit['batch'] == 64 and sum(fit['counts'].values()) == 51257,
            'Camera training')
    require(recorded['hashes']['training'] == fit['data_sha256'] and recorded['exact_matches_any'] == 0
            and recorded['frames'] == 2434 and recorded['hashes']['model'] == fit['line_sha256'], 'Recording')
    require([round(recorded[k]['speed_vs_demonstration_kmh']['mae'], 2)
             for k in ('original_gain112', 'new_camera_only')] == [22.58, 10.27], 'Recorded speed error')
    require([round(x, 2) for x in recorded['line_displacement_error_m']['mae']] == [.29, .34, .71],
            'Recorded path error')
    source = next(r for r in data['trials'] if r['trace_sha256'] == video['source_hash'])
    require(not source['native_valid_lap'] and source['device'] == 'M2' and source['proposal_weight'] == .4
            and source['policy_seed'] == 7 and video['replay_physics_match'] and not video['all_camera_checks_passed']
            and video['camera_64px']['worst'] > 1 and video['model'] == fit['line_sha256'], 'Replay scope')
    require(video['decoded_frames'] == 293 and len(video['streams']) == 2 and
            all(float(s['duration']) == 11.72 for s in video['streams']), 'Film length')
    require(data['assets_sha256']['line.npz'] == fit['line_sha256'] and
            data['assets_sha256']['RISE-Short-turn13.mp4'] == video['video_hash'], 'Asset hashes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('film', 'model', 'assets'):
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    data = json.loads((HERE/'results.json').read_text())
    driving(data)
    paired(data)
    camera(data)
    turns = (HERE/'turns.csv').read_text()
    digest = hashlib.sha256(turns.replace('\n', '\r\n').encode()).hexdigest()
    require(digest == data['assets_sha256']['turns.csv'], 'Turn export')
    markers = list(csv.DictReader(turns.splitlines()))
    require(len(markers) == 148 and all(int(m['elapsed_ms'])-int(m['board_ms']) == int(m['gap_ms'])
                                        for m in markers), 'Turn measurements')
    for name, digest in data['assets_sha256'].items():
        if args.assets:
            check_file(args.assets/name, digest)
    if args.model:
        check_file(args.model, data['fit']['line_sha256'])
    if args.film:
        check_file(args.film, data['film']['video_hash'])
    print('Checked 21 drive records, 148 turn markers, camera errors and replay status.')
    print('Three pairs on RISE Short. Original 1/3, learned line 0/3. First 3 km only: 1.55 s faster.')


if __name__ == '__main__':
    main()
