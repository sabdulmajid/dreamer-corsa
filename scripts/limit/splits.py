"""Report RISE turn intervals for a recorded episode, using only local files.

python3 scripts/limit/splits.py path/to/episode-000
The v0.4 baseline is generated with the same command on its audited states.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.pace.gap import PROOF, ROOT, crossings
from scripts.pace.lap_profile import local

LABELS = ['Start', *(f'T{i}' for i in range(1, 15)), 'Finish']
BASELINE = ROOT/'evidence/limit/v4-splits.json'


def read(path):
    return json.loads(path.read_bytes())


def portions(controls):
    """Percent of applied ticks, in throttle then brake order."""
    if not controls:
        raise ValueError('Missing control ticks')
    return [round(100 * sum(x[k] >= limit for x in controls) / len(controls), 2)
            for k, limit in [('throttle', .95), ('brake', .05)]]


def timed(rows, lap_ms):
    """Exclude the run-up and any physics ticks after the timed finish."""
    end = rows[-1]['info']
    finish = end['native_physics_time_ms'] - end['native_current_lap_ms']
    start = finish - lap_ms
    points, ticks = [], []
    blocked = ('teacher_enabled', 'teacher_recommendations_allowed', 'native_ai_execution_enabled',
               'ai_autopilot', 'human_input_enabled', 'auto_recovery_enabled')
    for i, row in enumerate(rows):
        info, state = row['info'], row['state']
        elapsed = i * 40 - start
        if (any(info[k] is not False for k in blocked)
                or info['controller_kind'] != 'external_agent' or info['track_split'] != 'train'
                or info['track_id'] != 'rwanda_official_short' or info['vehicle'] != 'lc26'
                or info['native_run_id'] != end['native_run_id']
                or info['native_physics_time_ms'] != i * 40 or state['tick'] != i * 20
                or info['native_out_lap'] != (elapsed < 0)
                or (elapsed >= 0 and info['native_current_lap_ms'] != elapsed % lap_ms)):
            raise ValueError('Invalid driver, reset, or timing line')
        if elapsed >= 0:
            points.append((elapsed, info['track_s_m'], 3.6 * state['speed_mps']))
        for cmd in info['applied_controls_per_tick']:
            if start < cmd['tick'] * 2 <= finish:
                if (cmd['tick'] * 2 != start + 2*(len(ticks)+1)
                        or not all(0 <= cmd[k] <= 1 for k in ('throttle', 'brake'))):
                    raise ValueError('Invalid timed input or tick')
                ticks.append(cmd)
    if len(ticks) * 2 != lap_ms:
        raise ValueError('Missing applied ticks')
    return points, ticks


def measure(episode):
    track = (ROOT/'vendor/librecorsa/public/tracks/rwanda_official_short/track_data.json').read_bytes()
    if sha256(track).hexdigest() != read(PROOF/'race04-audit.json')['track_sha256']:
        raise ValueError('Unexpected track')
    turns = json.loads(track)['turns']
    if [t['number'] for t in turns] != list(range(1, 15)):
        raise ValueError('Expected 14 markers')
    profile = local(episode/'states.json', turns)
    payload = (episode/'states.json').read_bytes()
    rows = json.loads(payload)
    result = read(episode/'result.json')
    run = read(episode.parent/'evaluation.json')
    lap_ms = profile['lap_ms']
    if (sha256(payload).hexdigest() != profile['source_sha256']
            or run['backend'] != 'game' or run['teacher_enabled'] or run['training_writes']
            or run['evaluation'][result['episode']] != result or result['steps']+1 != len(rows)
            or result['final_info'] != rows[-1]['info'] or not result['valid_lap']
            or lap_ms != result['native_lap_time_ms'] or lap_ms != rows[-1]['info']['native_last_lap_ms']):
        raise ValueError('Episode and native result differ')
    points, ticks = timed(rows, lap_ms)
    times = crossings(points, lap_ms, [t['sApprox'] for t in turns])
    markers = []
    previous = 0
    for name, (ms, speed, _, _) in zip(LABELS, times, strict=True):
        marker = dict(marker=name, elapsed_ms=ms, speed_kmh=speed)
        if markers:
            segment = ticks[previous//2:ms//2]
            half = len(segment)//2
            marker.update(first_half_pct=portions(segment[:half]), second_half_pct=portions(segment[half:]))
        markers.append(marker)
        previous = ms
    return dict(states_sha256=profile['source_sha256'], checkpoint_sha256=run['checkpoint_sha256'],
                lap_ms=lap_ms, sector_ms=profile['sector_ms'], peak_kmh=profile['maximum_sample_kmh'],
                lap_pedals_pct=portions(ticks), markers=markers)


def compare(candidate, baseline, board):
    traces = [candidate['markers'], baseline['markers'], board['markers']]
    if any([m['marker'] for m in trace] != LABELS for trace in traces):
        raise ValueError('Mismatched RISE markers')
    out = []
    for marker, b, c in zip(*traces, strict=True):
        a = dict(marker)
        times = [a['elapsed_ms'], b['elapsed_ms'], c['board_ms']]
        if out:
            delta = [x-y for x,y in zip(times, previous)]
            if min(delta) <= 0:
                raise ValueError('Nonmonotonic crossing')
            a.update(interval_ms=delta[0], vs_v4_ms=delta[0]-delta[1],
                     vs_board_ms=delta[0]-delta[2], v4_kmh=b['speed_kmh'], board_kmh=c['board_kmh'])
        else:
            if times != [0,0,0]:
                raise ValueError('Wrong start time')
            a.update(v4_kmh=b['speed_kmh'], board_kmh=c['board_kmh'])
        previous = times
        out.append(a)
    if previous != [candidate['lap_ms'], baseline['lap_ms'], board['lap_ms']]:
        raise ValueError('Intervals do not reconcile with official clocks')
    changes = [(f"{a['marker']} to {b['marker']}", b) for a,b in zip(out, out[1:])]
    def largest(key, sign):
        pairs = [(name, row[key]) for name,row in changes if row[key]*sign > 0]
        return dict(sorted(pairs, key=lambda x: -sign*x[1])[:3])
    return dict(candidate, markers=out, v4_lap_ms=baseline['lap_ms'], board_lap_ms=board['lap_ms'],
        board=board['board'], board_recorded_utc=board['board_recorded_utc'],
        v4_pedals_pct=baseline['lap_pedals_pct'], board_pedals_pct=board['lap_pedals_pct'],
        gap_to_v4_ms=candidate['lap_ms']-baseline['lap_ms'],
        gap_to_board_ms=candidate['lap_ms']-board['lap_ms'],
        largest_board_losses_ms=largest('vs_board_ms', 1),
        largest_v4_losses_ms=largest('vs_v4_ms', 1), largest_v4_gains_ms=largest('vs_v4_ms', -1),
        timing='All times in ms. Positive interval differences mean slower since the previous marker. '
               'Use the official line clocks and linear interpolation by track distance at the 14 turn markers.',
        controls='Each percentage pair gives throttle at least 95%, then brake at least 5%. '
                 'Split each interval into equal time halves using applied 2 ms ticks. Board shares use a coarser trace.',
        limits='Local samples are 40 ms apart. The saved V2 board samples are 40 to 60 ms apart. '
               'Markers need not coincide with apexes. Setup, approach and driving lines can differ. '
               'Differences cannot establish the cause or the optimum.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    args = parser.parse_args()
    candidate = measure(args.episode)
    audit = read(ROOT/'evidence/distill/rise-audit.json')
    reference, = audit['episodes']
    v4_sha = reference['files_sha256']['states.json']
    baseline = candidate if candidate['states_sha256'] == v4_sha else read(BASELINE)
    if (baseline['states_sha256'] != v4_sha or baseline['checkpoint_sha256'] != audit['checkpoint_sha256']
            or baseline['lap_ms'] != reference['native_lap_ms'] or not audit['lap_claim_ready']):
        raise ValueError('Wrong v0.4 reference')
    board, profile = read(PROOF/'gap.json'), read(PROOF/'board-profile.json')
    if (board['board'] != profile['source'] or board['board_recorded_utc'] != profile['recorded_utc']):
        raise ValueError('Wrong leaderboard snapshot')
    board.update(lap_ms=profile['lap_ms'], lap_pedals_pct=[
        profile['throttle_at_least_95pct_time_share_pct'], profile['braking_at_least_5pct_time_share_pct']])
    print(json.dumps(compare(candidate, baseline, board), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
