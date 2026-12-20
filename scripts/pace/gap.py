"""Locate elapsed time differences between motion-04 and the public V2 LC26 leader.

From the project root, run python3 scripts/pace/gap.py PATH_TO_RACE04
The script reads the public board. It only prints aggregate crossing measurements.
"""
import argparse
from bisect import bisect_left
import hashlib
import json
from math import isfinite
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
PROOF = ROOT / 'evidence/pace'
LENGTH = 5340


def crossings(points, lap_ms, markers):
    """Return clock time, speed and sampling brackets for each marker and each timing line."""
    t, s, v = map(list, zip(*points))
    # The last sample is just beyond the timing line. The clock can already show the next lap.
    if not (0 <= t[0] < 100 and lap_ms <= t[-1] < lap_ms + 100
            and 0 <= s[0] < 10 and 0 <= s[-1] < 10 and s[-2] > LENGTH - 10):
        raise ValueError('Expected exactly one flying lap with timing line samples')
    s[-1] += LENGTH
    if (not all(isfinite(x) for x in t+s+v)
            or any(not 0 < b-a <= 100 for a,b in zip(t,t[1:]))
            or any(not 0 < b-a < 15 for a,b in zip(s,s[1:]))):
        raise ValueError('Gaps or reversals in the time or distance samples')
    if not markers or not all(a < b for a,b in zip([s[0]]+markers,markers+[LENGTH])):
        raise ValueError('Markers must lie in increasing order inside the lap')
    out = [(0, round(v[0], 1), 0, 0)]
    for distance in [*markers, LENGTH]:
        hi = bisect_left(s, distance)
        lo = hi-1
        ratio = (distance-s[lo])/(s[hi]-s[lo])
        speed = round(v[lo] + ratio*(v[hi]-v[lo]), 1)
        if distance == LENGTH:
            out.append((lap_ms, speed, lap_ms, lap_ms))
        else:
            ms = round(t[lo] + ratio*(t[hi]-t[lo]))
            out.append((ms, speed, t[lo], t[hi]))
    return out


def intervals(motion, board):
    previous_gap = lower = upper = 0
    for i, (local, leader) in enumerate(zip(motion,board,strict=True)):
        elapsed, speed, lo, hi = local
        ref, ref_speed, ref_lo, ref_hi = leader
        gap = elapsed - ref
        label = 'Start' if i == 0 else 'Finish' if i == len(motion)-1 else f'T{i}'
        yield dict(marker=label, motion_ms=elapsed, board_ms=ref, motion_kmh=speed, board_kmh=ref_speed,
                   gap_ms=gap, interval_delta_ms=gap-previous_gap,
                   interval_bracket_ms=[lo-ref_hi-upper, hi-ref_lo-lower])
        previous_gap, lower, upper = gap, lo-ref_hi, hi-ref_lo


def main():
    from leaderboard import leader, read, verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('race04',type=Path)
    parser.add_argument('--app',type=Path,default=ROOT/'vendor/librecorsa')
    args = parser.parse_args()
    audit = json.loads((PROOF/'race04-audit.json').read_bytes())
    track = (args.app/'public/tracks/rwanda_official_short/track_data.json').read_bytes()
    log = (args.race04/'drive.jsonl').read_bytes()
    if (not audit['native_valid_lap'] or hashlib.sha256(track).hexdigest()!=audit['track_sha256']
            or hashlib.sha256(log).hexdigest()!=audit['drive_sha256']):
        raise ValueError('Track or drive differs from the audited run')
    turns = json.loads(track)['turns']
    if [turn['number'] for turn in turns] != list(range(1,15)):
        raise ValueError('Expected 14 RISE Short turn markers')
    markers = [turn['sApprox'] for turn in turns]
    motion_ms = audit['native_lap_ms']
    motion = []
    for line in log.splitlines():
        record = json.loads(line)
        info = record['info']
        if not info['native_out_lap']:
            clock = info['native_current_lap_ms']
            if info['native_lap_count'] > info['native_lap_count_at_reset']:
                clock += motion_ms
            motion.append((clock,info['track_s_m'],record['state']['speed_mps']*3.6))

    reference = json.loads((PROOF/'boards.json').read_bytes())['538']['semi_pro_full_dry']
    source,row = leader(538, True)
    if (any(source[k]!=reference[k] for k in ('lap_ms','sector_ms','conditions','recorded_utc'))
            or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',row['id'])):
        raise ValueError('The public leader differs from the saved reference')
    ghost = read('https://librecorsa.org/api/laps/'+row['id'])
    verify(row,args.app,ghost)
    data = ghost['data']
    board = [(round(t*1000),s,v) for t,s,v in zip(data[0::14],data[1::14],data[9::14])]
    board_ms = source['lap_ms']
    def spacing(points):
        steps = [b[0]-a[0] for a,b in zip(points,points[1:])]
        return [min(steps),max(steps)]
    results = list(intervals(crossings(motion,motion_ms,markers),crossings(board,board_ms,markers)))
    print(json.dumps(dict(
        motion_audit='race04-audit.json', checkpoint_sha256=audit['checkpoint_sha256'],
        board=source['source'], board_recorded_utc=source['recorded_utc'],
        lap_gap_ms=motion_ms-board_ms, motion_spacing_ms=spacing(motion), board_spacing_ms=spacing(board),
        method='Time and speed use linear interpolation in track distance at each approximate turn marker. '
               'The two timing lines use the official lap clocks. Start speed is the first timed sample. '
               'Finish speed is interpolated at the line.',
        sign='Motion minus board leader. Positive interval deltas mean the driver lost time since the previous marker.',
        limitations='Brackets use adjacent sample times at each end. They exclude other uncertainties. '
                    'A marker need not be a true apex. Intervals include the road between turns. '
                    'The traces cannot identify causes. Fuel load, setup and approach can differ.',
        markers=results),indent=2))


if __name__ == '__main__':
    main()
