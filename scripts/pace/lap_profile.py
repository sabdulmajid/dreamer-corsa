"""Compare LC26 timing, speed and driver inputs using only the timed RISE Short lap.

Run 'python3 lap_profile.py path/to/librecorsa states.json' for a local agent.
Run 'python3 lap_profile.py path/to/librecorsa --board' for the public V2 leader.
No personal names, per-frame samples, track files or coordinates go into the output.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def summarize(t, s, speed, pedal, lap_ms, sector_ms, turns):
    if sum(sector_ms) != lap_ms or not all(x>0 for x in sector_ms):
        raise ValueError('Incomplete lap or timing mismatch')
    # Either line crossing may fall between two 40 ms sampling instants.
    if abs(t[0]) > 0.041 or abs(t[-1]-lap_ms/1000) > 0.041:
        raise ValueError('Lap samples do not cover the recorded duration')
    if max(s) < 5330 or s[0] > 10 or s[-1] > 10:
        raise ValueError('The timed lap must start and end near the line')
    if not all(x < y for x,y in zip(t,t[1:])):
        raise ValueError('Sample times must increase')
    def portion(sign, threshold):
        return round(100 * sum(dt for dt,gas,brake in pedal if (brake if sign<0 else gas) >= threshold)
                     / sum(dt for dt,gas,brake in pedal), 2)
    near = []
    for turn in turns:
        j = min(range(len(s)), key=lambda i: abs(s[i]-turn['sApprox']))
        if abs(s[j]-turn['sApprox']) > 10:
            raise ValueError('Missing turn sample')
        near.append(round(speed[j],1))
    return dict(lap_ms=lap_ms, sector_ms=sector_ms, nominal_average_kmh=round(5340*3600/lap_ms,2),
                first_timed_sample_kmh=round(speed[0],1), maximum_sample_kmh=round(max(speed),1),
                minimum_sample_kmh=round(min(speed),1), throttle_at_least_95pct_time_share_pct=portion(1,.95),
                braking_at_least_5pct_time_share_pct=portion(-1,.05),
                speed_kmh_nearest_turn_markers_1_to_14=near)


def local(path, turns):
    payload = path.read_bytes()
    rows = ([json.loads(line) for line in payload.splitlines()]
            if path.suffix == '.jsonl' else json.loads(payload))
    last = rows[-1]['info']
    summary = last['native_lap_summary']
    if (last['vehicle']!='lc26' or last['track_id']!='rwanda_official_short'
            or last['track_length_m']!=5340 or not last['lap_valid'] or last['termination_reason']!='lap_complete'
            or not summary['valid'] or summary['autopilot'] or last['off_track_time_s']
            or last['wall_contact_time_s'] or last['native_lap_count'] != last['native_lap_count_at_reset']+1):
        raise ValueError('Expected one clean LC26 RISE Short lap')
    finish = last['native_physics_time_ms']-last['native_current_lap_ms']
    start = finish-summary['lapTimeMs']
    timed = [r for r in rows if start <= r['info']['native_physics_time_ms'] <= finish]
    t = [(r['info']['native_physics_time_ms']-start)/1000 for r in timed]
    s = [r['info']['track_s_m'] for r in timed]
    speed = [r['state']['speed_mps']*3.6 for r in timed]
    # The frame immediately before the second line crossing is still at the end of the road.
    # Treat that frame as part of the loop for the closing distance check.
    if s[-1] > 5330:
        s[-1] -= 5340
    pedal = []
    for row in rows:
        for cmd in row['info']['applied_controls_per_tick']:
            if start < cmd['tick']*2 <= finish:
                if cmd['tick']*2 != start+2*(len(pedal)+1):
                    raise ValueError('Unexpected physics tick')
                pedal.append((.002,cmd['throttle'],cmd['brake']))
    if len(pedal)*2 != summary['lapTimeMs']:
        raise ValueError('Missing tick')
    return dict(source_sha256=sha256(payload).hexdigest(), source='Timed lap only. Speed sampled at 25 Hz. Applied inputs at 500 Hz.',
                **summarize(t,s,speed,pedal,summary['lapTimeMs'],summary['sectorTimesMs'],turns))


def public(app, turns):
    from leaderboard import leader, read, verify
    info, row = leader(538, True)
    assert re.fullmatch(r'[A-Za-z0-9_-]{1,64}',row['id'])
    raw = read('https://librecorsa.org/api/laps/'+row['id'])
    verify(row, app, raw)
    values = raw['data']
    t,s,speed,gas,brake = (values[k::14] for k in (0,1,9,10,11))
    pedal = [(b-a,g,r) for a,b,g,r in zip(t,t[1:],gas,brake)]
    return dict(source=info['source'], recorded_utc=info['recorded_utc'],
                method='The public V2 leader recording. Time shares hold each input until the next sample.',
                **summarize(t,s,speed,pedal,raw['lapTimeMs'],raw['sectorTimesMs'],turns))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('app', type=Path)
    args.add_argument('states', type=Path, nargs='?')
    args.add_argument('--board', action='store_true')
    cfg = args.parse_args()
    if bool(cfg.states) == cfg.board:
        args.error('Choose states.json, drive.jsonl or --board')
    track = cfg.app / 'public/tracks/rwanda_official_short/track_data.json'
    if sha256(track.read_bytes()).hexdigest() != '3ca057f78bc6d5e0f217873cc8fa38e4809f932cc318c12097e7612571b9b79a':
        raise ValueError('Expected original RISE Short geometry')
    turns = json.loads(track.read_bytes())['turns']
    output = public(cfg.app, turns) if cfg.board else local(cfg.states, turns)
    print(json.dumps(output,indent=2))
