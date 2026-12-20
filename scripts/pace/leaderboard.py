"""Read public LC26 boards and check the matching leader's recording without saving names or samples."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess
import sys


def read(url):
    return json.loads(subprocess.check_output(
        ['curl', '-fsS', '--max-time', '25', '--retry', '1', url]))


def board(physics, category=False, offset=0, limit=1):
    url = f'https://librecorsa.org/api/laps?track=rwanda_official_short&vehicle=lc26&physics={physics}&limit={limit}'
    if offset:
        url += f'&offset={offset}'
    if category:
        url += '&assists=semi_pro&realism=full&surface=dry'
    page = read(url)
    assert page['offset'] == offset and len(page['laps']) == limit
    for row in page['laps']:
        assert row['vehicle'] == 'lc26' and row['trackId'] == 'rwanda_official_short'
        conditions = row['conditions']
        assert conditions['physicsVersion'] == physics
        if category:
            assert (conditions['assists'], conditions['realism'], conditions['surface']) == ('semi_pro','full','dry')
    return url, page['total'], page['laps']


def leader(physics, category):
    url, total, rows = board(physics, category)
    row = rows[0]
    assert sum(row['sectorTimesMs']) == row['lapTimeMs']
    summary = dict(source=url, drivers=total, lap_ms=row['lapTimeMs'], sector_ms=row['sectorTimesMs'],
                   recorded_utc=datetime.fromtimestamp(row['recordedAt']/1000, timezone.utc).isoformat(),
                   conditions=row['conditions'])
    return summary, row


def verify(row, app, ghost=None):
    assert re.fullmatch(r'[A-Za-z0-9_-]{1,64}', row['id'])
    if ghost is None:
        ghost = read('https://librecorsa.org/api/laps/'+row['id'])
    assert all(ghost[k] == row[k] for k in ('trackId','vehicle','lapTimeMs','sectorTimesMs','recordedAt','conditions'))
    # Load the simulation checkout’s own board validator offline, without uploading anything.
    check = """const {checkLap}=require('./cloudflare/api/lap-check.ts');
    const r=checkLap(JSON.parse(require('fs').readFileSync(0,'utf8')));
    if (!r.ok) throw new Error(r.error);"""
    subprocess.run(['node','--import','tsx','-e',check], cwd=app, input=json.dumps(ghost), text=True, check=True)
    assert ghost['version']==1 and len(ghost['data'])%14 == 0
    data = ghost['data']
    t, s, v, gas, brake = (data[c::14] for c in (0, 1, 9, 10, 11))
    lap = (t[-1]-t[0])
    assert abs(lap - row['lapTimeMs']/1000) < 0.002
    assert all(0 < b-a < 0.25 for a,b in zip(t,t[1:]))
    def fraction(vals, threshold):
        return round(sum(b-a for a,b,x in zip(t,t[1:],vals) if x>=threshold)/lap,4)
    return dict(source_method='GET /api/laps/{id} using the revision 538 filtered leader returned by the public board',
                validator='cloudflare/api/lap-check.ts checkLap', app_commit=subprocess.check_output(
                    ['git','rev-parse','HEAD'],cwd=app,text=True).strip(),
                validator_passed=True, raw_samples_saved=False, samples=len(t), sample_duration_s=round(lap,3),
                speed_kmh=dict(first_sample=v[0], last_sample=v[-1], peak=max(v), minimum=min(v),
                               nominal_lap_average=round(5340/lap*3.6,2)),
                full_throttle_fraction_gte_095=fraction(gas,0.95), brake_fraction_gte_005=fraction(brake,0.05),
                input_fraction_method='Each sample is held until the next sample, with times from the public ghost.',
                fuel_disclosed=False)


def main(app):
    data = dict(read_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                venue='RISE Motordrome Short', distance_m=5340, car='LC26',
                comparison='Only V2 revision 538 matches the experiment. V3 revision 539 is context only.',
                caveat='A public board leader is a benchmark. The checks cannot prove human input or an optimal lap.')
    for physics in (538,539):
        data[str(physics)] = {}
        for category in (False,True):
            summary, row = leader(physics, category)
            data[str(physics)]['semi_pro_full_dry' if category else 'unfiltered'] = summary
            if category and physics==538:
                data['checked_leader'] = verify(row, app)
    n = data['538']['semi_pro_full_dry']['drivers']
    quantiles = []
    for percent in [10,25,50,75,90,95,99]:
        rank = math.ceil(percent*n/100)
        url, total, rows = board(538, True, rank-1)
        assert total == n
        quantiles.append(dict(percent_from_fast_end=percent,driver_rank=rank,lap_ms=rows[0]['lapTimeMs'],source=url))
    assert all(a['lap_ms'] <= b['lap_ms'] for a,b in zip(quantiles,quantiles[1:]))
    data['538']['semi_pro_full_dry']['milestones_nearest_rank'] = quantiles
    url, total, rows = board(538, True, (n-1)//2, 1 if n%2 else 2)
    assert total == n
    times = [row['lapTimeMs'] for row in rows]
    data['538']['semi_pro_full_dry']['median'] = dict(lap_ms=median(times), middle_times_ms=times, source=url)
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
