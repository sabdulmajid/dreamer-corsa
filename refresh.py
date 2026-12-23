"""Build the study from verified local artifacts, without a network or ML runtime.

    python3.11 refresh.py ../dreamer-corsa [--film PATH_TO_MOVIE_DIRECTORY]
    python3.11 export.py my-viewer.html
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

SITE = Path(__file__).resolve().parent
DRIVERS = ('memory', 'fallback', 'robust', 'original')
SLOT = re.compile(r'(<script id="race-data" type="application/json">).*?(</script>)', re.DOTALL)


def compact(plan, report):
    """Keep each matched start together, including failed runs and the no-fault controls."""
    config = {p['case']: p['events'] for p in plan['cases']}
    if (set(config) != set(range(11)) or set(plan['arms']) != set(DRIVERS)
            or plan['control_hz'] != 25 or plan['fit_seeds'] != [367, 368, 369]):
        raise ValueError('Expected the v1.0 protocol')
    attempts = report['attempts']
    runs = {(r['case'], r['fit_seed'], r['arm']): r for r in attempts}
    if len(runs) != len(attempts) or len(runs) != 132:
        raise ValueError('Expected 132 distinct attempts')
    schedules = []
    for case, events in sorted(config.items()):
        ms = 40 * events[0]['steps'] if events else 0
        if ms != (40 * 2 ** ((case + 1) // 2) if case else 0):
            raise ValueError('Unexpected interruption length')
        groups = []
        for seed in plan['fit_seeds']:
            outcomes = []
            for name in DRIVERS:
                item = runs[case, seed, name]
                time = item['native_lap_ms']
                if item['native_valid_lap'] != (time is not None):
                    raise ValueError('Unexpected lap time for outcome')
                outcomes.append([time, item['timed_pct'], item['termination_reason'], len(item['events']),
                                 item['off_track_s']])
            groups.append(dict(seed=seed, outcomes=outcomes))
        schedules.append(dict(case=case, ms=ms, groups=groups,
                              events=[[e['kind'], 40 * e['start']] for e in events]))
    return schedules


def movie(directory, report, plan, meta):
    """Link the footage to its matched results and check both media files."""
    case, seed = meta['case'], meta['fit_seed']
    runs = {r['arm']: r for r in report['attempts']
            if (r['case'], r['fit_seed']) == (case, seed)}
    schedule = next(c for c in plan['cases'] if c['case'] == case)
    if meta['event'] not in schedule['events'] or not runs:
        raise ValueError('Unknown camera fault or training seed')
    if len(meta['panes']) != 3 or {p['arm'] for p in meta['panes']} not in (
            {'memory', 'fallback', 'original'}, {'memory', 'fallback', 'robust'}):
        raise ValueError('Expected the three comparison panels')
    for pane in meta['panes']:
        run = runs[pane['arm']]
        if meta['plan_sha256'] != run['plan_sha256'] or pane['trace_sha256'] != run['trace_sha256']:
            raise ValueError('Footage does not match the verified trials')
    source = directory / 'poster.png'
    poster = (source if source.is_file() else SITE / 'media/camera-faults.png').read_bytes()
    if hashlib.sha256(poster).hexdigest() != meta['poster_sha256']:
        raise ValueError('Wrong video poster')
    with (directory / 'camera-faults.mp4').open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != meta['film']['sha256']:
            raise ValueError('Wrong video')
    sound = meta['sound']
    if sound not in ('memory', 'fallback') or sound != meta['film']['replay']['lane']:
        raise ValueError('Unknown audio source')
    return dict(poster='media/camera-faults.png', case=case, seed=seed, sound=sound,
                kind=meta['event']['kind']), poster


def refresh(repo, film):
    folder = repo / 'evidence/robust10'
    source = folder / 'results.json'
    initial = source.read_bytes()
    subprocess.run([sys.executable, '-B', 'scripts/robust10/verify.py'], check=True, cwd=repo)
    if initial != source.read_bytes():
        raise ValueError('Report changed during audit')
    plan = json.loads((folder / 'plan.json').read_bytes())
    report = json.loads(initial)
    clip = poster = None
    if film:
        clip, poster = movie(film, report, plan, json.loads((folder / 'film.json').read_bytes()))
    data = dict(sha256=hashlib.sha256(initial).hexdigest(), film=clip, schedules=compact(plan, report))
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    page = SITE / 'index.html'
    html = page.read_text(encoding='utf-8')
    html, count = SLOT.subn(lambda match: match[1] + payload + match[2], html)
    if count != 1:
        raise ValueError('Missing or duplicate data element')
    for key in ('memory', 'fallback'):
        score = report['scores']['by_arm'][key]['faults']
        label = f"{score['valid']} / {score['attempts']}"
        html, count = re.subn(f'<dd id="{key}-laps">.*?</dd>', f'<dd id="{key}-laps">{label}</dd>', html)
        if count != 1:
            raise ValueError(f'Missing or duplicate count for {key}')
    if clip:
        (SITE / clip['poster']).write_bytes(poster)
    page.write_text(html, encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('repo', type=Path, help='Path to the main project checkout')
    p.add_argument('--film', type=Path, help='Directory with camera-faults.mp4 and optional poster.png')
    args = p.parse_args()
    refresh(args.repo, args.film)
