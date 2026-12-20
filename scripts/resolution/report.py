"""Summarize released RISE camera results. No local data, model or GPU needed."""
import json
from pathlib import Path
from statistics import mean

REPORT = Path(__file__).resolve().parents[2]/'evidence/resolution/measurements.json'


def rows(data, section):
    if section not in ('known', 'hidden') or data['smoke']:
        raise ValueError('Select a reported section of the full study')
    drivers = [f'{name}_{section}' for name in data['test']]
    metrics = ['bearing_mae_deg', 'pace_mae_kmh', 'bend_sign_accuracy']
    for width in (32, 64, 96, 128):
        fits = [r for r in data['results'] if r['width'] == width]
        if sorted(r['seed'] for r in fits) != sorted(data['seeds']):
            raise ValueError('Missing or duplicated fit')
        stats = [mean(r['scores'][d][key] for r in fits for d in drivers) for key in metrics]
        yield (width, *stats, mean(r['camera_ms'] for r in fits), mean(r['step_ms'] for r in fits))


if __name__ == '__main__':
    data = json.loads(REPORT.read_bytes())
    for section in ('known', 'hidden'):
        print(section, 'sections, equal weight per test driver and seed')
        print('Pixels   Bearing °   Pace km/h   Bend %   Camera ms   Update ms')
        for width, bearing, pace, accuracy, forward, update in rows(data, section):
            print(f'{width:6} {bearing:11.2f} {pace:11.2f} {accuracy:8.1%} {forward:11.3f} {update:11.2f}')
