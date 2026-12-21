"""Check offline forecast provenance, horizon coverage and prior RISE results."""
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRIVES = {
    'baseline': 'evidence/limit/d/audit.json',
    'speed-adjusted': 'evidence/speed/higher-target/audit.json',
    'corner-exit': 'evidence/speed/corner-exit/audit.json',
    'sprint': 'evidence/speed/sprint/audit.json',
}
SOURCES = ('scripts/forecast8/run.py', 'scripts/distill/fit_probe.py',
           'scripts/distill/fit_world.py', 'scripts/limit/motion.py')


def read(path):
    return json.loads((ROOT/path).read_text())


def check(value, message):
    if not value:
        raise ValueError(message)


def verify(report):
    archives = read('evidence/pace/high-speed-data.json')['episodes']
    probe = read('evidence/distill/probe.json')
    head = read('evidence/limit/motion.json')
    check(report['world_sha256'] == head['world_sha256'] == probe['after']['checkpoint_sha256'],
          'Wrong Dreamer checkpoint')
    check(report['sources'] == {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                                for p in SOURCES}, 'Forecast implementation changed')
    check(report['fit_archives'] == head['training'] == [m['sha256'] for m in archives[1:]]
          and report['fit_windows'] == head['training_windows'] == 114, 'Wrong training split')
    check(report['seeds'] == probe['seeds'] == head['seeds'] and report['dt_ms'] == 40
          and report['observed'] == report['predicted'] == 32, 'Wrong forecast protocol')
    records = report['recordings']
    check(set(records) == {'motion01', *DRIVES}, 'Missing recording')
    seen = set(report['fit_archives'])
    for name, entry in records.items():
        if name == 'motion01':
            sha, n = archives[0]['sha256'], archives[0]['observations']
        else:
            episode = read(DRIVES[name])['episodes'][0]
            sha, n = episode['files_sha256']['trajectory.npz'], episode['actions']+1
        check(entry['sha256'] == sha and sha not in seen, 'Repeated or changed recording')
        seen.add(sha)
        check((entry['windows'], entry['discarded']) == divmod(n, 64), 'Missing windows')
        scores = entry['per_step_mae']
        check(set(scores) == {'repeat', 'native', 'motion', 'calibrated'}, 'Missing method')
        for method, values in scores.items():
            metrics = {'speed_kmh', 'yaw_rad_s'}
            if method in ('repeat', 'native'):
                metrics.add('rgb_255')
            check(set(values) == metrics, 'Missing metric')
            for curve in values.values():
                check(len(curve) == 32 and all(math.isfinite(x) and x >= 0 for x in curve),
                      'Invalid error curve')
        for metric in ('speed_kmh', 'yaw_rad_s'):
            check(scores['calibrated'][metric][0] == scores['motion'][metric][0],
                  'First forecast must be unchanged')
    # Reproduce the previously published Motion 01 error summaries.
    fields = {'speed_kmh': 'speed_mae_kmh', 'yaw_rad_s': 'yaw_rate_mae_rad_s',
              'rgb_255': 'rgb_mae_0_255'}
    for key, reference in [('repeat', probe['repeat_last']), ('native', probe['after']),
                           ('motion', head['heldout_motion']['augmented'])]:
        for metric, values in records['motion01']['per_step_mae'][key].items():
            target = fields[metric]
            points = [(statistics.mean(values), reference['mean'][target])]
            points.extend((values[int(i)-1], row[target]) for i, row in reference['steps'].items())
            check(all(abs(a-b) < 0.001 for a, b in points), f'Prior result mismatch for {key} {metric}')


def verify_response(report, prior):
    for key, path in [('implementation', 'scripts/forecast8/response.py'),
                      ('physics', 'scripts/pace/physics.ts'),
                      ('replay', 'scripts/forecast8/branch.ts')]:
        check(report[key+'_sha256'] == hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),
              f'{key} source changed')
    for key in ('fit_archives', 'seeds', 'world_sha256'):
        check(report[key] == prior[key], 'Changed training or forecast inputs')
    extra = {'balanced': 'a', 'late-brake': 'b', 'attack': 'c'}
    records = report['recordings']
    check(set(records) == {'motion01', 'speed-adjusted', *extra}, 'Follow-up split changed')
    for name, entry in records.items():
        if name in extra:
            proof = read(f'evidence/limit/{extra[name]}/audit.json')['episodes'][0]
            check(entry['sha256'] == proof['files_sha256']['trajectory.npz'] and
                  entry['windows'] == (proof['actions']+1)//64, 'Mismatch in extra recording')
        else:
            reference = prior['recordings'][name]
            check(entry['sha256'] == reference['sha256'] and entry['windows'] == reference['windows']
                  and entry['per_step_mae']['motion'] == reference['per_step_mae']['motion'],
                  'Prior motion errors must reproduce')
        check(set(entry['per_step_mae']) == {'motion', 'response'}, 'Wrong follow-up methods')
        for scores in entry['per_step_mae'].values():
            check(set(scores) == {'speed_kmh', 'yaw_rad_s'} and
                  all(len(c) == 32 and all(math.isfinite(v) and v >= 0 for v in c)
                      for c in scores.values()), 'Invalid follow-up metric')

    branches = report['branches']
    proof = read(DRIVES['speed-adjusted'])['episodes'][0]
    check(branches['states_sha256'] == proof['files_sha256']['states.json'] and
          0 <= branches['max_speed_error_mps'] < 1e-5 and
          0 <= branches['max_yaw_error_rad_s'] < 1e-5, 'Physics replay failed')
    effects = branches['speed_effects_kmh']
    check([(x['origin'], x['offset']) for x in effects] ==
          [(i, v) for i in (282, 1150, 1200, 2250) for v in (-.35, .35)], 'Missing pulse')
    errors = branches['effect_mae_kmh_rad_s']
    check(set(errors) == {'native', 'motion', 'response', 'unchanged'}, 'Missing comparison')
    for key, curve in errors.items():
        check(len(curve) == 32 and all(len(pair) == 2 and all(math.isfinite(n) and n >= 0
              for n in pair) for pair in curve), 'Invalid effect errors')
        for h in (8, 32):
            pairs = [row[str(h)] for row in effects]
            # Mean error before averaging the three forecasts cannot be smaller
            # than the error of the average forecast (allow output rounding).
            lower = statistics.mean(abs(p[key]-p['physics']) for p in pairs)
            check(lower <= curve[h-1][0]+2e-6, 'Effect inconsistent with branch rows')
            if key == 'unchanged':
                check(all(p[key] == 0 for p in pairs) and abs(lower-curve[h-1][0]) < 1e-6,
                      'Zero-effect baseline mismatch')


if __name__ == '__main__':
    data = read('evidence/forecast8/results.json')
    verify(data)
    follow = read('evidence/forecast8/response.json')
    verify_response(follow, data)
    print('Verified sources, splits, 32 horizons and previous Motion 01 measurements.')
    for name, entry in data['recordings'].items():
        print(name, entry['windows'], 'windows, mean speed error (km/h)',
              {k: round(statistics.mean(v['speed_kmh']), 2) for k, v in entry['per_step_mae'].items()})

    print('Verified five follow-up comparisons and eight paired pedal changes.')
    for method, curve in follow['branches']['effect_mae_kmh_rad_s'].items():
        print(method, 'speed effect MAE (km/h)', round(statistics.mean(v[0] for v in curve), 3))
