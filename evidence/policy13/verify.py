"""Check published summaries. Checking raw physics and commands needs the local logs."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    d = json.loads((HERE/'results.json').read_bytes())
    rise, ref, fit = d['rise'], d['reference'], d['fit']
    selection = json.loads((HERE/'selection.json').read_bytes())
    for path, digest in d['source'].items():
        check(sha(ROOT/path) == digest, path)
    for name, digest in fit['code'].items():
        check(digest == d['source']['scripts/policy13/'+name], name)
    check(fit['updates'] == 3600 and fit['batch'] == 256 and not fit['pilot'], 'Training')
    labels = d['labels']
    check(fit['rows'] == labels['training_rows'] == labels['direct_rows'] + labels['relabelled_rows'] == 52680
          and labels['source_sha256'] == fit['code']['targets.py'], 'Training labels')
    check(sha(HERE/'rise.md') == rise['protocol'] == selection['protocol_sha256'], 'Plan')
    check(sha(HERE/'selection.json') == rise['selection'] == d['pulse']['selection_sha256'], 'Selection')
    actor = fit['actor_sha256']
    check(actor == rise['actor'] == selection['actor_sha256'] == d['recorded_probe']['actor_sha256']
          and rise['mix'] == selection['mix'] == .4, 'Checkpoint')
    check(ref['native_valid_lap'] and ref['native_lap_ms'] == sum(ref['sector_ms']) == 105642, 'Reference')
    seen = set()

    def trial(r, kind, weight):
        check(r['weights_sha256'] == ref['weights_sha256'] == fit['base_sha256']
              and r['game_commit'] == ref['game_commit'] and r['environment_seed'] == 1, 'Game or base weights')
        check(r['trace_sha256'] not in seen and len(r['inputs_sha256']) == 64, 'Repeated or missing trial')
        seen.add(r['trace_sha256'])
        check(r['current_fidelity_verified'] and r['native_ticks'] == 20*r['actions']
              and abs(r['simulation_seconds'] - r['actions']/25) < 1e-6, 'Clock')
        check(r.get('reproduced_actions', r.get('replayed_actions')) == r['actions'], 'Replay')
        check(r.get('mix') == weight and r.get('model_sha256', r.get('actor_sha256')) ==
              (actor if weight else None), 'Policy')
        if kind != 'road':
            check(r['track_sha256'] == ref['track_sha256'], 'RISE Short')
        if r['native_valid_lap']:
            check(r['termination_reason'] == 'lap_complete' and r['native_lap_ms'] > 0 and
                  r['first_failure_tick'] is None and r['contact_s'] == r['off_track_s'] == 0, 'Invalid lap')
            if kind == 'rise':
                check(sum(r['sector_ms']) == r['native_lap_ms'], 'Sectors')
        else:
            check(r['native_lap_ms'] is None and r['termination_reason'] != 'lap_complete', 'Time on failure')
        if weight or kind == 'road':
            gate = r['gate' if kind == 'pulse' else 'guidance']
            branch = 'edge_frames' if kind == 'road' else 'camera_frames'
            check(gate[branch] == r['actions'] == gate['edge_frames'] + gate['camera_frames']
                  and gate['switches'] == 0, 'Guidance counts')

    dev = [r for r in rise['trials'] if r['stage'] == 'development']
    check(len(rise['trials']) == 8 and len(dev) == 2 and
          {a['trace_sha256'] for a in selection['development']} == {a['trace_sha256'] for a in dev}, 'Development')
    for r in dev:
        trial(r, 'rise', r['mix'])
        check(r['policy_seed'] == 9 and r['native_valid_lap'] == (r['mix'] == .4)
              == (selection['selected_trace'] == r['trace_sha256']), 'Selection rule')
    scored = {(r['policy_seed'], r['actor']): r for r in rise['trials'] if r['stage'] == 'evaluation'}
    check([p['seed'] for p in rise['pairs']] == [11, 12, 13], 'Scored starts')
    times = []
    for pair in rise['pairs']:
        seed = pair['seed']
        a, b = scored[seed, 'original'], scored[seed, 'recovery']
        trial(a, 'rise', None)
        trial(b, 'rise', .4)
        check(a['renderer'] == b['renderer'] and pair['initial_state_equal']
              and pair['initial_pixels_different'] == 0, 'Matched start')
        x, y = a['native_lap_ms'], b['native_lap_ms']
        check(pair['original_ms'] == x and pair['recovery_ms'] == y and b['native_valid_lap']
              and pair['beats_target'] and y < ref['native_lap_ms'], 'Finish')
        check(pair['gain_ms'] == (x-y if x else None) == (4190 if seed == 12 else None), 'Paired gain')
        times.append(y)
    check(times == [102184, 102440, 102362], 'RISE times')
    print(f'RISE Short: 3/3 under 105642 ms, median {median(times)} ms')

    pulse = d['pulse']
    check(sha(HERE/'pulse.md') == pulse['protocol_sha256'] and pulse['same_initial_state'], 'Pulse plan')
    for arm, mix in [('original', None), ('candidate', .4)]:
        r = pulse[arm]
        trial(r, 'pulse', mix)
        check(r['policy_seed'] == 10 and r['actions'] == 360 and r['pulse_start'] == 166
              and r['pulse'] == -.09 and r['pulse_decisions'] == 4 and r['clean_to_limit']
              and r['status'] == 'recovered' and r['settled'] and r['peak_change_m'] >= .5
              and r['inside_at_start'] and r['outside_after_pulse_start'], 'Disturbance test')

    reservation = d['reservation']
    check(sha(HERE/'roads.md') == reservation['protocol_sha256'] and len(d['transfer']) == 2, 'Road plan')
    tests = {x['seed']: x for x in reservation['records'] if x['split'] == 'test'}
    for pair, seed, delay in zip(d['transfer'], (130269, 130279), (542, 480), strict=True):
        a, b = pair['original'], pair['candidate']
        trial(a, 'road', None)
        trial(b, 'road', .4)
        check(pair['initial_state_matched'] and pair['initial_image_equal'] and
              pair['candidate_minus_original_ms'] == b['native_lap_ms'] - a['native_lap_ms'] == delay, 'Road pair')
        for r in (a, b):
            check(r['native_valid_lap'] and r['policy_seed'] == 1 and r['layout_seed'] == seed and
                  r['parent'] == tests[seed]['parent_id'] and r['parent'] not in d['history']['historical_parents']
                  and r['track_id'] == tests[seed]['track_id'] and r['track_id'] not in d['history']['historical_tracks']
                  and r['manifest_sha256'] == tests[seed]['manifest_sha256'], 'Test layout')
            for path, digest in r['source_sha256'].items():
                check(sha(ROOT/path) == digest, path)
    print('Both drivers recovered from the pulse and finished both reserved roads.')
    film = d['film']
    check(all(film[k] == scored[11, 'recovery'][k] for k in
              ('trace_sha256', 'inputs_sha256', 'model_sha256', 'mix', 'sector_ms', 'native_lap_ms'))
          and film['reference_sha256'] == ref['trace_sha256'] and film['native_lap_ms'] == min(times)
          and film['frames'] == film['decoded_decision_frames'] + 51
          and film['decoded_decision_frames'] == film['reproduced_actions'] == scored[11, 'recovery']['actions']
          and film['duration_s'] == film['audio']['duration_s'] == film['frames']/25, 'Recording')
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        check(sha(path/'actor.npz') == actor and sha(path/film['file']) == film['sha256'], 'Downloaded files')


if __name__ == '__main__':
    verify()
