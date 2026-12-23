"""Link the replay metadata and poster to the first divergent fit-367 finish."""
from scripts.robust10.verify import HERE, PLAN, REPORT, ROOT, check, digest, read


def verify():
    film = read(HERE / 'film.json')
    plan = read(PLAN)
    rows = {(r['case'], r['arm']): r for r in read(REPORT)['attempts'] if r['fit_seed'] == 367}
    first = next(c for c in range(1, 11) if rows[c, 'memory']['native_valid_lap']
                 != rows[c, 'fallback']['native_valid_lap'])
    check(film['fit_seed'] == 367 and first == film['case'], 'Wrong example')
    check(film['event'] in plan['cases'][first]['events']
          and film['game_commit'] == plan['game_commit'] and film['plan_sha256'] == digest(PLAN)
          and film['control_hz'] == plan['control_hz'], 'Replay identity')
    check(film['poster_sha256'] == digest(ROOT / 'docs/media/camera-faults.png'), 'Wrong poster')
    start, end = film['start'], film['end']
    event = film['event']
    check(start <= event['start'] <= start + film['poster_frame'] < event['start'] + event['steps']
          <= end, 'Event timing')
    check([p['arm'] for p in film['panes']] == ['original', 'fallback', 'memory'], 'Replay panes')
    for pane in film['panes']:
        r = rows[first, pane['arm']]
        check(all(pane[key] == r[key] for key in ('trace_sha256', 'actions', 'termination_reason')),
              'Unmatched replay')
        check(pane['start'] == start and pane['end'] == min(end, r['actions'] + 1)
              and pane['frames'] == pane['end'] - start, 'Wrong replay length')
        check(all(0 <= v < .00001 for v in pane['max'].values()), 'Game state diverged')
    media = film['film']
    check(end - start == media['frames'] == media['duration_s'] * film['control_hz']
          and film['checked_panes'] == 3 * media['frames'], 'Frame count')
    check(film['sound'] == 'fallback' and rows[first, 'fallback']['actions'] >= end
          and media['channels'] == 2 and media['audio_hz'] == 48000 and media['mono_rms_db'] > -60,
          'Sound source or encoding')
    print(f"Replay matches case {first}, fit 367 and {film['checked_panes']} pane checks.")


if __name__ == '__main__':
    verify()
