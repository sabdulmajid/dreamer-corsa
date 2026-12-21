# Can the local LC26 driver keep up with the game?

The Apple M2 CPU usually chose a command in a few milliseconds. Getting the next image took longer. **49.0% of complete steps exceeded 40 ms** across five headless runs on RISE Short. LibreCorsa waits for each command. A slow step extends the wait without advancing the car an extra step.

[Public driver](../../scripts/driver/run.py) · [Weights and integrity checks](../../scripts/driver/export_report.md) · [Measurements](measurements.json) · [Filmed WATcloud comparison](../speed8/README.md)

## Where the time went

The driver requests steering and a signed pedal value 25 times per simulated second. Each request covers 20 physics updates, or 40 ms of game time. The [game interface](../../python/corsa_env/game.py) checks that the teacher and teacher suggestions stay disabled.

| Wall time on this machine | Median | 95th percentile | Steps over 40 ms |
| --- | ---: | ---: | ---: |
| Model decision only | 2.665 ms | 7.257 ms | 22 of 14,115 |
| Decision through next image | 39.770 ms | 64.962 ms | 6,919 of 14,115 |

The second row includes the first. It also includes the game step, rendering and transfer of the next observation. It excludes writing the log. The 95th percentile means that 95% of measurements were at or below that duration. We excluded the first decision and step in each run. The first decision took 408–593 ms, including startup work.

## What the game reported

These five **unfilmed diagnostics** test the public weights and local driver. They carry no ranking. We retained control logs and summaries. We cannot independently certify these times or replay every observation. The [GPU study](../speed8/README.md) has separate source, trace and replay checks.

| Camera speed setting | Seed | Game clock (s) | Commands | Peak including approach (km/h) | Median step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.04 | 1 | 107.284 | 2,835 | 291.83 | 34.371 |
| 1.04 | 2 | 107.192 | 2,833 | 292.14 | 42.785 |
| 1.04 | 3 | 107.550 | 2,842 | 291.99 | 39.686 |
| 1.08 | 1 | 106.304 | 2,811 | 294.44 | 50.073 |
| 1.12 | 1 | 105.806 | 2,799 | 294.50 | 36.629 |

The seed sets the initial random sequence. Changing it at 1.04 gave a 0.358 s spread on the same training circuit. The other two settings each have one observation here. Policy computation used the CPU. The browser rendered the original LC26 and circuit with Metal on the M2. WATcloud used an RTX 3090. Device, rendering and load differences can affect decisions or wall time. These runs cannot isolate a speed setting’s effect.

The LC26 started at 5 m/s before the line. The game clock excludes the approach. The peak column includes it. The logs lack the exact crossing times. At most 6.154 s elapsed before the first crossing in these runs. The highest logged speed in any possible approach window was below 233.53 km/h. This bounds the 25 Hz samples only. The [measurements](measurements.json) give the bound for each run.

## Check a fresh run

After [setup](../../README.md), run these commands from the project root. Use `adjusted` for 1.04, `gain-1.08` for 1.08 or `gain-1.12` for 1.12. The check reads the latest saved local result. It validates command counts, bounds and latency statistics. It cannot verify a lap from these files alone.

```sh
make evaluate DRIVER_ARGS="--driver adjusted --seed 1"
python3 - <<'PY'
import json, statistics
from pathlib import Path

path = max(Path('runs').glob('lc26-*/result.json'))
result = json.loads(path.read_text())
rows = list(map(json.loads, path.with_name('controls.jsonl').read_text().splitlines()))
assert len(rows) == result['actions'] and len(rows) * 20 == result['ticks']
for i, row in enumerate(rows):
    assert row['step'] == i and 0 < row['policy_ms'] <= row['loop_ms']
    assert -1 <= row['steer'] <= 1 and -1 <= row['pedal'] <= 1
for key, field in [('policy_ms', 'policy'), ('loop_ms', 'policy_to_next_observation')]:
    values = [row[key] for row in rows[1:]]
    p95 = statistics.quantiles(values, n=100, method='inclusive')[94]
    assert result[field] == dict(samples=len(values), median_ms=round(statistics.median(values), 3),
                                 p95_ms=round(p95, 3), over_40_ms=sum(x > 40 for x in values))
print(path, result['driver'], result['seed'], result['policy_to_next_observation'])
PY
```
