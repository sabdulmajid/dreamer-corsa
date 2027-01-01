"""Compare predicted effects of control changes with independent simulator branches."""

from collections import Counter
from math import isfinite
from numbers import Real
from statistics import fmean

from .api import Forecast
from .dataset import SHIFTS, STEPS


def _read(series, name):
    values = tuple(series)
    if len(values) != STEPS or any(isinstance(v, bool) or not isinstance(v, Real)
                                   or not isfinite(v) for v in values):
        raise ValueError(f"Expected {STEPS} finite numbers for {name}")
    return tuple(map(float, values))  # detach any reusable output buffers


def _predict(model, observations, commands, seed):
    model.reset(seed)
    for observation in observations:
        model.observe(observation)
    result = model.predict(commands)
    if not isinstance(result, Forecast):
        raise TypeError("predict(commands) must return bench.Forecast")
    return Forecast(_read(result.speed_mps, "speed_mps"), _read(result.yaw_rad_s, "yaw_rad_s"))


def _error(predicted, actual, baseline=None, reference=None):
    """Absolute error of a forecast or of its difference from the unchanged branch."""
    n = len(actual.speed_mps)

    def channel(key, factor):
        p, a = getattr(predicted, key), getattr(actual, key)
        p0 = getattr(baseline, key) if baseline else (0.0,) * n
        a0 = getattr(reference, key) if reference else (0.0,) * n
        values = [abs((p[i] - p0[i]) - (a[i] - a0[i])) * factor for i in range(n)]
        if not all(map(isfinite, values)):
            raise ValueError("Numeric overflow in forecast error")
        return fmean(values)

    return dict(speed_mae_kmh=channel("speed_mps", 3.6), yaw_mae_rad_s=channel("yaw_rad_s", 1.0))


def evaluate(model, cases, seed=0):
    """Score each valid prefix, then weight each active intervention equally per group."""
    groups = {"reference": [], "pedal": [], "steering": []}
    details = []
    for case in cases:
        # Replay history independently for each proposal. No cloneable state API required.
        forecasts = [_predict(model, case.observations, commands, seed) for commands in case.commands]
        for i, name in enumerate(SHIFTS):
            group = "reference" if i == 0 else "pedal" if i in (1, 2) else "steering"
            axis = 1 if group == "pedal" else 0
            change = fmean(abs(a[axis] - b[axis]) for a, b in
                           zip(case.commands[i][:8], case.commands[0][:8]))
            active = i == 0 or change >= (0.10 if group == "pedal" else 0.05)
            steps = len(case.labels[i].speed_mps)
            row = dict(origin=case.origin, branch=name, active=active, valid_steps=steps,
                       failure=case.failures[i], mean_abs_command_change=change,
                       predicted_speed_mps=forecasts[i].speed_mps,
                       predicted_yaw_rad_s=forecasts[i].yaw_rad_s)
            if steps and active:
                pair = (forecasts[0], case.labels[0]) if i else ()
                row.update(_error(forecasts[i], case.labels[i], *pair))
            groups[group].append(row)
            details.append(row)

    summary = {}
    for key, rows in groups.items():
        scored = [r for r in rows if "speed_mae_kmh" in r]
        if not scored:
            raise ValueError(f"No scorable {key} cases")
        failures = Counter(r["failure"] for r in rows if r["failure"])
        summary[key] = dict(
            total=len(rows), scored=len(scored), inactive=sum(not r["active"] for r in rows),
            failures=dict(failures), scored_steps=sum(r["valid_steps"] for r in scored),
            speed_mae_kmh=round(fmean(r["speed_mae_kmh"] for r in scored), 8),
            yaw_mae_rad_s=round(fmean(r["yaw_mae_rad_s"] for r in scored), 8))
    return {"seed": seed, "summary": summary, "branches": details}
