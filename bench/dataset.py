"""Offline camera contexts, candidate commands and separate evaluator targets."""

from dataclasses import dataclass
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
from struct import pack, unpack

from .api import Command, Forecast, Observation

SAMPLE = Path(__file__).with_name("sample")
STEPS = 32
FRAME_BYTES = 64 * 64 * 3
ORIGINS = (92, 192, 292, 412, 452, 572, 632, 692)
SHIFTS = {"reference": (0, 0), "brake": (0, -0.35), "throttle": (0, 0.35),
          "left": (-0.10, 0), "right": (0.10, 0)}


@dataclass(frozen=True, slots=True)
class Case:
    origin: int
    observations: tuple[Observation, ...]
    commands: tuple[tuple[Command, ...], ...]
    labels: tuple[Forecast, ...]
    failures: tuple[str | None, ...]


def _f32(x):
    return unpack("f", pack("f", x))[0]


def _pairs(values, count, *, control=False):
    if len(values) != count or any(len(pair) != 2 or any(
        type(v) not in (int, float) or not math.isfinite(v) or (control and abs(v) > 1)
        for v in pair) for pair in values):
        raise ValueError("Invalid sample length or reading")
    return tuple(map(tuple, values))


def _case(obj, rgb):
    motion = _pairs(obj["history"], STEPS)
    actions = (None,) + _pairs(obj["previous"], STEPS - 1, control=True)
    observations = tuple(Observation(rgb[i*FRAME_BYTES:(i+1)*FRAME_BYTES], _f32(v), _f32(r), actions[i])
                         for i, (v, r) in enumerate(motion))
    branches = obj["branches"]
    if [b["name"] for b in branches] != list(SHIFTS):
        raise ValueError("Missing or reordered branch")
    commands, labels, failures = [], [], []
    for b in branches:
        name, failure = b["name"], b["failure"]
        actions = _pairs(b["commands"], STEPS, control=True)
        if commands:
            shift = SHIFTS[name]
            expected = tuple(tuple(_f32(max(-1, min(1, x + delta))) for x, delta in zip(pair, shift))
                             for pair in commands[0][:8]) + commands[0][8:]
            if actions != expected:
                raise ValueError("Branch differs from declared command pulse")
        count = STEPS
        if failure is not None:
            if (name == "reference" or failure["reason"] not in ("offtrack", "contact", "invalid_progress")
                    or type(failure["step"]) is not int or not 1 <= failure["step"] <= STEPS):
                raise ValueError("Invalid failure record")
            count = failure["step"] - 1
        readings = _pairs(b["motion"], count)
        commands.append(actions)
        labels.append(Forecast(tuple(v for v, _ in readings), tuple(r for _, r in readings)))
        failures.append(failure["reason"] if failure else None)
    return Case(obj["origin"], observations, tuple(commands), tuple(labels), tuple(failures))


def load_cases(folder: Path = SAMPLE) -> tuple[Case, ...]:
    """Load a v1 sample. No Node, GPU, simulator, network or ML package required."""
    folder = Path(folder)
    hashes = json.loads((folder / "hashes.json").read_bytes())

    def checked(name):
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"Sample checksum mismatch for {name}")
        return data

    d = json.loads(checked("cases.json"))
    rgb = gzip.decompress(checked("contexts.rgb.gz"))
    size = STEPS * FRAME_BYTES
    if (d["version"] != 1 or d["action_hz"] != 25 or d["physics_hz"] != 500
            or d["track"] != "rwanda_official_short" or d["vehicle"] != "lc26"
            or d["camera"] != "tv_pod" or d["seed"] != 0
            or not 0 <= d["max_speed_error_mps"] <= 1e-5 or not 0 <= d["max_yaw_error_rad_s"] <= 1e-5
            or tuple(c["origin"] for c in d["cases"]) != ORIGINS or len(rgb) != size * len(ORIGINS)):
        raise ValueError("Expected the eight validated LC26 contexts in the v1 protocol")
    return tuple(_case(c, rgb[i*size:(i+1)*size]) for i, c in enumerate(d["cases"]))
