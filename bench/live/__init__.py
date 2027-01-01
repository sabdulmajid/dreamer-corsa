"""Live LC26 driving and camera recording. The game is optional for offline tests."""
from __future__ import annotations

from math import isfinite
from numbers import Real

from bench import Command, Driver, Observation


class Straight:
    """One-second wiring check. No steering or perception."""
    def reset(self, seed):
        pass

    def act(self, observation: Observation) -> Command:
        return 0.0, 0.35


def command(pair) -> Command:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(
            isinstance(x, bool) or not isinstance(x, Real) or not -1 <= x <= 1
            for x in pair):
        raise ValueError("Expected [steering, signed pedal] in [-1, 1]")
    return float(pair[0]), float(pair[1])


def drive(env, seed: int, *, driver: Driver | None = None, replay=None, frames=None):
    """Collect N+1 readings and the N commands that linked them. Stop on game end."""
    if (driver is None) == (replay is None):
        raise ValueError("Choose one driver or one recorded command sequence")
    previous = None
    issued, motion = [], []
    obs = env.step(dict(reset=True, action=[0.0, 0.0]))
    if env.info["seed"] != seed:
        raise RuntimeError("Expected a fresh game environment with the requested seed")
    if driver is not None:
        driver.reset(seed)
    while True:
        # GameEnv validates the original camera, controller, held action and tick.
        rgb = obs["image"].tobytes()
        speed, yaw = env.state["speed_mps"], env.state["yaw_rate"]
        if len(rgb) != 64 * 64 * 3 or not isfinite(speed) or not isfinite(yaw):
            raise RuntimeError("Invalid camera or motion reading")
        motion.append([speed, yaw])
        if frames is not None:
            frames.write(rgb)
        if obs["is_last"]:
            break
        if replay is not None:
            action = replay[len(issued)]
        else:
            # Match the driver's float32 sensors. Only the recorder keeps full precision.
            v, r = map(float, obs["proprio"])
            action = driver.act(Observation(rgb=rgb, speed_mps=v, yaw_rad_s=r,
                                            previous_command=previous))
        obs = env.step(dict(reset=False, action=command(action)))
        # The game uses float32 commands. Preserve that rounding in both histories.
        previous = tuple(env.state["requested_action"])
        issued.append(previous)
    return dict(seed=seed, commands=issued, motion=motion)
