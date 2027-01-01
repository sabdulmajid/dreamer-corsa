"""The only observations and commands passed to a participant."""

from dataclasses import dataclass
from importlib import import_module
from typing import Callable, Protocol

Command = tuple[float, float]  # right-positive steering, signed pedal


@dataclass(frozen=True, slots=True)
class Observation:
    rgb: bytes  # 64 x 64 x 3, row-major uint8
    speed_mps: float
    yaw_rad_s: float
    previous_command: Command | None  # None at the start of each context


@dataclass(frozen=True, slots=True)
class Forecast:
    """One value per proposed command, starting AFTER its 40 ms interval."""

    speed_mps: tuple[float, ...]
    yaw_rad_s: tuple[float, ...]


class WorldModel(Protocol):
    def reset(self, seed: int) -> None: ...
    def observe(self, observation: Observation) -> None: ...
    def predict(self, commands: tuple[Command, ...]) -> Forecast: ...


class Driver(Protocol):
    def reset(self, seed: int) -> None: ...
    def act(self, observation: Observation) -> Command: ...


def load_factory(spec: str) -> Callable:
    """Resolve a trusted, importable module:factory with no required arguments."""
    module, sep, name = spec.partition(":")
    if not sep or not name.isidentifier() or not all(p.isidentifier() for p in module.split(".")):
        raise ValueError("Expected module:factory, for example bench.baselines:Hold")
    factory = getattr(import_module(module), name, None)
    if not callable(factory):
        raise ValueError(f"Cannot find a callable factory at {spec!r}")
    return factory
