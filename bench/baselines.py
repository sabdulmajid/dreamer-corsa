"""Two deliberately simple controls for a predictive model. Neither uses images."""

from .api import Forecast


class Hold:
    """Persist current motion. Every command change has zero predicted effect."""

    def reset(self, seed):
        self.last = None

    def observe(self, observation):
        self.last = observation

    def predict(self, commands):
        return Forecast((self.last.speed_mps,) * len(commands), (self.last.yaw_rad_s,) * len(commands))


class SimpleDynamics(Hold):
    """Hand-set acceleration, drag and steering response. No fit or simulator calls."""

    def predict(self, commands):
        v, r = self.last.speed_mps, self.last.yaw_rad_s
        speeds, rates = [], []
        for steering, pedal in commands:
            acceleration = (12 if pedal >= 0 else 25) * pedal - 0.002 * v * v
            v = max(0.0, v + 0.04 * acceleration)
            target = max(-1.2, min(1.2, 0.12 * v * steering))
            r += 0.25 * (target - r)
            speeds.append(v)
            rates.append(r)
        return Forecast(tuple(speeds), tuple(rates))
