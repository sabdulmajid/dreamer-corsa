"""Route a single LC26 camera stream by geometric support for two road edges."""
from copy import copy

import numpy as np

from scripts.transfer6.camera import apply_calibration, centers


def support(images):
    """Fraction of matching pixels in the weaker of the pavement and shoulder bands."""
    center = 32 + centers(images)
    # Pixel centers measured relative to the same boundaries as the existing estimator.
    distance = np.abs(np.arange(64) + .5 - center[..., None])
    half_width = np.array([7, 10, 13])[None, :, None]
    inside = distance <= half_width - 2
    outside = (distance > half_width) & (distance <= half_width + 4)
    red, green, blue = images[:, 20:23].astype(np.int16).transpose(3, 0, 1, 2)
    excess = 2*green - red - blue

    def fraction(mask, match):
        return (mask & match).sum((1, 2)) / mask.sum((1, 2))

    return np.minimum(fraction(inside, (excess > -15) & (excess <= 1)),
                      fraction(outside, excess > 1))


class EdgeGate:
    """Update a confidence score at 25 Hz. Hysteresis avoids switching on isolated pixels."""
    def __init__(self):
        self.filtered = None
        self.edges = False
        self.switches = 0
        self.edge_steps = 0
        self.camera_steps = 0

    def update(self, value):
        if not 0 <= value <= 1:
            raise ValueError('Invalid road support score')
        previous = self.edges
        fresh = self.filtered is None
        self.filtered = value if fresh else .98 * self.filtered + .02 * value
        if self.filtered >= .90:
            self.edges = True
        elif self.filtered <= .40:
            self.edges = False
        self.switches += int(not fresh and self.edges != previous)
        self.edge_steps += int(self.edges)
        self.camera_steps += int(not self.edges)
        return self.edges

    def stats(self):
        return dict(camera_frames=self.camera_steps, edge_frames=self.edge_steps,
                    switches=self.switches)


class GuidedPolicy:
    """One actor, one shared recurrent carry, two possible camera estimates."""
    def __init__(self, policy, calibration):
        self.camera = policy
        self.boundaries = copy(policy)
        apply_calibration(self.boundaries, calibration)
        self.gate = EdgeGate()

    def __call__(self, carry, obs):
        if obs['is_first'].shape != (1,) or obs['image'].shape != (1, 64, 64, 3):
            raise ValueError('Expected a single 64 × 64 camera stream')
        if obs['is_first'][0]:
            self.gate = EdgeGate()
        edges = self.gate.update(float(support(obs['image'])[0]))
        return (self.boundaries if edges else self.camera)(carry, obs)

    def stats(self):
        return self.gate.stats()
