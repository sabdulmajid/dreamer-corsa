"""Inject failures outside the policy. Detect them from the received RGB stream only."""

import numpy as np


class Faults:
    def __init__(self, events):
        self.index = {}
        self.anchor = None
        for e in events:
            if e['start'] <= 0 or e['steps'] < 1 or e['kind'] not in ('black', 'stuck', 'blur', 'band'):
                raise ValueError('Invalid fault')
            for i in range(e['start'], e['start'] + e['steps']):
                if i in self.index:
                    raise ValueError('Overlapping faults')
                self.index[i] = e['kind']

    def apply(self, step, image):
        kind = self.index.get(step)
        if kind == 'stuck':
            if self.anchor is None:
                raise ValueError('Need a preceding frame')
            return self.anchor.copy(), kind
        if kind == 'black':
            image = np.zeros_like(image)
        elif kind == 'band':
            image = image.copy()
            image[16:32] = 0
        elif kind == 'blur':
            pad = np.pad(image, ((0, 0), (6, 6), (0, 0)), mode='edge').astype(np.uint16)
            image = ((sum(pad[:, i:i + 64] for i in range(13)) + 6) // 13).astype(np.uint8)
        self.anchor = image.copy()
        return image, kind


class Detector:
    """No timestamps, fault kind, pre-corruption images or simulator signals."""
    def __init__(self):
        self.previous = None
        self.good = None

    def detect(self, image):
        if image.shape != (64, 64, 3) or image.dtype != np.uint8:
            raise ValueError('Expected a 64x64 RGB sensor')
        repeated = self.previous is not None and np.array_equal(self.previous, image)
        self.previous = image.copy()
        dark_rows = np.all(image == 0, axis=(1, 2))
        blocked = np.convolve(dark_rows, np.ones(8, dtype=np.int16), mode='valid').max() == 8
        detail = np.abs(np.diff(image.astype(np.int16), n=2, axis=1)).mean()
        bad = bool(repeated or blocked or detail < 8)
        if not bad:
            self.good = image.copy()
        return bad


class Controller:
    def __init__(self, arm, base, weights):
        self.arm, self.base = arm, base
        self.detector = Detector()
        if arm in ('robust', 'memory'):
            from .model import RobustPolicy
            self.repair = RobustPolicy(base, weights, memory=arm == 'memory')
        elif arm not in ('original', 'fallback'):
            raise ValueError('Unknown driver')

    def step(self, carry, obs):
        from corsa_learning.policy import executed_action_carry
        if obs['is_first']:
            self.detector = Detector()
        bad = self.detector.detect(obs['image'])
        batch = {k: v[None] for k, v in obs.items()}
        if self.arm in ('robust', 'memory'):
            carry, controls, _ = self.repair(carry, batch, bad)
        elif self.arm == 'fallback' and bad:
            if self.detector.good is not None:
                batch['image'] = self.detector.good[None]
            carry, controls, _ = self.base(carry, batch)
            cmd = controls['action'].copy()
            cmd[0, 1] = min(0., cmd[0, 1])
            controls = {'action': cmd}
            carry = executed_action_carry(carry, cmd)
        else:
            carry, controls, _ = self.base(carry, batch)
        action = np.asarray(controls['action'][0], np.float32)
        if action.shape != (2,) or not np.all(np.abs(action) <= 1):
            raise ValueError('Invalid action')
        return carry, action, bad
