"""Optional CPU tests. Use the real LeWM rollout with deterministic test layers."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from bench import Forecast, Observation
from bench.dataset import load_cases

# A namespace for bench/stable_worldmodel alone is not the installed package.
spec = find_spec("stable_worldmodel")
HAS_SWM = spec is not None and spec.origin is not None
if HAS_SWM:
    import torch
    from stable_worldmodel.wm.lewm import LeWM
    from torch import nn

    from bench.stable_worldmodel.adapter import Adapter, rollout_inputs

    class _PixelEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(2))

        def forward(self, pixels, **kwargs):
            # Return two colour channels as test features. No learned weights.
            features = pixels[:, :2, 0, 0] * self.scale
            return SimpleNamespace(last_hidden_state=features[:, None])

    class _AddCommand(nn.Module):
        def forward(self, features, controls):
            return features + controls

    def make_probe():
        """Exercise the CLI with deterministic arithmetic, never a driving result."""
        model = LeWM(_PixelEncoder(), _AddCommand(), nn.Identity()).eval()
        return Adapter(model, nn.Identity())


@unittest.skipUnless(HAS_SWM, "Install bench/stable_worldmodel/requirements.txt")
class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.adapter = make_probe()
        self.adapter.reset(seed=1)
        self.history = (
            Observation(bytes([1, 2, 3]) * 4096, 14, -0.25, None),
            Observation(bytes([4, 5, 6]) * 4096, 12, 0.5, (-0.5, -0.75)),
        )
        for obs in self.history:
            self.adapter.observe(obs)
        self.commands = ((1.0, -0.25), (0.5, 0.75))

    def test_real_lewm_rollout_uses_first_future_command_at_latest_frame(self):
        expected = Forecast((5.0, 5.5), (4.75, 5.5))
        self.assertEqual(self.adapter.predict(self.commands), expected)
        self.assertNotEqual(self.adapter.predict(self.commands[::-1]), expected)
        self.assertEqual(self.adapter.predict(self.commands), expected)
        self.adapter.reset(seed=2)
        with self.assertRaises(ValueError):
            self.adapter.predict(self.commands)

    def test_reject_missing_history_and_bad_readout(self):
        with self.assertRaises(ValueError):
            rollout_inputs(self.history * 2, self.commands)
        for readout in (lambda x: x[..., :1], lambda x: x * float("nan")):
            self.adapter.readout = readout
            with self.assertRaises(ValueError):
                self.adapter.predict(self.commands)

    def test_public_contexts(self):
        for case in load_cases():
            with self.subTest(origin=case.origin):
                self.check_case(case)

    def check_case(self, case):
        self.adapter.reset(seed=3)
        for obs in case.observations:
            self.adapter.observe(obs)
        for commands in case.commands:
            info, future = rollout_inputs(case.observations, commands)
            self.assertEqual(set(info), {"pixels", "action_history", "proprio"})
            self.assertEqual(info["pixels"].shape, (1, 1, 32, 3, 64, 64))
            rgb = info["pixels"][0, 0].permute(0, 2, 3, 1).numpy().tobytes()
            self.assertEqual(rgb, b"".join(obs.rgb for obs in case.observations))
            motion = [(obs.speed_mps, obs.yaw_rad_s) for obs in case.observations]
            past = [obs.previous_command for obs in case.observations[1:]]
            for raw, actual in ((motion, info["proprio"]), (past, info["action_history"]),
                                (commands, future)):
                torch.testing.assert_close(actual[0, 0], torch.tensor(raw, dtype=torch.float32))
            self.assertEqual(len(self.adapter.predict(commands).speed_mps), 32)
