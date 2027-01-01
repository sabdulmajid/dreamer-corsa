"""Protocol tests. No game or numerical libraries required."""
import io
import struct
import unittest

from bench import Observation
from bench.live import command, drive


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


class Probe:
    """Also usable as an external smoke-test driver through PYTHONPATH."""

    def reset(self, seed):
        self.seed = seed
        self.history = []

    def act(self, observation):
        previous = (f32(0.01), f32(0.3)) if self.history else None
        if (type(observation) is not Observation or observation.previous_command != previous
                or len(observation.rgb) != 12288 or type(observation.rgb) is not bytes
                or f32(observation.speed_mps) != observation.speed_mps
                or f32(observation.yaw_rad_s) != observation.yaw_rad_s):
            raise ValueError("Incorrect public observation")
        self.history.append(observation)
        return 0.01, 0.3


class Game:
    def step(self, request):
        self.i = 0 if request["reset"] else self.i + 1
        self.info = dict(seed=42, track_id="hidden")
        self.state = dict(speed_mps=self.i + 0.1, yaw_rate=0.1,
                          requested_action=list(map(f32, request["action"])), position="hidden")
        return dict(image=memoryview(bytes([self.i]) * 12288), is_last=self.i == 2,
                    proprio=[f32(self.i + 0.1), f32(0.1)], reward=99)


class LiveTests(unittest.TestCase):
    def test_driver_and_recorded_replay(self):
        driver, frames = Probe(), io.BytesIO()
        data = drive(Game(), 42, driver=driver, frames=frames)
        self.assertEqual(driver.seed, 42)
        self.assertEqual([o.rgb[0] for o in driver.history], [0, 1])
        self.assertEqual(frames.getvalue(), b"".join(bytes([i]) * 12288 for i in range(3)))
        self.assertEqual(data["motion"], [[0.1, 0.1], [1.1, 0.1], [2.1, 0.1]])
        self.assertEqual(data["commands"], [(f32(0.01), f32(0.3))] * 2)
        self.assertEqual(drive(Game(), 42, replay=data["commands"]), data)

    def test_invalid_commands(self):
        for pair in ([True, 0], [0, "1"], 5, [1], [0, 0, 0], [1.1, 0],
                     [-1.1, 0], [0, float("nan")], [float("inf"), 0]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                command(pair)

    def test_seed_mismatch_and_exclusive_input(self):
        with self.assertRaises(RuntimeError):
            drive(Game(), 5, driver=Probe())
        with self.assertRaises(ValueError):
            drive(Game(), 42, driver=Probe(), replay=[])
