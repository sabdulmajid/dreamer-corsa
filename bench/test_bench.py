"""Public acceptance tests. Run without installing simulator or ML dependencies."""

from dataclasses import fields
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from bench import Forecast, Observation
from bench.__main__ import BASELINES, run, verify
from bench.baselines import Hold, SimpleDynamics
from bench.dataset import SAMPLE, STEPS, _case, load_cases
from bench.score import evaluate


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases()

    def test_baselines(self):
        report = run(SAMPLE, BASELINES, 0)
        verify(report)
        report["models"][BASELINES[0]]["summary"]["reference"]["total"] += 1
        with self.assertRaises(ValueError):
            verify(report)

    def test_source_identity(self):
        root = SAMPLE.parents[1]
        audit = json.loads((root / "evidence/pace/race04-audit.json").read_bytes())
        data = json.loads((SAMPLE / "cases.json").read_bytes())
        self.assertEqual(data["source_fit_sha256"], audit["checkpoint_sha256"])
        self.assertEqual(data["game_commit"], audit["simulator"])
        self.assertEqual(data["track_sha256"], audit["track_sha256"])
        self.assertEqual(data["physics_sha256"], sha256((root / "scripts/pace/physics.ts").read_bytes()).hexdigest())
        self.assertEqual(data["mesh_sha256"], "afdb3df31ce06556395d7863c6fac27b97681f8c49de2ad1136fc1c3145a7ec5")

    def test_proposals_are_isolated(self):
        seen = []
        class Inspect(Hold):
            def reset(self, seed):
                seen.append((seed, []))

            def observe(self, obs):
                seen[-1][1].append(obs)
                super().observe(obs)

        evaluate(Inspect(), self.cases, seed=42)
        self.assertEqual([f.name for f in fields(Observation)],
                         ["rgb", "speed_mps", "yaw_rad_s", "previous_command"])
        self.assertEqual(len(seen), 40)
        for i, (seed, context) in enumerate(seen):
            self.assertEqual(seed, 42)
            self.assertEqual(tuple(context), self.cases[i // 5].observations)
            self.assertEqual(len(context), STEPS)
            self.assertIsNone(context[0].previous_command)
            self.assertTrue(all(o.previous_command is not None for o in context[1:]))
            self.assertTrue(all(type(o.rgb) is bytes and len(o.rgb) == 12288 for o in context))
            self.assertGreater(len({o.rgb for o in context}), 1)

    def test_invalid_predictions(self):
        class Invalid(Hold):
            def predict(self, commands):
                return bad
        for bad in [None, Forecast((0,) * 31, (0,) * 32), Forecast((0,) * 32, (0,) * 33),
                    Forecast((True,) * 32, (0,) * 32), Forecast((float("inf"),) * 32, (0,) * 32),
                    Forecast((0,) * 32, (float("nan"),) * 32)]:
            with self.assertRaises((TypeError, ValueError)):
                evaluate(Invalid(), self.cases)

    def test_active_changes_and_prefixes(self):
        report = evaluate(SimpleDynamics(), self.cases)
        rows = report["branches"]
        self.assertEqual([r["origin"] for r in rows if not r["active"]], [92, 192, 292, 572])
        self.assertTrue(all(r["branch"] == "throttle" for r in rows if not r["active"]))
        self.assertTrue(all(len(r["predicted_speed_mps"]) == 32 for r in rows))
        failed = [r for r in rows if r["failure"]]
        self.assertEqual(len(failed), 8)
        self.assertTrue(all(r["valid_steps"] < 32 and r["failure"] == "offtrack" for r in failed))
        self.assertEqual(sum(r["valid_steps"] for r in rows if r["active"] and r["branch"] != "reference"), 837)

    def test_effect_error_cancels_shared_bias(self):
        # Recorded labels are used here only as an oracle for testing the evaluator.
        case = self.cases[3]
        labels = iter(case.labels)
        class Biased(Hold):
            def predict(self, commands):
                actual = next(labels)
                pad = (999.0,) * (32 - len(actual.speed_mps))
                return Forecast(tuple(v + 2 for v in actual.speed_mps) + pad,
                                tuple(r - 0.5 for r in actual.yaw_rad_s) + pad)
        result = evaluate(Biased(), [case])["summary"]
        self.assertEqual(result["reference"]["speed_mae_kmh"], 7.2)
        self.assertEqual(result["reference"]["yaw_mae_rad_s"], 0.5)
        for name in ("pedal", "steering"):
            self.assertEqual(result[name]["speed_mae_kmh"], 0)
            self.assertEqual(result[name]["yaw_mae_rad_s"], 0)

    def test_bad_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "hashes.json").write_bytes((SAMPLE / "hashes.json").read_bytes())
            (folder / "cases.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_cases(folder)
        data = json.loads((SAMPLE / "cases.json").read_bytes())["cases"][0]
        data["branches"][1]["commands"][-1][0] = 0.5
        with self.assertRaisesRegex(ValueError, "pulse"):
            _case(data, b"")

    def test_external_model(self):
        # A contributor needs only an importable module and the public API.
        with tempfile.TemporaryDirectory() as tmp:
            module = Path(tmp) / "contributor.py"
            module.write_text(
                "from bench import Forecast\n"
                "class Constant:\n"
                "    def reset(self, seed): self.history = []\n"
                "    def observe(self, obs): self.history.append(obs)\n"
                "    def predict(self, commands):\n"
                "        assert len(self.history) == len(commands) == 32\n"
                "        return Forecast((10.,)*32, (0.,)*32)\n")
            output = subprocess.check_output(
                [sys.executable, "-B", "-S", "-m", "bench", "--model", "contributor:Constant", "--json"],
                env=dict(os.environ, PYTHONPATH=tmp))
        result = json.loads(output)["models"]["contributor:Constant"]
        self.assertEqual(len(result["branches"]), 40)
        self.assertEqual(result["summary"]["pedal"]["speed_mae_kmh"], 6.11895527)
