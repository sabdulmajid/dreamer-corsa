"""Exercise the standalone comparison without Chrome or model dependencies."""
from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase

from scripts.robust10.demo import display


class DemoTest(TestCase):
    def test_conditional_times(self):
        fallback = dict(arm='fallback', termination_reason='lap_complete', native_valid_lap=True,
                        native_lap_ms=109002, timed_pct=100., fault_steps=8, detected_fault_steps=8)
        memory = dict(fallback, arm='memory', native_lap_ms=108986)
        out = StringIO()
        with redirect_stdout(out):
            display([fallback, memory])
        self.assertIn('1:48.986', out.getvalue())
        self.assertIn('-0.016 s', out.getvalue())
        memory.update(native_valid_lap=False, native_lap_ms=None, termination_reason='invalid_lap_complete',
                      timed_pct=99.695)
        out = StringIO()
        with redirect_stdout(out):
            display([fallback, memory])
        self.assertIn('Only the fallback finished', out.getvalue())
        self.assertNotIn('minus', out.getvalue())
        self.assertIn('99.695%', out.getvalue())
