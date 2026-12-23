"""Check partial exposure, command timing and the matched starting state."""
from copy import deepcopy
from unittest import TestCase

from scripts.robust10.events import summarize, validate


class EventTest(TestCase):
    def test_endpoints_and_common_history(self):
        row = dict(fit_seed=367, case=3, arm='memory', actions=3, peak_from_reset_kmh=108,
                   events=[dict(start=1, steps=2, detected=2, kind='blur')])
        frames = [dict(action=[0, p], state=dict(speed_mps=speed), bad=i in (1, 2),
                       fault='blur' if i in (1, 2) else None)
                  for i, (speed, p) in enumerate([(25, 1), (27, .5), (30, -1), (26, 0)])]
        event, = summarize(row, frames)
        self.assertEqual(event[7:11], ['97.2000', '93.6000', '25.0000', '50.0000'])
        other = deepcopy(frames)
        other[1]['action'][1] = 0
        self.assertEqual(event[-1], next(summarize(row, other))[-1])
        other[0]['action'][1] = 0
        self.assertNotEqual(event[-1], next(summarize(row, other))[-1])
        self.assertEqual(validate([row], [event]), 0)
        with self.assertRaises(ValueError):
            validate([row], [])
        row['arm'] = event[2] = 'fallback'
        with self.assertRaises(ValueError):
            validate([row], [event])
