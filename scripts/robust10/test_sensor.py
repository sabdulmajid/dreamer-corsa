"""Check camera corruption and detection without providing the detector any schedule."""
import unittest

import numpy as np

from scripts.robust10.sensor import Detector, Faults


class TestSensor(unittest.TestCase):
    def test_endpoints_and_stuck_source(self):
        frames = np.random.default_rng(21).integers(30, 150, (24, 64, 64, 3), dtype=np.uint8)
        saved = frames.copy()
        events = [dict(start=1+5*i, kind=k, steps=3)
                  for i, k in enumerate(('black', 'band', 'blur', 'stuck'))]
        faults, detector = Faults(events), Detector()
        for i, x in enumerate(frames):
            y, kind = faults.apply(i, x)
            self.assertEqual(detector.detect(y), kind is not None)
            if kind == 'stuck':
                np.testing.assert_array_equal(y, frames[15])
            elif kind == 'black':
                self.assertFalse(y.any())
            elif kind == 'band':
                self.assertFalse(y[16:32].any())
                np.testing.assert_array_equal(y[32:], x[32:])
            elif kind == 'blur':
                np.testing.assert_array_equal(y[:, 30], np.rint(x[:, 24:37].mean(axis=1)))
            else:
                np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(frames, saved)

    def test_overlaps_fail(self):
        with self.assertRaises(ValueError):
            Faults([dict(start=1, steps=2, kind='stuck'), dict(start=2, steps=2, kind='black')])

    def test_extremes_and_detection_uses_only_last_received_frame(self):
        detector = Detector()
        x = np.random.default_rng(55).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        self.assertFalse(detector.detect(x))
        self.assertTrue(detector.detect(x.copy()))
        self.assertTrue(detector.detect(np.zeros_like(x)))
        np.testing.assert_array_equal(detector.good, x)
        self.assertFalse(detector.detect(x))
        self.assertTrue(detector.detect(np.full_like(x, 255)))


if __name__ == '__main__':
    unittest.main()
