"""Geometry and provenance checks for the TRAIN-only racing-line targets."""
import unittest
import numpy as np

from .labels import (HORIZONS, MANIFEST, MANIFEST_SHA, ahead, axes, clean_prefix,
                     digest, pose, relative, relabel)


IDENTITY = np.array([[0.,0.,0.,1.]])


class Geometry(unittest.TestCase):
    def test_right_and_forward(self):
        origin = np.array([[1.,2.,3.]])
        pts = origin[:,None] + np.array([[-2.,0.,10.],[2.,0.,8.]])
        right, forward = relative(origin, IDENTITY, pts)
        np.testing.assert_array_equal(right, [[2.,-2.]])
        np.testing.assert_array_equal(forward, [[10.,8.]])

    def test_rotated_frame(self):
        # +90 degrees around Y maps +Z to +X and -X to +Z.
        q = np.array([[0.,1.,0.,1.]])/np.sqrt(2.)
        r, f = relative(np.zeros((1,3)), q, np.array([[[4.,2.,6.]]]))
        np.testing.assert_allclose(r, [[6.]])
        np.testing.assert_allclose(f, [[4.]])
        for a, b in zip(axes(q), axes(-q), strict=True):
            np.testing.assert_allclose(a, b)
        with self.assertRaises(ValueError):
            axes(q * 1.02)

    def test_uneven_samples_and_masked_end(self):
        s = np.array([0.,3.,13.,25.,40.])
        path = np.column_stack((np.zeros((5,2)), s))
        distances = np.array([0.,8.,9.,34.])
        origin = np.column_stack((np.zeros((4,2)), distances))
        out = ahead(origin, np.repeat(IDENTITY,4,axis=0), path, 2*s, distances)
        np.testing.assert_array_equal(out['valid'],
                                      [[1,1,1],[1,1,1],[1,1,0],[0,0,0,]])
        np.testing.assert_array_equal(out['longitudinal'],
                                      [[8,16,32],[8,16,32],[8,16,0],[0,0,0]])
        np.testing.assert_array_equal(out['lookahead_speed'][1], (8+HORIZONS)*2)
        for k in ('line','longitudinal','lookahead_speed'):
            self.assertFalse(out[k][~out['valid']].any())

    def test_correct_offline_car_and_take_median(self):
        s = np.arange(42.)
        paths = []
        for x in (0.,1.,8.):
            pos = np.column_stack((s*0+x,s*0,s))
            paths.append((pos, s*0+30+x, s, s, np.full(41,x)))
        student = np.array([[4.,0.,1.],[0.,0.,2.]])
        out = relabel(paths, student, np.repeat(IDENTITY,2,axis=0), student[:,2])
        np.testing.assert_array_equal(out['lateral_offset'], [3.,-1.])
        np.testing.assert_array_equal(out['line'], [[3.,3.,3.],[-1.,-1.,-1.]])
        np.testing.assert_array_equal(out['speed'], [31.,31.])
        np.testing.assert_array_equal(out['bend'], [1.,1.])
        with self.assertRaises(ValueError):
            relabel(paths, student, np.repeat(IDENTITY,2,axis=0), np.array([-1.,2.]))


class SplitAndControl(unittest.TestCase):
    def test_no_preincident_command_crosses_boundary(self):
        for key in ('off_track_time_s','wall_contact_time_s','native_lap_invalid','first_failure_tick'):
            rows = [dict(info=dict(off_track_time_s=0.,wall_contact_time_s=0.,
                                   native_lap_invalid=False,first_failure_tick=None)) for _ in range(5)]
            rows[3]['info'][key] = 1
            clean = clean_prefix(rows)
            self.assertEqual(len(clean)-1, 2)
            self.assertIs(clean[-1], rows[2])

    def test_reject_nontrain(self):
        for venue, split in [('new_track','train'), ('rwanda_official_short','test')]:
            with self.assertRaisesRegex(ValueError, 'Wrong drive'):
                pose([dict(info=dict(track_id=venue,track_split=split),state={})])

    def test_manifest_pin(self):
        self.assertEqual(digest(MANIFEST), MANIFEST_SHA)


if __name__ == '__main__':
    unittest.main()
