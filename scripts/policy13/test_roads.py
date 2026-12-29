"""Keep the released transfer study separate from this pair of held-out circuits."""
import unittest

from scripts.line12 import roads
from scripts.line12.edge_test import TEST as EDGE_TEST
from . import roads as evaluation


class ReservedRoads(unittest.TestCase):
    def test_reservation_and_restore(self):
        old = (roads.PILOT, roads.TEST, roads.make_driver, roads.identity)
        historical = {roads.layout(s)['parent_id'] for s in (roads.PILOT, *roads.TEST, EDGE_TEST)}
        with evaluation.comparison():
            self.assertEqual(roads.PILOT, evaluation.PILOT)
            self.assertEqual(roads.TEST, evaluation.TEST)
            specs = [roads.layout(s) for s in (roads.PILOT, *roads.TEST)]
            self.assertEqual([r['split'] for r in specs], ['train', 'test', 'test'])
            parents = {r['parent_id'] for r in specs}
            self.assertEqual(len(parents), 3)
            self.assertFalse(historical & parents)
            self.assertTrue(all(r['variant'] == 0 and not r['mirror'] for r in specs))
            self.assertIs(roads.identity, evaluation.identity)
        self.assertEqual(old, (roads.PILOT, roads.TEST, roads.make_driver, roads.identity))

    def test_incomplete_driver(self):
        for actor,mix in ((None, .4), ('unused', None), ('unused', float('nan')),
                          ('unused', 0.), ('unused', 1.01)):
            with self.assertRaisesRegex(ValueError, 'Wrong mix'):
                evaluation.identity(actor, mix)

    def test_no_scoring_the_pilot(self):
        with self.assertRaisesRegex(ValueError, 'scored test'):
            evaluation.compare(None, {'seed':evaluation.PILOT}, 'unused', .4)
