"""The shifted partner and the neighbours actually present are distinct."""
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from rtj.rule import placebo
from rtj.rule.config import D


class PlaceboTests(unittest.TestCase):
    def test_distance_uses_focal_frame_and_permuted_ids(self):
        track = {'positions': D*np.array([[[0., 0.], [1., 0.], [3., 0.]],
                                          [[0., 0.], [2., 0.], [3., 0.]]]),
                 'robot_ids': np.array([53, 8, 24])}
        data = pd.DataFrame(dict(robot=[53, 24, 53], frame=[0, 0, 1], neighbour_frame=[1, 1, 0]))
        assert_allclose(placebo.nearest_real(track, data), [1., 2., 2.])
        data.loc[0, 'robot'] = 999
        with self.assertRaises(ValueError):
            placebo.nearest_real(track, data)

    def test_cuts_preserve_rows_without_adding_event_counts(self):
        frame = pd.DataFrame(dict(r=[.8, .99, 1.03, 1.01], nearest_real=[1., 1.5, 1., 2.],
                                  encounter_id=[12, 12, 12, 13]))
        groups = {(distance, real): sub for distance, real, sub in placebo._strata(frame)}
        self.assertEqual(groups['overlap', 'all'].index.tolist(), [0])
        self.assertEqual(groups['matched', 'ge1.5'].index.tolist(), [1, 3])
        self.assertEqual(groups['matched', 'ge2'].index.tolist(), [3])
        # Encounter 12 contains moments in both strata.
        self.assertEqual(groups['matched', 'all'].encounter_id.nunique(), 2)
        self.assertEqual(groups['matched', 'lt1.5'].encounter_id.nunique(), 1)
        self.assertEqual(groups['matched', 'ge1.5'].encounter_id.nunique(), 2)


if __name__ == '__main__':
    unittest.main()
