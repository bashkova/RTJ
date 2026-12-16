"""Checks on summary statistics shared by recordings and autonomous simulations."""
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rtj.simulation.collective import radial_tv, statistics


class CollectiveTests(unittest.TestCase):
    def test_graph_resets_each_frame_and_excludes_initial_geometry(self):
        # Frame one has a chain of three and an isolated vertex. Frame two
        # has two pairs. The initial clique contributes only to displacement.
        pos = np.zeros((3, 4, 2))
        pos[1, :, 0] = [-10, -5, 0, 10]
        pos[2, :, 0] = [-10, -5, 5, 10]
        summary = statistics(pos, np.zeros((3, 4)))
        self.assertAlmostEqual(summary["contact_fraction"], 7 / 8)
        self.assertAlmostEqual(summary["mean_degree"], 1.)
        self.assertAlmostEqual(summary["largest_component_fraction"], 5 / 8)
        self.assertEqual(summary["radius_cm"], 55 / 8)
        self.assertEqual(summary["speed_cm_s"], 30 / 8 / 0.2)
        self.assertIsNone(summary["msd_10s_cm2"])
        json.dumps(summary, allow_nan=False)

    def test_strict_contact_and_wall_bounds_and_clipped_histogram(self):
        pos = np.zeros((2, 4, 2))
        pos[1, :, 0] = [0, 4.4, 9, 12]
        summary = statistics(pos, np.zeros((2, 4)), diameter=4., radius=12.)
        self.assertEqual(summary["contact_fraction"], 0.5)
        self.assertEqual(summary["wall_fraction"], 0.25)
        assert_allclose(summary["radial_hist"], [.25, 0, 0, 0, .25, 0, 0, 0, 0, .5])
        self.assertEqual(radial_tv(summary, summary), 0.)
        centred = statistics(pos * 0, np.zeros((2, 4)))
        self.assertEqual(radial_tv(summary, centred), .75)

    def test_signed_circulation_and_unwrapped_spin(self):
        pos = np.array([[[1, 0]], [[0, 1]], [[-1, 0]]])
        angle = np.array([[0.], [7.], [5.]])
        s = statistics(pos, angle, step=.5)
        self.assertAlmostEqual(s["speed_cm_s"], np.sqrt(2) / .5)
        self.assertEqual(s["circulation_cm_s"], 2.)
        self.assertEqual(s["abs_spin_rad_s"], 9.)
        self.assertEqual(s["largest_component_fraction"], 1.)
        self.assertEqual(s["contact_fraction"], 0.)
        self.assertEqual(statistics(pos[::-1], angle, .5)["circulation_cm_s"], -2.)
        rotated = statistics(pos @ np.array([[0, -1], [1, 0]]), angle + np.pi / 2, .5)
        self.assertEqual(rotated, s)

    def test_exact_msd_and_chunk_boundary(self):
        pos = np.zeros((301, 2, 2))
        pos[:, :, 0] = (np.arange(301) * .2)[:, None]
        pos[1:257, 1, 1] = 8
        pos[257:, 1, 1] = 5
        s = statistics(pos, np.zeros((301, 2)))
        self.assertAlmostEqual(s["largest_component_fraction"], (256 * .5 + 44) / 300)
        self.assertAlmostEqual(s["contact_fraction"], 44 / 300)
        angle = np.zeros((51, 1))
        self.assertAlmostEqual(statistics(pos[:51, :1], angle)["msd_10s_cm2"], 100.)
        self.assertIsNone(statistics(pos[:51, :1], angle, .3)["msd_10s_cm2"])

    def test_invalid_inputs(self):
        pos = np.zeros((3, 2, 2))
        for angle, step in [(np.zeros((2, 2)), .2), (np.zeros((3, 2)), 0.),
                            (np.full((3, 2), np.nan), .2)]:
            with self.assertRaises(ValueError):
                statistics(pos, angle, step)


if __name__ == "__main__":
    unittest.main()
