"""Synthetic checks of area sampling, exclusion and the static control."""

import unittest
import numpy as np

from rtj.collective.null_model import null_model, reference_hist, reference_uniform, rsa


class NullTest(unittest.TestCase):
    def test_reference_mass_and_scale(self):
        edges = [0.0, 0.5, 1.0, 1.5, 2.0]
        hist = reference_uniform(1.0, 1.0, edges, 123, 80_000)
        self.assertAlmostEqual(hist.sum(), 1.0)
        np.testing.assert_array_equal(
            hist[1:3], reference_uniform(2.0, 2.0, edges[1:4], 123, 80_000)
        )
        # Known probability that two independent unit-disk points are within 1.
        self.assertAlmostEqual(hist[:2].sum(), 1 - 3*np.sqrt(3)/(4*np.pi), delta=0.01)

    def test_sampling_in_area(self):
        z, attempts = rsa(1, 1.0, 0.1, seed=456, configs=1000)
        self.assertEqual(attempts, 1000)
        self.assertAlmostEqual(np.mean((z**2).sum(axis=-1)), 0.5, delta=0.04)

    def test_dense_disks(self):
        z, _ = rsa(30, 17.565, 4.87, seed=123, configs=24)
        self.assertEqual(z.shape, (24, 30, 2))
        self.assertTrue((np.linalg.norm(z, axis=-1) <= 17.565).all())
        i, j = np.triu_indices(30, k=1)
        self.assertTrue((np.linalg.norm(z[:, i] - z[:, j], axis=-1) >= 4.87).all())
        z2, _ = rsa(30, 17.565, 4.87, seed=123, configs=24)
        np.testing.assert_array_equal(z2, z)

    def test_jammed_attempts_are_bounded(self):
        z, attempts = rsa(2, 1, 3, seed=1, configs=2, max_probes=4, max_attempts=5)
        self.assertIsNone(z)
        self.assertEqual(attempts, 5)

    def test_one_robot(self):
        ref = reference_hist()
        self.assertEqual(ref.shape, (62,))
        self.assertLess(float(ref.sum()), 1)
        self.assertTrue((ref > 0).all())
        scalars, curves, info = null_model(1, ref)
        self.assertEqual(info, dict(attempts=1000, successes=1000, status="ok"))
        lookup = {(q["param"], q["subgroup"]): q["null_mean"] for q in scalars}
        self.assertEqual(lookup["P4", "mean_size"], 1.0)
        self.assertEqual(lookup["P4", "share_ge3"], 0.0)
        self.assertTrue(np.isnan(lookup["P10", "all"]))
        self.assertAlmostEqual(lookup["P2", "mean_radius"], 17.565 * 2/3, delta=0.5)
        self.assertEqual(len(curves), 62 + 18)
        integral = sum(2 * np.pi * q["x"] * q["null_mean"]
                       for q in curves if q["param"] == "P2")
        self.assertAlmostEqual(integral, 1.0)
