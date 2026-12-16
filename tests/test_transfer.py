"""Transfer tests on synthetic recordings with known velocities."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.local import drift_transfer as drift
from rtj.local.spin import Recording
from rtj.simulation import transfer


def triplet(hz=25):
    # One forecast origin. The pair turns from (3, 0) to (0, 4) cm/s.
    t = np.arange(round(0.4 * hz) + 1) / hz
    p = np.zeros((len(t), 3, 2))
    p[:, :, 0] = [-5., 0., 10.]
    p[:, :2, 0] += 3 * np.minimum(t[:, None] - 0.2, 0.)
    p[:, :2, 1] = 4 * np.maximum(t[:, None] - 0.2, 0.)
    return Recording(t, p, np.zeros(p.shape[:2]), [2, 6, 9], [0., 0.], 20., "triplet")


class TransferTests(unittest.TestCase):
    def test_pool_keeps_windows_inside_each_recording(self):
        first, second = triplet(), triplet()
        second.positions[:] = [0., 9.] - second.positions
        parts = [drift.rows(rec, warmup=0) for rec in (first, second)]
        fields, target = transfer.pooled(parts, ("velocity",))
        self.assertEqual(set(fields), {"velocity"})
        self.assertEqual(target.shape, (2, 3, 2))
        assert_allclose(fields["velocity"][:, 0], [[3., 0.], [-3., 0.]])
        assert_allclose(target[:, 0], [[0., 4.], [0., -4.]])
        # Neither the input nor the response should alias a constituent block.
        parts[0][0]["velocity"][:] = 0.
        parts[1][1][:] = 0.
        assert_allclose(fields["velocity"][0, 0], [3., 0.])
        assert_allclose(target[1, 0], [0., -4.])

    def test_two_neighbours_are_counted_per_focal_robot(self):
        rec = triplet()
        rec.positions[:, 2, 0] = 5.
        assert_array_equal(transfer.neighbour_counts(rec, 0., 1), [[1, 2, 1]])

    def test_zero_and_previous_are_vector_rmse_by_regime(self):
        laws = {"base": {"heading": 0.}, "local": {"velocity": 2.}}
        for hz in (25, 50):
            scores = {r["regime"]: r for r in transfer.velocity_errors(triplet(hz), laws, 0.)}
            for key, count, factor in (("all", 3, np.sqrt(2 / 3)), ("any_pair", 2, 1.),
                                       ("no_pair", 1, 0.)):
                row = scores[key]
                self.assertEqual(row["origins"], count)
                self.assertAlmostEqual(row["zero"], 4 * factor)
                self.assertAlmostEqual(row["previous"], 5 * factor)
                self.assertAlmostEqual(row["base"], 4 * factor)
                self.assertAlmostEqual(row["local"], np.sqrt(52) * factor)

    def test_future_measurements_affect_scores_but_not_free_runs(self):
        t = np.arange(54 * 25 + 1) / 25
        p = np.zeros((len(t), 4, 2))
        p[:, :, 0] = [-12., -7., 2., 12.]
        angles = t[:, None] * [1., -1., 2., -2.]
        rec = Recording(t, p, angles, [2, 6, 9, 10], [0., 0.], 20., "four")
        laws = {size: transfer.coefficients() for size in (3, 16)}
        laws[3]["local"]["outward"] = 0.1
        start = 4 * 25
        with patch.object(transfer, "inputs", return_value=(rec, start, 5)):
            before, scores, _ = transfer.pack_run(4, None, laws, 3)
            before = {key: values.copy() for key, values in before.items()}
            rec.positions[start + 1:, :, 1] += 1.
            rec.angles[start + 1:] += 0.1
            after, changed, _ = transfer.pack_run(4, None, laws, 3)
        self.assertNotEqual(scores, changed)
        self.assertFalse(np.array_equal(before["n4_local_pos"], before["n4_reference_local_pos"]))
        for key in before:
            if "observed" in key:
                self.assertFalse(np.array_equal(before[key], after[key]))
            else:
                assert_array_equal(before[key], after[key])


if __name__ == "__main__":
    unittest.main()
