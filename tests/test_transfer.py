"""Transfer tests on synthetic recordings with known velocities."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.local import drift_transfer as drift, shared_spin as spin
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
    def test_only_pairs_and_trios_can_train(self):
        with self.assertRaises(ValueError):
            transfer.fit_size(None, 4)

    def test_spin_fit_limits_wall_feedback_and_preserves_feasible_solution(self):
        # Current and mean spin observed separately, first in the open, then at the wall.
        design = np.eye(5)
        design[2:4, :2] = np.eye(2)
        fields = dict(zip(spin.BASE, design.T))
        valid = np.array([-.6, .3, .1, .05, -1.7])
        fit, free = transfer.fit_spin(fields, design @ valid)
        self.assertEqual(fit, free)
        assert_allclose(list(fit.values()), valid)
        # Wall weights of 0.6 and 0.6 project to 0.5 each. The heading input stays free.
        unstable = np.array([-.6, .3, .2, .3, -1.7])
        fit, free = transfer.fit_spin(fields, design @ unstable)
        assert_allclose(list(free.values()), unstable)
        assert_allclose(list(fit.values()), [-.6, .3, .1, .2, -1.7], atol=1e-6)
        self.assertGreaterEqual(transfer.spin_margins(list(fit.values())).min(), -1e-9)

    def test_pool_keeps_windows_inside_each_recording(self):
        first, second = triplet(), triplet()
        second.positions[:] = [0., 9.] - second.positions
        parts = [drift.rows(rec, warmup=0) for rec in (first, second)]
        fields, target = transfer.pooled(parts, ("velocity",))
        assert_allclose(fields["velocity"][:, 0], [[3., 0.], [-3., 0.]])
        assert_allclose(target[:, 0], [[0., 4.], [0., -4.]])
        self.assertFalse(np.shares_memory(parts[0][0]["velocity"], fields["velocity"]))
        self.assertFalse(np.shares_memory(parts[1][1], target))

    def test_two_neighbours_are_counted_per_focal_robot(self):
        rec = triplet()
        rec.positions[:, 2, 0] = 5.
        assert_array_equal(transfer.neighbour_counts(rec, 0., 1), [[1, 2, 1]])
        rec.positions[:, 2, 0] = drift.ALPHA * drift.DIAMETER
        assert_array_equal(transfer.neighbour_counts(rec, 0., 1), [[1, 1, 0]])

    def test_zero_and_previous_are_vector_rmse_by_regime(self):
        laws = {"base": {"heading": 0.}, "local": {"velocity": 2.}}
        for hz in (25, 50):
            scores = {r["regime"]: r for r in transfer.velocity_errors(triplet(hz), laws, 0.)}
            self.assertEqual(set(scores), {"all", "no_pair", "any_pair", "one"})
            for key, count in (("all", 3), ("any_pair", 2), ("one", 2), ("no_pair", 1)):
                row = scores[key]
                self.assertEqual(row["origins"], count)
                factor = {"all": np.sqrt(2 / 3), "no_pair": 0.}.get(key, 1.)
                errors = [row[k] for k in ("zero", "previous", "base", "local")]
                assert_allclose(errors, factor * np.array([4., 5., 4., np.sqrt(52)]))

    def test_future_measurements_affect_scores_but_not_free_runs(self):
        t = np.arange(54 * 25 + 1) / 25
        p = np.zeros((len(t), 4, 2))
        p[:, :, 0] = [-12., -7., 2., 12.]
        angles = t[:, None] * [1., -1., 2., -2.]
        rec = Recording(t, p, angles, [2, 6, 9, 10], [0., 0.], 20., "four")
        base = dict.fromkeys(drift.BASE, 0.)
        laws = {n: dict(base=base, local=dict(base, outward=n / 10, closing=0.),
                        spin=dict.fromkeys(spin.BASE, 0.)) for n in (2, 3)}
        start = 4 * 25
        with patch.object(transfer, "inputs", return_value=(rec, start, 5)):
            before, scores, runs = transfer.pack_run(4, None, laws)
            before = {key: values.copy() for key, values in before.items()}
            rec.positions[start + 1:, :, 1] += 1.
            rec.angles[start + 1:] += 0.1
            after, changed, _ = transfer.pack_run(4, None, laws)
        self.assertNotEqual(scores, changed)
        self.assertEqual({row["train_n"] for row in scores}, {2, 3})
        self.assertEqual([row["train_n"] for row in runs], [None, 2, 2, 3, 3])
        self.assertAlmostEqual(before["n4_local_pos"][1, 0, 0], -12.04)
        self.assertAlmostEqual(before["n4_reference_local_pos"][1, 0, 0], -12.06)
        for key in before:
            self.assertEqual(np.array_equal(before[key], after[key]), "observed" not in key)


if __name__ == "__main__":
    unittest.main()
