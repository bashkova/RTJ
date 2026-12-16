"""Regression tests for the two angular transfer protocols."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from rtj.local.shared_spin import BASE, DELAYS, PAIR, observations, select
from rtj.local.spin import Recording
from rtj.local.spin_transfer import fit_robot, score_robot, summarize
from tests.test_local_spin import recording


def pair(hz):
    t = np.arange(4 * hz) / hz
    x = np.zeros((len(t), 2, 2))
    x[:, 1, 0] = 8
    x[(t >= 2.2) & (t < 2.6), 1, 0] = 5
    angles = np.column_stack((3 * t, -2 * t))
    return Recording(t, x, angles, [2, 8], [0, 0], 20., "two")


class TransferTests(unittest.TestCase):
    def test_two_test_trajectories_share_the_same_fit(self):
        fit = fit_robot(55, recording(1, 20, True))
        first = score_robot(fit, recording(2, 10, True), "repeat")
        second = score_robot(fit, recording(3, 10, True), "replication")
        self.assertEqual(first["full_equation"], second["full_equation"])
        self.assertNotEqual(first["full_all"], second["full_all"])
        with self.assertRaisesRegex(ValueError, "another recording"):
            score_robot(fit, recording(1, 20, True), "repeat")

    def test_summary_excludes_missing_exposure(self):
        values = [None, 0., -5., 8.]
        records = [dict(protocol="growth", train_n=8, test_n=30, epde_pair_pct=v) for v in values]
        result, = summarize(records)
        self.assertEqual(result["matched"], 4)
        self.assertEqual(result["scored"], 3)
        self.assertEqual(result["median_gain_pct"], 0)
        self.assertEqual([result[k] for k in ("improved", "tied", "worse")], [1, 1, 1])

    def test_neighbour_spin_has_no_self_edge_and_lag_uses_seconds(self):
        for hz in (25, 50):
            fields, y, masks = observations(pair(hz), warmup=0)
            assert_allclose(y, 0, atol=1e-10)
            assert_allclose(fields["mean_spin"][0], [3, -2])
            for ms in DELAYS:
                key = f"sum_spin_{ms}ms"
                first = round((0.2 + ms / 1000) * hz)
                assert_allclose(fields[key][:first], 0)
                assert_allclose(fields[key][first], [-2, 3])
            self.assertFalse(masks["any_pair"][0, 0])
            self.assertTrue(masks["any_pair"][hz // 2, 0])

    def test_shared_features_are_causal(self):
        rec = pair(50)
        inputs, target, _ = observations(rec, warmup=0)
        rec.angles[121:, 0] += rec.time[121:] - rec.time[120]
        rec.positions[121:, 1, 1] = 15
        other, changed, _ = observations(rec, warmup=0)
        for key in inputs:
            assert_allclose(inputs[key][:21], other[key][:21], err_msg=key)
        self.assertAlmostEqual(changed[20, 0] - target[20, 0], 1)

    def test_known_delayed_term_is_selected(self):
        rng = np.random.default_rng(16)

        def sample():
            names = list(BASE) + [f"{term}_{lag}ms" for term in PAIR for lag in DELAYS]
            features = {name: rng.normal(size=(200, 3)) for name in names}
            y = -0.5 * features["omega"] + 0.3 * features["sum_spin_80ms"]
            return features, y, {}

        laws, ranking = select(sample(), sample())
        self.assertEqual(len(ranking), 61)
        self.assertAlmostEqual(laws["selected"]["sum_spin_80ms"], 0.3)
        self.assertEqual(len(laws["selected"]), len(BASE) + 1)


if __name__ == "__main__":
    unittest.main()
