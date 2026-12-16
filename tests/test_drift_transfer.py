"""Checks for the shared, coordinate-independent velocity model."""
from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.local.drift_transfer import closing, fit, rows, score
from rtj.local.spin import Recording


def encounter(hz=50):
    t = np.arange(hz + 1) / hz
    p = np.zeros((len(t), 3, 2))
    p[:, 0, 0] = 2 * t
    p[:, 1, 0] = 6 - t
    p[:, 2, 1] = 17 + t
    phi = t[:, None] * [3, -1, 2]
    return Recording(t, p, phi, [13, 7, 42], [0, 0], 20., "encounter")


class DriftTransferTests(unittest.TestCase):
    def test_velocity_horizon_and_signed_contact(self):
        for hz in (25, 50):
            fields, target, masks = rows(encounter(hz), warmup=0)
            assert_allclose(fields["velocity"], target, atol=1e-12)
            assert_allclose(target[0], [[2, 0], [-1, 0], [0, 1]])
            self.assertFalse(masks["any_pair"][0].any())
            assert_array_equal(masks["pair_only"][-1], [True, True, False])
            assert_allclose(fields["outward"][-1], [[-1, 0], [1, 0], [0, 0]])
            assert_allclose(fields["closing"][-1], 3 * fields["outward"][-1])
            assert_allclose(fields["wall_closing"][-1, 2], [0, -1])
            assert_allclose(fields["turn"][0, 0], np.sin(0.6) * np.array([-np.sin(0.6), np.cos(0.6)]))
        assert_allclose(closing(np.array([1., 1.]), np.array([1., 0.])), 0)

    def test_no_future_inputs(self):
        rec = encounter()
        before, target, masks = rows(rec, warmup=0)
        rec.angles[26:] += 1
        rec.positions[26:, 1] += [1, 2]
        after, changed, new_masks = rows(rec, warmup=0)
        # Forecasts through frame 25 use exactly the same history.
        for term in before:
            assert_allclose(before[term][:16], after[term][:16])
        for key in masks:
            assert_array_equal(masks[key][:16], new_masks[key][:16])
        self.assertFalse(np.allclose(target[15], changed[15]))

    def test_one_frame_gap_excludes_current_position_from_target(self):
        rec = encounter()
        before, target, _ = rows(rec, warmup=0, gap=1)
        rec.positions[10, 0, 0] += 0.1
        after, changed, _ = rows(rec, warmup=0, gap=1)
        self.assertNotEqual(before["velocity"][0, 0, 0], after["velocity"][0, 0, 0])
        assert_allclose(target, changed)
        _, regular, _ = rows(rec, warmup=0)
        self.assertEqual(len(target), len(regular) - 1)
        assert_allclose(target, regular[1:])

    def test_rotation_translation_and_reordering(self):
        rec = encounter()
        order = [2, 0, 1]
        rotation = np.array([[0, -1], [1, 0]])
        center = np.array([1., -2.])
        moved = replace(rec, positions=rec.positions[:, order] @ rotation.T + center,
                        angles=rec.angles[:, order] + np.pi / 2, center=center,
                        robot_ids=rec.robot_ids[order])
        original, _, masks = rows(rec, warmup=0)
        transformed, _, shifted = rows(moved, warmup=0)
        for key, values in original.items():
            assert_allclose(transformed[key], values[:, order] @ rotation.T, atol=1e-12)
        for key, mask in masks.items():
            assert_array_equal(shifted[key], mask[:, order])

    def test_refit_and_empty_regime(self):
        rec = encounter()
        fields, _, _ = rows(rec, warmup=0)
        target = 2 * fields["heading"] + 0.3 * fields["closing"]
        coeff = fit(fields, target, ("heading", "closing"))
        assert_allclose(list(coeff.values()), [2, 0.3])
        zero = {"heading": 0.}
        scores = list(score(rec, {"base": zero, "local": zero}, warmup=0))
        both = next(row for row in scores if row["regime"] == "both")
        self.assertEqual(both["origins"], 0)
        self.assertIsNone(both["gain_pct"])
        self.assertIsNone(both["rmse_local"])
        self.assertAlmostEqual(scores[0]["rmse_base"], np.sqrt(2))


if __name__ == "__main__":
    unittest.main()
