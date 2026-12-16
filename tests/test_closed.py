"""Tests for causal initialisation, model equivalence and the physical constraints."""
from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import pdist

from rtj.local import drift_transfer, shared_spin
from rtj.local.spin import Recording
from rtj.simulation.closed import (D, H, TOL, coefficients, constrain, draw_blocks,
                                   initialise, propose, simulate)
from rtj.simulation.run_closed import forecast_errors


def clip(hz=50):
    t = np.arange(6*hz + 1) / hz
    p = np.zeros((len(t), 4, 2))
    p[:, :, 0] = [16.9, 12.0, 7.0, -4.]
    p[:, :, 1] = np.sin(t[:, None] * [1., 1.7, 2., 2.5])
    angles = t[:, None] * [1., -2., 3., -4.] + 0.1*t[:, None]**2
    return Recording(t, p, angles, [2, 1, 5, 9], [0., 0.], 20., "synthetic")


class ClosedTests(unittest.TestCase):
    def test_exact_agreement_with_both_regression_designs_at_launch(self):
        laws = coefficients()
        for hz in (25, 50):
            rec = clip(hz)
            state = initialise(rec, 4*hz)
            move, _, _ = drift_transfer.rows(rec)
            spin, _, _ = shared_spin.observations(rec)
            for name in ("local", "base"):
                v, w = propose(state.pos, state.velocity, state.angles[-1], state.angles[-2],
                               state.omega, (state.angles[-1] - state.angles[0])/2,
                               state.radius, laws[name], laws["spin"])
                expected = sum(c * move[k][round(1.8*hz)] for k, c in laws[name].items())
                dw = sum(c * spin[k][0] for k, c in laws["spin"].items())
                assert_allclose(v, expected, atol=1e-12)
                assert_allclose(w, state.omega + dw, atol=1e-12)

    def test_future_changes_neither_initial_state_nor_simulation(self):
        rec = clip()
        start = 200
        first = simulate(initialise(rec, start), 55, coefficients())
        rec.positions[start+1:] *= -1
        rec.angles[start+1:] += 5
        second = simulate(initialise(rec, start), 55, coefficients())
        assert_array_equal(first.pos, second.pos)
        assert_array_equal(first.angle, second.angle)
        with self.assertRaises(ValueError):
            initialise(rec, 80)
        with self.assertRaises(ValueError):
            coefficients(16)
        self.assertNotEqual(coefficients(2), coefficients(3))

    def test_disk_projection_handles_simultaneous_wall_and_pair(self):
        points = np.array([[19., 0.], [15., 0.], [10.5, 0.], [10.5, 4.]])
        result = constrain(points, 20)
        self.assertLessEqual(np.linalg.norm(result, axis=1).max(), 20 - D/2 + TOL)
        self.assertGreaterEqual(pdist(result).min(), D - TOL)
        assert_allclose(result, constrain(result, 20), atol=TOL)
        with self.assertRaisesRegex(ValueError, "Coincident"):
            constrain(np.zeros((2, 2)), 20)

    def test_simulated_motion_is_equivariant_and_bounded(self):
        rec = clip()
        order = [2, 0, 3, 1]
        rotation = np.array([[0., -1.], [1., 0.]])
        moved = replace(rec, positions=rec.positions[:, order] @ rotation.T + [4., 1.],
                        center=[4., 1.], angles=rec.angles[:, order] + np.pi/2,
                        robot_ids=rec.robot_ids[order])
        rnd = np.random.default_rng(42).normal(size=(45, 4, 3))
        first = simulate(initialise(rec, 200), 45, coefficients(), innovations=rnd)
        second = simulate(initialise(moved, 200), 45, coefficients(), innovations=rnd[:, order])
        assert_allclose(first.pos[:, order] @ rotation.T, second.pos, atol=1e-8)
        assert_allclose(first.angle[:, order] + np.pi/2, second.angle, atol=1e-8)
        self.assertGreaterEqual(min(pdist(p).min() for p in first.pos[1:]), D - TOL)
        self.assertLessEqual(np.linalg.norm(first.pos[1:], axis=-1).max(), 20 - D/2 + TOL)

    def test_residual_blocks_stay_on_one_track_at_the_model_stride(self):
        t, i = np.indices((130, 4))
        pool = np.stack((t, i, 1000*i + t), axis=-1).astype(float)
        sample = draw_blocks(pool, 23, 8, 42)
        self.assertEqual(sample.shape, (23, 8, 3))
        assert_array_equal(sample, draw_blocks(pool, 23, 8, 42))
        for part in (sample[:10], sample[10:20], sample[20:]):
            assert_allclose(np.diff(part[:, :, 0], axis=0), 10)
            assert_allclose(np.diff(part[:, :, 1], axis=0), 0)
        rotated = draw_blocks(pool, 23, 8, 42, rotate=True)
        assert_allclose(rotated[:, :, 2], sample[:, :, 2])
        assert_allclose(np.linalg.norm(rotated[:, :, :2], axis=-1),
                        np.linalg.norm(sample[:, :, :2], axis=-1))

    def test_fixed_spin_and_identical_paths(self):
        initial = initialise(clip(), 200)
        result = simulate(initial, 250, coefficients(), fixed_spin=True)
        assert_allclose(result.angle[-1] - result.angle[0],
                        250 * H * (initial.angles[-1] - initial.angles[0])/2)
        errors = forecast_errors(result, result)
        self.assertIsNone(errors["first_diameter_s"])
        self.assertEqual(errors["rmse_50s_cm"], 0)

    def test_anchored_spin_keeps_the_reference_but_responds_to_innovations(self):
        state = initialise(clip(), 200)
        laws = coefficients()
        laws["spin"] = dict(omega=-1., mean_spin=1., wall_omega=0., wall_mean=0., wall_sin=0.)
        noise = np.zeros((3, 4, 3))
        noise[0, :, 2] = 0.4
        path = simulate(state, 3, laws, anchored=True, innovations=noise)
        reference = (state.angles[-1] - state.angles[0]) / 2
        assert_allclose(np.diff(path.angle, axis=0)/H, reference + noise[:, :, 2])
        with self.assertRaises(ValueError):
            simulate(state, 3, laws, fixed_spin=True, anchored=True)


if __name__ == "__main__":
    unittest.main()
