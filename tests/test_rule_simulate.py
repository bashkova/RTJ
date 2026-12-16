"""Known-trajectory and symmetry checks for autonomous paired comparisons."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.rule import simulate as sim
from rtj.rule.config import CONTACT, D, FPS, H, LAG, MSD_LAGS, RADIUS, WARMUP


def sample():
    t = np.arange(60 * FPS + 1) / FPS
    p = np.zeros((len(t), 3, 2))
    p[:, :, 0] = np.array([-5., 0., 5.]) + np.sin(t)[:, None]
    theta = t[:, None] * [4., -3., 1.]
    return dict(positions=p, angles=theta, sign=np.array([1, -1, 1]),
                valid=np.ones_like(theta, dtype=bool), time=t)


def own():
    return dict(omega=np.array([4., -3., 1.]), kappa=np.full(3, .7), rho=np.full(3, .5),
                sigma_v=np.full(3, 1.5), sigma_spin=np.full(3, .4),
                heading=np.zeros(3), lateral=np.zeros(3))


def response(rule, r, closing, beta, chi, omega):
    radial = rule * (1.5 - r + closing)
    lateral = rule * (np.sin(beta) + .1*chi)
    spin = rule * (.1*np.abs(omega) + .2*chi)
    return radial, lateral, spin


class SimulationTests(unittest.TestCase):
    def test_wrong_fold_and_training_on_test_sizes_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'A').mkdir()
            path = root / 'A' / 'rule.json'
            rule = dict(fold='A', train_series=[1, 2], held_out=3, train_sizes=[2, 3, 4, 5],
                        horizon_s=H, cutoff_diameters=sim.CUTOFF)
            path.write_text(json.dumps(rule), encoding='utf-8')
            self.assertEqual(sim.load_rule(root, 'A'), rule)
            for change in (dict(train_series=[1, 3]), dict(held_out=1),
                           dict(train_sizes=[2, 3, 10]), dict(horizon_s=.4)):
                path.write_text(json.dumps(dict(rule, **change)), encoding='utf-8')
                with self.assertRaises(ValueError):
                    sim.load_rule(root, 'A')

    def test_launch_uses_only_valid_past(self):
        track = sample()
        first = WARMUP + LAG
        track['valid'][first, 1] = False
        start, state = sim.initialise(track)
        self.assertEqual(start, first + LAG + 1)
        assert_allclose(state.omega, [4., -3., 1.])
        track['positions'][start+1:] += 5.
        track['angles'][start+1:] += 2.
        other_start, other = sim.initialise(track)
        self.assertEqual(start, other_start)
        for key in ('pos', 'velocity', 'omega', 'angle'):
            assert_array_equal(getattr(state, key), getattr(other, key))

    def test_mirror_and_two_simultaneous_neighbours(self):
        state = sim.initialise(sample())[1]
        dv, dw = sim.interactions(state, 1., response)
        assert_allclose(dw, [.2, -.2, -.1])
        mirror = np.array([1., -1.])
        reflected = sim.State(state.pos * mirror, -state.angle, state.velocity * mirror,
                              -state.omega, -state.sign)
        reflected_dv, reflected_dw = sim.interactions(reflected, 1., response)
        assert_allclose(reflected_dv, dv * mirror, atol=1e-12)
        assert_allclose(reflected_dw, -dw, atol=1e-12)

    def test_own_drift_respects_instantaneous_heading_and_sign(self):
        state = sim.State(np.array([[-10., 0.], [0., 0.], [10., 0.]]),
                          np.array([0., 0., np.pi/2]), np.zeros((3, 2)),
                          np.array([4., -3., 1.]), np.array([1, -1, 1]))
        laws = dict(own(), heading=np.ones(3), lateral=np.full(3, 2.))
        p, _ = sim.simulate(state, laws, np.zeros((1, 3, 3)))
        assert_allclose((p[1] - p[0]) / H, [[1., 2.], [1., -2.], [-2., 1.]])

    def test_paired_arms_coincide_for_zero_law_and_enforce_geometry(self):
        state = sim.initialise(sample())[1]
        noise = np.random.default_rng(42).standard_normal((300, 3, 3))
        noise[1, 0, 0] = 100.
        p, a = sim.simulate(state, own(), noise)
        q, b = sim.simulate(state, own(), noise, 0., response)
        assert_array_equal(p, q)
        assert_array_equal(a, b)
        self.assertLessEqual(np.linalg.norm(p[1:], axis=-1).max(), RADIUS - D/2 + 1e-9)
        i, j = np.triu_indices(3, 1)
        self.assertGreaterEqual(np.linalg.norm(p[1:, i] - p[1:, j], axis=-1).min(), D-1.00001e-5)
        r, _ = sim.simulate(state, own(), noise, 1., response)
        self.assertGreater(np.max(np.abs(p-r)), .1)

    def test_durations_censor_edges_and_tracking_gaps(self):
        distance = CONTACT * D + np.array([[-1, 0, -1, -1, 0, -1, -1, 0, -1]]).T
        valid = np.ones_like(distance, dtype=bool)
        valid[6] = False
        assert_allclose(sim.durations(distance, valid), [2*H])
        self.assertEqual(len(sim.durations(distance[:, :0], valid[:, :0])), 0)

    def test_distributions_and_motion_at_known_speed(self):
        time = np.arange(301) * H
        p = np.zeros((len(time), 3, 2))
        p[:, :, 0] = time[:, None] * .1
        p[:, :, 1] = [-5., 0., 5.]
        angle = time[:, None] * [4., 1., -2.]
        stats = sim.statistics(p, angle, np.array([1, 1, -1]), np.ones_like(angle, bool))
        assert_allclose(stats['msd', 0], (.1 * np.asarray(MSD_LAGS))**2)
        assert_allclose(stats['pair_distance', 1], 5.)
        self.assertAlmostEqual(stats['pair_distance', -1].mean(), 7.5)
        self.assertAlmostEqual(stats['omega', 0].mean(), 1.)

    def test_check_requires_both_conditions_for_all_replicates(self):
        self.assertEqual(sim.compare([.2, .4], [.5, .5], [.2, .3, .7]), 'pass')
        self.assertEqual(sim.compare([.3], [.3], [.5]), 'fail')
        self.assertEqual(sim.compare([.3], [.4], [.2]), 'fail')
        self.assertEqual(sim.compare([.3], [.4], [np.nan]), 'insufficient')
        self.assertTrue(np.isnan(sim.discrepancy('duration', np.array([]), np.array([.2]))))
        self.assertAlmostEqual(sim.discrepancy('duration', np.array([.2, .6]),
                                              np.array([.4])), .2)


if __name__ == '__main__':
    unittest.main()
