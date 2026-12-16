"""Small synthetic checks for transfer with a directional wall response."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.local import drift_transfer as drift
from rtj.local.spin import Recording
from rtj.simulation.closed import coefficients, initialise, propose
from rtj.simulation.wall import attenuate, estimate_gain
from rtj.simulation.wall_transfer import autonomous, directional, predict, regimes, score


def sample():
    t = np.arange(53 * 25 + 1) / 25
    pos = np.zeros((len(t), 4, 2))
    pos[:, :, 0] = [17., 12., 7., -17.]
    pos[:, :, 1] = .25 * np.sin(t[:, None] * [1., 1.7, 2., 2.5])
    return Recording(t, pos, t[:, None] * [1., -2., 3., -4.], [1, 2, 3, 4], [0., 0.], 20., "demo")


def variants():
    return {f'wall{n}': dict(local=dict(coefficients(n)['local'], wall=0., wall_closing=0.,
                                        outward_gain=.4), spin=coefficients(n)['spin'])
            for n in (2, 3)}


class WallTests(unittest.TestCase):
    def test_only_motion_towards_the_wall_changes(self):
        v = np.array([[3., 4.], [-3., 4.], [3., 4.], [4., -3.]])
        inward = np.array([[-1., 0.], [-1., 0.], [0., 0.], [0., 1.]])
        truth = [[1.5, 4.], [-3., 4.], [3., 4.], [4., -1.5]]
        assert_allclose(attenuate(v, inward, .5), truth)
        self.assertAlmostEqual(estimate_gain(v, truth, inward), .5)
        self.assertEqual(estimate_gain(v, -v, inward), 0.)
        self.assertEqual(estimate_gain(v, 2*v, inward), 1.)
        with self.assertRaises(ValueError):
            estimate_gain(v, truth, np.zeros_like(v))
        with self.assertRaises(ValueError):
            attenuate(v, inward, 1.5)

    def test_fit_does_not_mutate_shared_terms(self):
        fields = dict(velocity=np.array([[4., 1.]]), wall=np.array([[-1., 0.]]),
                      wall_closing=np.array([[-4., 0.]]))
        move = dict(velocity=1., wall=1., wall_closing=.3)
        new, count = directional(fields, [[1., 1.]], move)
        self.assertEqual(count, 1)
        self.assertEqual(move['wall'], 1.)
        self.assertEqual(new, dict(velocity=1., wall=0., wall_closing=0., outward_gain=.25))
        assert_allclose(predict(fields, new), [[1., 1.]])

    def test_four_disjoint_cases_and_controls(self):
        arrays = regimes(np.array([False, False, True, True]), np.array([0, 1, 0, 2]))
        assert_array_equal(np.stack(list(arrays.values())[:4]), np.eye(4))
        rows = {(r['regime'], r['model']): r for r in score(sample(), variants())}
        for n in (2, 3):
            for regime in ('wall_alone', 'one'):
                self.assertAlmostEqual(rows[regime, f'wall{n}']['rmse'],
                                       rows[regime, f'nearest{n}']['rmse'])
            self.assertAlmostEqual(rows['away', f'wall{n}']['rmse'],
                                   rows['away', f'no_wall{n}']['rmse'])
            r = rows['wall', f'wall{n}']
            self.assertAlmostEqual(r['rmse']**2, r['radial_rmse']**2 + r['tangent_rmse']**2)

    def test_fit_and_simulator_agree_with_wall_and_neighbours(self):
        rec = sample()
        initial = initialise(rec, 50)
        fields, _, _ = drift.rows(rec, 0.)
        for model in variants().values():
            v, _ = propose(initial.pos, initial.velocity, initial.angles[-1], initial.angles[-2],
                           initial.omega, (initial.angles[-1]-initial.angles[0])/2,
                           initial.radius, model['local'], model['spin'])
            assert_allclose(v, predict(fields, model['local'])[45], atol=1e-12)

    def test_autonomous_runs_do_not_read_future_positions(self):
        rec = sample()
        _, paths = autonomous(rec, variants(), 0)
        rec.positions[51:, :, 1] += .5
        rec.angles[51:] += .25
        _, altered = autonomous(rec, variants(), 0)
        for k in paths:
            self.assertEqual(np.array_equal(paths[k], altered[k]), 'observed' not in k)
        with self.assertRaises(ValueError):
            autonomous(rec, variants(), 1)
