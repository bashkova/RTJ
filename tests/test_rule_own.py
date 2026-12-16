"""Free motion uses only eligible origins and shares vector coefficients across axes."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.rule import own
from rtj.rule.config import FPS, H, LAG, OWN_MIN, SEEDS, WARMUP


class OwnTests(unittest.TestCase):
    def test_linear_laws_and_mirror(self):
        rng = np.random.default_rng(42)
        angle = rng.uniform(-np.pi, np.pi, size=240)
        h = np.column_stack((np.cos(angle), np.sin(angle)))
        lateral = h[:, ::-1] * [-1., 1.]
        v = rng.normal(size=h.shape)
        target = .6 * v + 1.5 * h - .7 * lateral
        w = rng.normal(3., .2, len(v))
        future = w + .8 * (3.4 - w)
        samples = np.column_stack((np.arange(len(v)), v, target, w, future, h, lateral))
        a = own._calibrate(samples)
        assert_allclose([a[k] for k in own.PARAMETERS], [3.4, .8, .6, 1.5, -.7, 0., 0.],
                        atol=1e-12)
        assert_allclose(own._residuals(samples, a)[:, 1:], 0., atol=1e-12)
        # Both signed angular windows and the signed transverse vector already
        # incorporate the change of chirality in the mirrored coordinate system.
        samples[:, [2, 4, 8, 10]] *= -1
        b = own._calibrate(samples)
        assert_allclose([a[k] for k in own.PARAMETERS], [b[k] for k in own.PARAMETERS], atol=1e-12)

    def test_width_time_and_free_masks(self):
        t = np.arange(WARMUP + 100) / FPS
        p = np.zeros((len(t), 2, 2))
        p[:, 0, 0] = 2 * t
        p[:, 1, 0] = -12
        pos = WARMUP + 2 * LAG
        p[pos, 1] = p[pos, 0] - [2., 0.]
        p[pos + 1, 0] = [17., 0.]
        track = dict(positions=p, time=t, angles=t[:, None] * [3., -2.],
                     sign=[1, -1], robot_ids=[1, 2], valid=np.ones(p.shape[:2], dtype=bool))
        bad = pos + 4 * LAG
        track['valid'][bad, 0] = False
        track['valid'][bad + 2 * LAG, 1] = False
        (_, _, one), (_, _, two) = own._free_samples(track)
        accepted = np.arange(WARMUP + LAG, len(t) - LAG)
        rejected = [pos, pos+1, *range(bad-LAG, bad+LAG+1), bad+2*LAG]
        assert_array_equal(one[:, 0], np.setdiff1d(accepted, rejected))
        assert_allclose(one[0, 1:7], [2., 0., 2., 0., 3., 3.], atol=1e-12)
        assert_allclose(two[0, 5:7], [2., 2.], atol=1e-12)

    def test_small_groups_do_not_borrow_other_stages(self):
        empty = np.zeros((0, 11))
        current = {7: (1, empty), 8: (-1, np.ones((OWN_MIN, 11)))}
        other = {7: (-1, np.full((OWN_MIN, 11), 2.))}
        source, x = own._pool(current, 2, 7, [other])
        self.assertEqual(source, 'stage_pool')
        assert_allclose(x, 1.)
        source, x = own._pool(current, 30, 7, [other])
        self.assertEqual(source, 'small_same_id')
        assert_allclose(x, 2.)
        source, _ = own._pool(current, 30, 7, [current])
        self.assertEqual(source, 'small_series_pool')
        source, _ = own._pool(current, 2, 8, [other])
        self.assertEqual(source, 'individual')
        with self.assertRaises(ValueError):
            own._pool({7: (1, empty)}, 2, 7, [other])

    def test_parameter_lookup_matches_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            keys = ','.join(own.PARAMETERS)
            body = ('series,n,robot,' + keys + '\n' +
                    '1,2,7,-4,.5,.5,.2,.3,.4,.5\n' +
                    '1,2,8,2,.4,.3,.3,.4,.6,.7\n')
            (Path(folder) / 'own_params.csv').write_text(body, encoding='utf-8')
            result = own.params(folder, 1, 2, [8, 7])
            assert_allclose(result['omega'], [2., -4.])
            assert_allclose(result['heading'], [.3, .2])
            with self.assertRaises(ValueError):
                own.params(folder, 1, 2, [8, 9])

    def test_single_trace_forward_measurement_has_correct_units(self):
        t = np.arange(6*FPS) / FPS
        data = dict(time=t, positions=np.column_stack((t, -2*t)), angles=-3*t)
        time, lag, systems = own._traces(data)
        self.assertEqual(lag, LAG)
        self.assertAlmostEqual(time[lag] - time[0], H)
        assert_allclose(systems['omega'][0][0], 3.)
        assert_allclose(systems['velocity'][0][0], 1.)
        assert_allclose(systems['velocity'][1][0], -2.)
        assert_allclose(systems['velocity'][2][0], -1.)
        assert_allclose(systems['velocity'][3][0], 2.)

    def test_consensus_counts_trajectories_not_seeds(self):
        def vote(term, stable):
            return {'omega': dict(stable=stable, by_seed={str(SEEDS[0]): {'selected': [term]}})}
        a, b = vote('omega', True), vote('along', True)
        self.assertEqual(own._consensus([a, b, a], 'omega'), ['omega'])
        self.assertIsNone(own._consensus([a, b, vote('omega', False)], 'omega'))


if __name__ == '__main__':
    unittest.main()
