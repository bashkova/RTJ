"""Trajectory-level recovery, training isolation and encounter-level uncertainty."""
from importlib.util import find_spec
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd

from rtj.rule import config, encounters, search
from rtj.rule.epde_response import encode_response


def synthetic(alpha):
    """Two centres following v_i(t + H) = alpha * (cutoff - r) * u_i exactly."""
    frames = np.arange(280)
    time = frames / config.FPS
    records = []
    for series in range(1, 7):
        pair = 1 if series % 2 == 0 else -1
        signs = np.array([-1, -pair])
        q = 1 - 2*config.H*alpha/config.D
        t = np.maximum(0, frames - config.WARMUP) / config.LAG
        r = config.CUTOFF - (.5 - .005*series) * q ** t
        pos = np.zeros((len(frames), 2, 2))
        pos[:, :, 0] = r[:, None] * config.D * [.5, -.5]
        omega = signs * (3 + series*.2)
        track = dict(positions=pos, angles=time[:, None]*omega, time=time, sign=signs,
                     robot_ids=np.arange(2), n=2, series=series,
                     valid=np.ones((len(frames), 2), dtype=bool))
        own = dict(rho=np.zeros(2), omega=omega, kappa=np.zeros(2))
        records.append(encounters.table(track, own))
    return pd.concat(records).sort_values([*search.GROUP_KEYS, 'frame']).reset_index(drop=True)


class SearchTests(unittest.TestCase):
    def test_exact_origin_encoding_for_unequal_lengths(self):
        for size in (3, 10, 125):
            y = np.arange(size, dtype=float) ** 2
            t, z = encode_response(y, 125)
            assert_allclose((z[125:] - z[:-125]) / (t[125:] - t[:-125]), y)
            assert_allclose(t[125:] - t[:-125], config.H)
            assert_array_equal(z[:-125], np.zeros(size))

    def test_leave_whole_stages_out(self):
        frame = synthetic(2.)
        for fold, (train, test) in config.FOLDS.items():
            selected = search.training_rows(frame, fold)
            self.assertEqual(set(selected.series), set(train))
            changed = frame.copy()
            changed.loc[changed.series == test, 'res_radial'] *= -100
            pd.testing.assert_frame_equal(selected, search.training_rows(changed, fold))
        with self.assertRaises(ValueError):
            search.training_rows(frame, 'A', (2, 10))

    def test_zero_on_noninteracting_trajectories(self):
        frame = synthetic(0.)
        records = list(frame.groupby(list(search.GROUP_KEYS)).indices.values())
        for component in search.COMPONENTS:
            y = frame['res_' + component].to_numpy()
            assert_allclose(y, 0., atol=1e-12)
            front = search.forward_front(records, y, search._predictors(frame), 42)
            for pair in (-1, 1):
                fit, _ = search.select(frame, component, pair, {42: front})
                self.assertEqual(fit['terms'], [])
                self.assertEqual(fit['coef'], [])

    def test_mirrored_rule_gates_and_cutoff(self):
        rules = {}
        for pair in (-1, 1):
            rules[str(pair)] = {name: dict(terms=['gap', 'closing', 'sin_beta', 'abs_omega'],
                                          coef=[1, 2, 1, pair]) for name in search.COMPONENTS}
        pred = search.apply_rule({'groups': rules}, [1., 1.2, 1.5], 2., np.pi/2, [1, -1, 1], -3.)
        for value in pred:
            assert_allclose(value, [8.5, 2.3, 0.])

    def test_duplicate_all_frames_preserves_bootstrap(self):
        cluster = np.repeat(np.arange(20), 8)
        x = np.column_stack((np.ones(len(cluster)), cluster))
        y = 2. - cluster + .5 * (cluster % 3)
        beta, ci = search.fit_interval(x, y, cluster)
        b2, ci2 = search.fit_interval(np.tile(x, (2, 1)), np.tile(y, 2), np.tile(cluster, 2))
        assert_allclose(beta, b2)
        assert_allclose(ci, ci2)

    @unittest.skipUnless(find_spec('epde'), 'EPDE is required for the forward discovery test')
    def test_real_epde_recovers_known_radial_law(self):
        frame = synthetic(2.)
        idx = list(frame.groupby(list(search.GROUP_KEYS)).indices.values())
        predictors = search._predictors(frame)
        y = frame.res_radial.to_numpy()
        assert_allclose(y, 2.*(config.CUTOFF - frame.r), atol=1e-12)
        fronts = {seed: search.forward_front(idx, y, predictors, seed) for seed in config.SEEDS}
        for pair in (-1, 1):
            fit, _ = search.select(frame, 'radial', pair, fronts)
            self.assertTrue(fit['stable'])
            self.assertEqual(fit['terms'], ['gap'])
            assert_allclose(fit['coef'], [2.], atol=1e-10)


if __name__ == '__main__':
    unittest.main()
