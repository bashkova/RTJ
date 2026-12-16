"""Diagnostic tests with made-up visits, no external recordings or EPDE search."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from rtj.rule import checks


def visits(shifted=False):
    data = []
    for series in (1, 2, 3):
        for chi in (-1, 1):
            for event in range(6):
                label = 100*series + 10*(chi+1) + event
                for r in (.8, 1.03, 1.7):
                    signal = 0. if shifted or r >= 1.5 else series
                    data.append(dict(series=series, n=3, chi=chi, r=r, isolated=1,
                                     at_wall=0, block=label,
                                     encounter_id=label if r < 1.1 else -1,
                                     res_radial=signal, res_tangential=0., res_spin=0.))
    return pd.DataFrame(data)


class RuleCheckTests(unittest.TestCase):
    def test_equal_weight_for_encounters(self):
        # The two visits have slopes 1 and 3. Duplicating frames in one visit
        # does not change the estimate or the bootstrap interval.
        a = checks.slope(np.ones(2), [1, 3], [0, 1], np.random.default_rng(42))
        b = checks.slope(np.ones(12), [1]*11 + [3], [0]*11 + [1], np.random.default_rng(42))
        assert_allclose(a, [2, 1, 3, 2])
        assert_allclose(b, a)
        x = np.array([[3., 4.], [1., 2.], [-1., 2.]])
        assert_allclose(checks.slope(x, 2*x, [1, 2, 3], np.random.default_rng(1)),
                        [2, 2, 2, 3])

    def test_unidentified_coefficients_not_passed(self):
        for x in [np.zeros(2), np.zeros(0)]:
            s = checks.slope(x, x, np.arange(len(x)), np.random.default_rng(42))
            self.assertTrue(np.isnan(s[:3]).all())
        self.assertIsNone(checks._common([[1, 2], [np.nan, 3]]))
        self.assertFalse(checks._common([[1, 2], [2, 3], [2.5, 5]]))

    def test_held_out_and_training_controls_are_separate(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            visits().to_csv(folder / 'encounters.csv', index=False)
            visits(True).to_csv(folder / 'shifted.csv', index=False)
            self.assertTrue(checks.preliminary(folder, training=True))
            self.assertFalse((folder/'checks.csv').exists())
            self.assertTrue(checks.preliminary(folder))
            for prefix, expect in [('', 3.), ('train_', 1.5)]:
                control = pd.read_csv(folder / (prefix + 'control.csv'))
                group = control.query('fold == "A" & component == "radial" & chi == -1')
                main = group.loc[group.source == 'real'].iloc[0]
                self.assertAlmostEqual(main.value, expect)
                matched = group.loc[group.source == 'real_matched'].iloc[0]
                self.assertEqual(main.rows, 2*matched.rows)
            outcome = pd.read_csv(folder/'checks.csv')
            self.assertTrue(outcome.query('check == 1').passed.eq('pass').all())
            self.assertTrue(outcome.query('check == 5 & component == "spin"').passed.eq('fail').all())
            shifted = visits(True)
            shifted.loc[shifted.r < .99, 'res_radial'] = 1.
            shifted.to_csv(folder / 'shifted.csv', index=False)
            # Removing impossible overlaps in a sensitivity check must not replace the primary result.
            self.assertFalse(checks.preliminary(folder))
            results = pd.read_csv(folder/'control.csv').query('component == "radial"')
            self.assertTrue(results.loc[results.source == 'shifted_matched', 'includes_zero'].all())
            self.assertFalse(results.loc[results.source == 'shifted', 'includes_zero'].any())

    def test_frozen_predictions_use_only_the_excluded_series(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            frame = visits()
            frame['visit'] = frame.encounter_id
            frame['robot'] = frame['sign'] = np.where(frame.encounter_id % 2, -1, 1)
            frame['frame'] = np.arange(len(frame))
            frame['n_near'] = 1
            frame['omega'] = 4.
            frame['ux'] = 1.
            frame['beta'] = frame['closing'] = frame['uy'] = frame['dy'] = 0.
            frame['dx'] = frame.res_radial
            frame.to_csv(folder / 'encounters.csv', index=False)
            visits(True).to_csv(folder / 'shifted.csv', index=False)
            law = {comp: dict(terms=['const'], coef=[1.], ci=[[-.1, 3.]], stable=True)
                   for comp in checks.COMPONENTS}
            text = json.dumps({'groups': {'1': law, '-1': law}})
            for fold in checks.FOLDS:
                (folder / fold).mkdir()
                (folder / fold / 'rule.json').write_text(text, encoding='utf-8')
            self.assertFalse(checks.run(folder))
            rows = pd.read_csv(folder / 'checks.csv')
            self.assertEqual(set(rows['check']), set(range(1, 7)))
            for fold, (_, test) in checks.FOLDS.items():
                self.assertEqual((folder / fold / 'rule.json').read_text(encoding='utf-8'), text)
                part = rows[(rows.fold == fold) & (rows['check'] == 2) &
                            (rows.component == 'radial') & (rows.n == '3')]
                self.assertEqual(len(part), 2)
                assert_allclose(part.value, test)
                self.assertTrue(part.passed.eq('pass' if test == 1 else 'fail').all())
            self.assertTrue(rows[rows['check'] == 4].passed.eq('insufficient').all())

    def test_two_neighbours_are_summed_once_with_correct_chirality(self):
        # With s=-1 and u=(1,0) we obtain (2,-3); u=(0,1) gives (3,2).
        frame = pd.DataFrame(dict(series=3, n=10, robot=2, frame=21, sign=-1,
                                  ux=[1., 0.], uy=[0., 1.], r=1.04,
                                  chi=[1, -1], dx=5., dy=-1., res_spin=.8))
        table = checks._multi_predictions(frame, (np.full(2, 2.), np.full(2, 3.), np.full(2, .4)))
        self.assertEqual(len(table), 1)
        assert_allclose(table[['pred_x', 'pred_y', 'pred_spin']].to_numpy(), [[5., -1., .8]])
        assert_allclose(table[['same', 'different']].to_numpy(), [[1, 1]])

    def test_repeatability_requires_common_structure_and_intervals(self):
        def law(terms, ci):
            return {'groups': {'1': {'spin': dict(terms=terms, ci=ci, stable=True)}}}
        rules = {'A': law(['const'], [[-2, 1]]), 'B': law(['const'], [[-1, 3]]),
                 'C': law(['const'], [[0, 4]])}
        score = lambda: checks._replicate('A', 1, 'spin', rules)['passed']
        self.assertEqual(score(), 'pass')
        rules['C'] = law(['const'], [[2, 4]])
        self.assertEqual(score(), 'fail')
        rules['C'] = law(['gap'], [[0, 4]])
        self.assertEqual(score(), 'fail')


if __name__ == '__main__':
    unittest.main()
