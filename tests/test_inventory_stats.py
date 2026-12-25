"""Diagnostic tests on synthetic observations; no recorded trajectories required."""

import numpy as np
import pandas as pd
import pytest

from rtj.encounters import stats


def _events(count, *, stage=6, series=1, zone='inner', value=0., mu='obs',
            kind='cw+ccw', known=True, side='unknown', outcome='pass', rep=0):
    return pd.DataFrame(dict(
        series=series, n=stage, zone=zone, kind=kind, rep=rep, mu=mu,
        known=known, censored=not known, third=False, outcome=outcome,
        yield_side=side, duration=.4, turn1=0., turn2=0., dv1=value, dv2=value,
        dw1=0., dw2=0., approach=0., vrel=1.,
    ), index=np.arange(count))


def test_permutation_within_series_and_stage_conditioned_on_counts():
    # The unstratified distributions would differ. Within each stage, they coincide.
    target = pd.concat([_events(42, stage=6), _events(2, stage=7, value=50.)])
    reference = pd.concat([_events(2, stage=6), _events(42, stage=7, value=50.)])
    result = stats.compare(target, reference, 'inner', 'cw+ccw')
    assert result['shared_stages'] == 2
    assert result['target_compared'] == result['reference_compared'] == 44
    assert result['statistic'] == pytest.approx(0., abs=1.e-12)
    assert result['p'] == 1.
    reference['series'] = 3
    result = stats.compare(target, reference, 'inner', 'cw+ccw')
    assert result['shared_stages'] == 0
    assert np.isnan(result['p']) and np.isnan(result['rejected'])


def test_distribution_shift_at_equal_mean_and_robot_exchange():
    a = _events(40, value=np.tile([-4., 4.], 20))
    b = _events(80)
    a['dw1'], a['dw2'] = -1., 1.
    b['dw1'], b['dw2'] = -1., 1.
    result = stats.compare(a, b, 'inner', 'cw+ccw')
    assert result['p'] == .001
    assert result['rejected'] == 1
    # The pair contributes once and its ordering has no impact.
    a['dw1'], a['dw2'] = 1., -1.
    assert stats.compare(a, b, 'inner', 'cw+ccw') == result
    a['dv1'], a['dv2'] = 0., 0.
    assert stats.compare(a, b, 'inner', 'cw+ccw')['p'] == 1.


def test_wall_yield_support_does_not_depend_on_known_pass():
    a = _events(30, zone='wall', known=False, side='cw')
    b = _events(500, zone='wall', side='ccw')
    result = stats.compare(a, b, 'wall', 'cw+ccw', 'yield')
    assert result['target_compared'] == 30
    assert result['p'] == .001
    assert np.isnan(stats.compare(a, b, 'wall', 'cw+ccw')['p'])
    a['known'], a['yield_side'], a['outcome'] = True, 'unknown', 'stall'
    assert np.isnan(stats.compare(a, b, 'wall', 'cw+ccw', 'yield')['p'])
    assert stats.compare(a, b, 'wall', 'cw+ccw')['p'] == .001


def test_t7_and_t8_keep_undefined_replicates_and_separate_held_series():
    # Two testable repeats of 100 at mu=.2. One is detected, one agrees.
    events = pd.concat([_events(30), _events(2, stage=2, series=2),
                        _events(600, mu='M0', rep=np.repeat(np.arange(200), 3)),
                        _events(30, mu=.2, value=5., rep=0),
                        _events(30, mu=.2, rep=1), _events(3, mu=.2, rep=2, series=2)])
    t7, t8, tests, m0 = stats.analyze(events)
    assert len(t7) == 7 * 6 and len(m0) == 7 * 6 * 200
    assert len(t8) == 4 * (3 + 6)
    seven = t7.query('zone=="inner" & kind=="cw+ccw"').set_index('scope')
    assert seven.at['all', 'target_complete'] == 32
    assert seven.at['all', 'target_compared'] == 30
    assert seven.at['held_1', 'target_compared'] == 30
    assert seven.at['held_2', 'target_complete'] == 0
    assert seven.at['without_1', 'target_complete'] == 2
    assert seven.at['without_1', 'shared_stages'] == 0
    assert seven.at['all', 'isolated_m0_median'] == 3
    assert seven.at['all', 'angle_0_60_obs'] == 1
    eight = t8.query('zone=="inner" & kind=="cw+ccw"').set_index('mu')
    assert eight.at[.2, 'tested'] == 2
    assert eight.at[.2, 'detected'] == 1
    assert eight.at[.2, 'undefined'] == 98
    assert eight.at[.2, 'rate'] == .01
    assert eight.at[.2, 'rate_if_tested'] == .5
    assert np.isnan(eight.at[0., 'rate'])
    assert len(tests[tests.mu.eq(.2)]) == 900


def test_reject_transfer_data_and_incorrect_wall_categories():
    with pytest.raises(ValueError, match='Unexpected values in n'):
        stats.analyze(_events(3, stage=11))
    with pytest.raises(ValueError, match='yield_side'):
        stats.analyze(_events(3, zone='wall', side='back'))
    with pytest.raises(ValueError, match='Replicate'):
        stats.analyze(_events(8, mu=.2, rep=100))


def test_sampling_without_replacement():
    for k in (1, 2, 6, 8, 11):
        result = stats._sample_sums(np.eye(12), k, np.random.default_rng(42), 4000)
        np.testing.assert_array_equal(result.sum(axis=1), np.full(4000, k))
        assert np.isin(result, [0., 1.]).all()
        assert np.max(np.abs(result.mean(axis=0) - k / 12.)) < .04
