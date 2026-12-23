"""Small tables only, independent of simulation and calibration."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from rtj.collective.agent_trend import _fit, trends


def test_wall_fit_handles_ties_missing_constant_and_intercept():
    q = np.array([[.2, .2, .1, .4, .45], [.1]*5, [.2, .2, .4, .8, 1.]])
    u = np.array([[3., 1., 1., 0., np.nan], [3., 1., 2., 4., 7.], [1.]*5])
    fit = _fit(q, u)
    assert fit['slope'][0] == pytest.approx(np.polyfit(q[0,:4], u[0,:4], 1)[0])
    assert fit['spearman'][0] == pytest.approx(spearmanr(q[0,:4], u[0,:4]).statistic)
    assert np.isnan(fit['slope'][1])
    assert fit['slope'][2] == 0.
    assert np.isnan(fit['spearman'][1:]).all()
    assert np.isnan(_fit(q[:,:0], u[:,:0])['slope']).all()


def _rows():
    observations, samples = [], []
    for s in (1, 2, 3):
        for n in (9, 10, 14, 30, 40):
            stage = dict(n=n, series=s, label=f'S{s}_N{n}')
            q = n/100
            # Outside the declared range, deliberately reverse the trend.
            v = 2-3*q if 10 <= n <= 30 else 100*q
            present = (s, n) != (3, 14)
            observations.append(dict(stage, occ=q, p7_cw=-v, p7_ccw=v if present else np.nan,
                                     mag=v if present else np.nan))
            for arm, slope in [('M0', -2.), ('M1', -3.)]:
                for j in range(25):
                    speed = 3 + slope*2*q
                    if not present:
                        speed_ccw = 20.
                    elif (s, n, j, arm) == (1, 14, 1, 'M0'):
                        speed_ccw = np.nan
                    else:
                        speed_ccw = speed
                    samples.append(dict(stage, fold='A', calibration='population',
                                        arm=arm, j=j, mask='observed', occ=2*q,
                                        p7_cw=-speed, p7_ccw=speed_ccw,
                                        mag=(speed + abs(speed_ccw))/2))
    samples.append(dict(samples[3], mask='complete', p7_cw=99.))
    return pd.DataFrame(samples).sample(frac=1., random_state=5), pd.DataFrame(observations)


def test_paired_trends_use_own_q_signed_currents_and_fixed_observed_support(tmp_path):
    draws, obs = _rows()
    values, bands = trends(draws, obs, tmp_path)
    index = ['arm', 'series', 'metric', 'statistic']
    rows = bands.set_index(index)
    cw = rows.loc[('M0', 0, 'p7_cw', 'slope')]
    assert cw.n_obs == 9
    assert cw.observed == pytest.approx(-3.)
    assert cw.p50 == pytest.approx(-2.)
    assert not cw.covered
    ccw = rows.loc[('M0', 0, 'p7_ccw', 'slope')]
    assert ccw.n_obs == 8
    assert ccw.n_finite == 24 and not ccw.sufficient
    assert ccw.p95 == pytest.approx(-2.)
    assert rows.loc[('M1', 3, 'mag', 'spearman')].n_obs == 2
    assert rows.loc[('M1', 0, 'mag', 'spearman')].p05 == pytest.approx(-1.)
    table = values.set_index(index+['j'])
    v = table.loc[('M1', 1, 'p7_cw', 'slope', 0)]
    assert v.delta_m0 == pytest.approx(-1.)
    assert v.abs_error_delta_m0 == pytest.approx(-1.)
    dropped = table.loc[('M0', 1, 'p7_ccw', 'slope', 1)]
    assert dropped.n_sim == 2 and np.isnan(dropped.value)
    assert dropped.available_value == pytest.approx(-2.)
    assert dropped.available_observed == pytest.approx(-3.)
    assert len(pd.read_csv(tmp_path/'trends.csv')) == 2*4*3*2
    assert len(pd.read_csv(tmp_path/'trend_draws.csv')) == len(bands)*25


def test_duplicate_is_not_an_extra_recording(tmp_path):
    draws, obs = _rows()
    with pytest.raises(ValueError):
        trends(pd.concat([draws,draws]), obs, tmp_path)
