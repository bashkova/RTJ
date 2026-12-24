import numpy as np
import pandas as pd
import pytest

from rtj.contact.summaries import METRICS, limits, record_limits, series_limits, profiles


def example():
    records = []
    nulls = []
    for lab, c, freq in [('a', .25, 100), ('b', .75, 20), ('c', np.nan, 0), ('d', .5, 200)]:
        row = dict(series=1, spin='all', variant='primary', n=ord(lab), label=lab,
                   n_used=freq, n_cells=int(freq > 0), n_wall_valid=90, n_wall_possible=100)
        records.append(dict(row, **{m: c for m in METRICS}))
        dist = np.full(1000, -1. if lab == 'a' else 2.)
        if lab == 'a':
            dist[:50] = np.nan
        if lab == 'c':
            dist[:] = np.nan
        nulls.append(pd.DataFrame(dict(row, draw=np.arange(1000), c=dist, kind='perm')))
    return pd.DataFrame(records), pd.concat(nulls, ignore_index=True)


def test_equal_observed_support_and_missing_permutations():
    rows, nulls = example()
    out, draws = series_limits(rows, nulls)
    x = out.iloc[0]
    assert x.c_n == 3 and x.c == .5 and x.perm_n == 950
    assert x.perm_lo == x.perm_hi == 1.
    assert x.loss == pytest.approx(.1)
    assert np.isnan(draws.perm.iloc[0]) and draws.perm.iloc[50] == 1.
    assert out.iloc[1:].c.isna().all() and (out.iloc[1:].perm_n == 0).all()
    assert x.c_lo <= .5 <= x.c_hi
    nulls.loc[(nulls.label == 'b') & (nulls.draw == 90), 'c'] = np.nan
    x = series_limits(rows, nulls)[0].iloc[0]
    assert x.perm_n == 949 and np.isnan(x.perm_lo)


def test_minimum_records_and_repeats():
    rows, nulls = example()
    x = series_limits(rows.iloc[:2], nulls)[0].iloc[0]
    assert x.c == .5 and x.c_n == 2 and np.isnan(x.c_lo)
    assert limits([np.nan]*1000)[0] == 0
    nulls['kind'] = 'block'
    x = record_limits(rows, nulls)
    assert x.iloc[0].block_n == 950 and x.iloc[0].c_hi == -1.
    assert x.perm_lo.isna().all()


def test_descriptive_uses_all_wall_steps_and_conditions_on_front():
    x = pd.DataFrame(dict(series=1, label='a', n=16, variant='primary',
                          spin=-1, qbin=3, q=.35, contact=[False, True, True, True],
                          front=['none', 'same', 'other', 'mixed'], u=[-1., 1., 2., 2.]))
    y = profiles(x)
    assert list(y.spin) == ['all', 'cw']
    assert y.iloc[0].u_free == -1. and y.iloc[0].mean_abs_u == 1.5
    assert y.iloc[0].other_fraction == .5
