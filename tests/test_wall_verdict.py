"""Synthetic decision cases for the PWM 20 growth-series protocol."""
import numpy as np
import pandas as pd
import pytest

from rtj.contact.verdict import verdict


YES, NO, UNKNOWN = 'есть', 'нет', 'не определено'


def examples():
    # By construction S1, S2, S3 have exactly the signatures H1, H2, H3.
    return pd.DataFrame([
        dict(series=series, spin=spin, c=c, c_lo=c-.04, c_hi=c+.04,
             perm_lo=-.05, perm_hi=.05, slope_same_lo=-2., slope_same_hi=-.1,
             slope_other_lo=-1., slope_other_hi=-.01, r_same_lo=r-.05,
             r_same_hi=r+.05, r_diff_lo=-.3, r_diff_hi=-.01)
        for series, c, r in [(1, -.2, 1.), (2, 0., 1.), (3, .2, .8)]
        for spin in ('all', 'cw', 'ccw')
    ])


def test_separate_series_order_and_external_exclusion():
    data = examples()
    data = pd.concat([data, data.assign(series=4), data.assign(series=5)])
    out = verdict(data.sample(frac=1, random_state=5), True)
    assert out.series.tolist() == [1, 2, 3]
    assert out[['H1', 'H2', 'H3']].values.tolist() == [
        [YES, NO, NO], [NO, YES, NO], [NO, NO, YES]]


def test_no_manual_check_withholds_only_rotation_signatures():
    out = verdict(examples(), False)
    assert (out[['r_equiv', 'r_drop', 'r_diff_negative']] == UNKNOWN).all().all()
    assert out[['H1', 'H2', 'H3']].values.tolist() == [
        [UNKNOWN, NO, NO], [NO, UNKNOWN, NO], [NO, NO, UNKNOWN]]
    assert out.c_negative.iloc[0] == YES and out.c_positive.iloc[2] == YES


def test_permutation_uses_point_estimate_strictly_outside_matching_edge():
    data = examples()
    data.loc[0, 'perm_lo'] = -.2
    data.loc[6, 'perm_hi'] = .19  # Inside the CI for C, below the point estimate.
    out = verdict(data, True)
    assert out.perm_negative.iloc[0] == out.H1.iloc[0] == NO
    assert out.perm_positive.iloc[2] == out.H3.iloc[2] == YES
    data.loc[6, 'perm_hi'] = np.nan
    assert verdict(data, True).H3.iloc[2] == UNKNOWN


def test_h2_both_spins_must_be_equivalent_without_permutation_gate():
    data = examples()
    data.loc[3, ['perm_lo', 'perm_hi']] = np.nan
    data.loc[4, ['c_lo', 'c_hi']] = [-.10, .10]
    assert verdict(data, True).H2.iloc[1] == YES
    data.loc[5, 'c_hi'] = .13
    out = verdict(data, True)
    assert out.c_equiv_ccw.iloc[1] == out.H2.iloc[1] == UNKNOWN
    data.loc[5, 'c_lo'] = .11
    assert verdict(data, False).H2.iloc[1] == NO


@pytest.mark.parametrize('field', ['slope_same', 'slope_other'])
def test_slope_must_be_strictly_negative(field):
    data = examples()
    data.loc[3, field + '_hi'] = 0.
    assert verdict(data, True).H2.iloc[1] == UNKNOWN
    data.loc[3, [field + '_lo', field + '_hi']] = [0., .4]
    assert verdict(data, False).H2.iloc[1] == NO


def test_boundary_or_incomplete_interval_is_inconclusive():
    data = examples()
    data.loc[0, 'c_hi'] = -.10
    data.loc[3, 'r_same_lo'] = np.nan
    data.loc[6, 'c_lo'] = .10
    out = verdict(data, True)
    assert out.H1.iloc[0] == out.H2.iloc[1] == out.H3.iloc[2] == UNKNOWN


def test_rotation_requires_full_equivalence_or_both_h3_inequalities():
    data = examples()
    data.loc[0, ['r_same_lo', 'r_same_hi']] = [.9, 1.1]
    data.loc[3, ['r_same_lo', 'r_same_hi']] = [.89, .95]
    data.loc[6, 'r_diff_hi'] = .01
    out = verdict(data, True)
    assert out.H1.iloc[0] == YES
    assert out.H2.iloc[1] == out.H3.iloc[2] == UNKNOWN
    data.loc[6, ['r_diff_lo', 'r_diff_hi']] = [.01, .1]
    assert verdict(data, True).H3.iloc[2] == NO
    data.loc[6, ['r_same_lo', 'r_same_hi', 'r_diff_hi']] = [.9, .92, .1]
    assert verdict(data, True).r_drop.iloc[2] == NO
