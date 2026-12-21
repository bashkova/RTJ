"""Synthetic envelope tables exercising the registered stage 3 decision."""
import numpy as np
import pandas as pd
import pytest

from rtj.collective.agent_coverage import coverage


def example():
    rows = []
    for fold in 'ABC':
        for s in range(1, 6):
            for n in (range(1, 31) if s <= 3 else [40]):
                for mask in (['observed'] if s <= 3 else ['observed', 'complete', 'random', 'fast']):
                    for key in ['p4', 'occ', 'p7_cw', 'p7_ccw', 'mag']:
                        missing = (s == 3 and n == 14 and key in ('p7_ccw', 'mag'))
                        rows.append(dict(fold=fold, series=s, n=n, mask=mask, metric=key,
                                         obs=np.nan if missing else .5, lo=.5, median=.6, hi=.7,
                                         n_finite=50, covered=np.nan if missing else 1))
    frame = pd.DataFrame(rows)
    base = frame.copy()
    # Reference misses all test P4 cells and covers all wall metrics.
    fail = base.metric.eq('p4') & base.n.ge(3)
    base.loc[fail, ['lo', 'covered']] = [.55, 0]
    return pd.concat([df.assign(arm=arm, calibration=cal)
                      for cal in ['population', 'personal']
                      for df, arm in [(base, 'M0'), (frame, 'M1')]], ignore_index=True)


def test_primary_original_held_and_external_denominators(tmp_path):
    env = example()
    k6 = coverage(env, tmp_path)
    assert len(k6) == 12
    assert (k6.cells == 251).all() and (k6.total == 250).all()
    assert (k6.baseline == 182/250).all()
    assert k6.k6_all.equals((k6.calibration == 'population') & (k6.arm == 'M1'))
    stats = pd.read_csv(tmp_path/'coverage.csv')
    assert (stats[stats.subset == 'original'].total == 193).all()
    held = stats[stats.subset == 'held']
    assert (held.total == 84 - (held.fold == 'A').astype(int)).all()
    assert (stats[stats.subset == 'gate'].total == 2).all()
    assert (stats[stats.subset == 'training'].total == 26).all()
    external = stats[stats.subset == 'external']
    assert (external.total == 8).all() and len(external) == 12*4
    by_series = pd.read_csv(tmp_path/'coverage_series.csv')
    p = by_series[(by_series.subset == 'primary') & (by_series.fold == 'A')]
    assert (p.total == 80+10*(p.series == 3)).all()
    pairs = pd.read_csv(tmp_path/'coverage_joint.csv')
    p = pairs[(pairs.subset == 'primary') & (pairs.series == 0)]
    assert (p.total == 61-(p.spin == 'ccw').astype(int)).all()


def test_threshold_and_strict_baseline_in_every_fold(tmp_path):
    env = example()
    # Make the M1 arm miss exactly 50 of 250 cells; 80% qualifies.
    sel = (env.arm == 'M1') & env.n.between(11, 30) & (env.metric == 'p4')
    sel &= (env.series < 3) | (env.n <= 20)
    env.loc[sel, ['lo', 'covered']] = [.55, 0]
    k6 = coverage(env, tmp_path)
    candidate = (k6.calibration == 'population') & (k6.arm == 'M1')
    assert (k6[candidate].coverage == .8).all()
    assert k6[candidate].k6_all.all()
    # Only B has a tie, which disqualifies this arm in all folds.
    tied = (env.arm == 'M0') & env.fold.eq('B')
    env.loc[tied, ['lo', 'covered']] = env.loc[
        (env.arm == 'M1') & env.fold.eq('B'), ['lo', 'covered']].to_numpy()
    k6 = coverage(env, tmp_path)
    assert not k6.k6_all.any() and k6.k6_fold.sum() == 2


def test_insufficient_counts_as_miss_and_joint_needs_both(tmp_path):
    env = example()
    env = env[(env.fold == 'A') & (env.calibration == 'population')].copy()
    a = (env.arm == 'M1') & (env.series == 3) & (env.n == 11)
    env.loc[a & env.metric.eq('occ'), 'n_finite'] = 24
    env.loc[a & env.metric.eq('p7_cw'), 'n_finite'] = 25
    k6 = coverage(env, tmp_path)
    row = k6[k6.arm == 'M1'].iloc[0]
    assert row.hits == 249 and row.insufficient == 1 and not row.k6_all
    joint = pd.read_csv(tmp_path/'coverage_joint.csv')
    j = joint[(joint.subset == 'primary') & joint.series.eq(3) & joint.arm.eq('M1')]
    assert len(j) == 2 and (j.insufficient == 1).all() and (j.hits == j.total-1).all()
    errors = pd.read_csv(tmp_path/'coverage_metrics.csv')
    m = errors[(errors.subset == 'primary') & errors.arm.eq('M1') & errors.series.eq(0)]
    q = m[m.metric == 'occ'].iloc[0]
    assert q.n_errors == 60 and q.mae == q.rmse == pytest.approx(.1)
    assert m[m.metric == 'p7_cw'].n_errors.item() == 61


def test_duplicate_cell_fails(tmp_path):
    env = example().iloc[:1]
    with pytest.raises(ValueError, match='Duplicate'):
        coverage(pd.concat([env, env]), tmp_path)
