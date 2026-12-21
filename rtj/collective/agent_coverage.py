"""Registered K6 accounting from envelope.csv, with no simulation or fitting.

Coverage is a fraction of observable stage/metric cells. Per-metric errors use
the simulation median minus the observation. Series 0 in the metric and joint
tables means all applicable series in that fold, never a pool across folds.
"""
from pathlib import Path

import numpy as np
import pandas as pd


_HELD = {'A': 3, 'B': 2, 'C': 1}
_KEYS = ['subset', 'fold', 'calibration', 'arm', 'mask']
_ID = ['fold', 'calibration', 'arm', 'mask', 'series', 'n']
_K6 = ['p4', 'occ', 'p7_cw', 'p7_ccw']


def _subsets(env):
    columns = _ID + ['metric', 'obs', 'lo', 'median', 'hi', 'covered', 'n_finite']
    data = env.loc[:, columns].copy()
    if data.duplicated(_ID + ['metric']).any():
        raise ValueError('Duplicate envelope row')
    if not data.fold.isin(_HELD).all():
        raise ValueError('Unknown fold')
    if not data.n_finite.between(0, 50).all():
        raise ValueError('Expected counts from 0 to 50 realizations')
    # No wall metric enters a comparison below N=10. Magnitude is secondary.
    data = data[(data.metric == 'p4') |
                ((data.n >= 10) & data.metric.isin(_K6[1:] + ['mag']))].copy()
    measured = np.isfinite(data.obs)
    enough = data.n_finite >= 25
    data['eligible'] = measured
    data['short'] = measured & ~enough
    data['hit'] = measured & enough & data.covered.eq(1)
    data['error'] = (data['median'] - data.obs).where(enough & measured)
    data['absolute'] = data.error.abs()
    data['square'] = data.error**2
    data['width'] = (data.hi - data.lo).where(enough & measured)
    internal = data.series.isin([1, 2, 3]) & data.n.between(1, 30) & data['mask'].eq('observed')
    held = data.series == data.fold.map(_HELD)
    selectors = {
        'primary': internal & ((data.n > 10) | (held & data.n.between(3, 10))),
        'original': internal & ((data.n >= 16) | (held & (data.n <= 10))),
        'held': internal & held & (data.n >= 10),
        'gate': internal & held & (data.n <= 2),
        'training': internal & ~held & (data.n <= 10),
        'internal': internal,
        'external': data.series.isin([4, 5]) & (data.n == 40),
    }
    return pd.concat([data.loc[keep].assign(subset=name)
                      for name, keep in selectors.items()], ignore_index=True)


def _summary(rows, keys, errors=False):
    by = rows.groupby(keys, sort=True, observed=True)
    stats = {'cells': ('eligible', 'size'), 'total': ('eligible', 'sum'),
             'hits': ('hit', 'sum'), 'insufficient': ('short', 'sum')}
    if errors:
        stats.update(n_errors=('error', 'count'), bias=('error', 'mean'),
                     mae=('absolute', 'mean'), median_abs_error=('absolute', 'median'),
                     mse=('square', 'mean'), mean_width=('width', 'mean'))
    table = by.agg(**stats).reset_index()
    table['missing'] = table.cells-table.total
    table['coverage'] = table.hits / table.total.where(table.total > 0)
    if errors:
        table['rmse'] = np.sqrt(table.pop('mse'))
    return table


def _by_series(rows):
    return pd.concat([rows.assign(series=0), rows], ignore_index=True)


def _joint(rows):
    # Joint hit = both marginal pointwise intervals cover at the same stage.
    keys = _KEYS + ['series', 'n']
    flags = ['eligible', 'hit', 'short']
    q = rows.loc[rows.metric == 'occ', keys+flags]
    speed = rows.loc[rows.metric.isin(['p7_cw', 'p7_ccw']), keys+flags+['metric']]
    both = speed.merge(q, on=keys, suffixes=('', '_q'), validate='many_to_one')
    both['spin'] = both.metric.str[3:]
    both['eligible'] &= both.eligible_q
    both['hit'] &= both.hit_q
    both['short'] = both.eligible & (both.short | both.short_q)
    return _summary(_by_series(both), _KEYS + ['series', 'spin'])


def _decision(table):
    # A primary grid has 68 P4 cells and 61 of each wall observable.
    # An unobserved scalar is present in the grid, but not the denominator.
    primary = table.loc[table.subset == 'primary'].copy()
    idx = ['fold', 'calibration']
    base = primary.loc[primary.arm == 'M0', idx + ['coverage', 'total', 'cells']]
    base = base.rename(columns={'coverage': 'baseline', 'total': 'total_m0', 'cells': 'cells_m0'})
    k6 = primary.merge(base, on=idx, how='left', validate='many_to_one')
    k6['delta'] = k6.coverage - k6.baseline
    k6['at_least_80'] = k6.coverage >= .80
    k6['beats_m0'] = k6.delta > 0
    k6['complete_grid'] = (k6.cells == 68+61*3) & (k6.cells == k6.cells_m0) & (
        k6.total == k6.total_m0)
    k6['k6_fold'] = (k6.complete_grid & k6.at_least_80 & k6.beats_m0 &
                     k6.calibration.eq('population') & k6.arm.isin(['M1', 'M2']))
    arms = k6.groupby(['calibration', 'arm'], observed=True)
    k6['k6_all'] = (arms.fold.transform('nunique') == 3) & arms.k6_fold.transform('all')
    return k6.drop(columns=['total_m0', 'cells_m0'])


def coverage(env, out):
    """Write all coverage breakdowns and return one primary row per fit and arm."""
    rows = _subsets(env)
    scored = rows[rows.metric.isin(_K6)]
    table = _summary(scored, _KEYS)
    primary = _decision(table)
    tables = {
        'k6': primary,
        'coverage': table,
        'coverage_series': _summary(scored, _KEYS + ['series']),
        'coverage_metrics': _summary(_by_series(rows), _KEYS + ['series', 'metric'], True),
        'coverage_joint': _joint(scored),
    }
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(out/(name+'.csv'), index=False, float_format='%.12g', lineterminator='\n')
    return primary
