"""Three-valued decisions on the observable signatures in the stage 1 protocol."""
import numpy as np
import pandas as pd


_YES, _NO, _UNKNOWN = 'есть', 'нет', 'не определено'
_DELTA = 0.10
_R_MIN, _R_MAX = 0.9, 1.1


def _joint(*conditions):
    if _NO in conditions:
        return _NO
    return _YES if all(status == _YES for status in conditions) else _UNKNOWN


def _interval(row, field):
    lo, hi = row[field + '_lo'], row[field + '_hi']
    if pd.isna(lo) or pd.isna(hi) or not np.isfinite([lo, hi]).all() or lo > hi:
        return None
    return lo, hi


def _below(interval, threshold, *, reverse=False):
    """Require the whole interval strictly below (or, if reversed, above)."""
    if interval is None:
        return _UNKNOWN
    lo, hi = interval
    if reverse:
        lo, hi, threshold = -hi, -lo, -threshold
    if hi < threshold:
        return _YES
    return _NO if lo >= threshold else _UNKNOWN


def _inside(interval, lower, upper):
    if interval is None:
        return _UNKNOWN
    lo, hi = interval
    if lower <= lo and hi <= upper:
        return _YES
    return _NO if hi < lower or lo > upper else _UNKNOWN


def _permutation(row):
    interval = _interval(row, 'perm')
    c = row['c']
    if interval is None or pd.isna(c) or not np.isfinite(c):
        return _UNKNOWN, _UNKNOWN
    lo, hi = interval
    return (_YES if c < lo else _NO, _YES if c > hi else _NO)


def verdict(summary, angle_ok):
    """One row per growth series. Only H2 equivalence uses spin-specific C.

    The permutation control compares the pooled *point* estimate to its null
    interval. Failure of the video audit withholds all three rotation signs.
    A negative status rules out the joint signature, not its causal mechanism.
    """
    growth = summary.loc[summary.series.isin([1, 2, 3])]
    index = growth.set_index(['series', 'spin'], verify_integrity=True)
    records = []
    for series in (1, 2, 3):
        row = index.loc[(series, 'all')]
        contrast = _interval(row, 'c')
        perm_negative, perm_positive = _permutation(row)
        rotation = _interval(row, 'r_same') if angle_ok else None
        difference = _interval(row, 'r_diff') if angle_ok else None
        status = dict(
            series=series, angle_ok=bool(angle_ok),
            c_negative=_below(contrast, -_DELTA), perm_negative=perm_negative,
            c_positive=_below(contrast, _DELTA, reverse=True), perm_positive=perm_positive,
            c_equiv_cw=_inside(_interval(index.loc[(series, 'cw')], 'c'), -_DELTA, _DELTA),
            c_equiv_ccw=_inside(_interval(index.loc[(series, 'ccw')], 'c'), -_DELTA, _DELTA),
            slope_same=_below(_interval(row, 'slope_same'), 0),
            slope_other=_below(_interval(row, 'slope_other'), 0),
            r_equiv=_inside(rotation, _R_MIN, _R_MAX),
            r_drop=_below(rotation, _R_MIN),
            r_diff_negative=_below(difference, 0),
        )
        status['H1'] = _joint(status['c_negative'], perm_negative, status['r_equiv'])
        status['H2'] = _joint(status['c_equiv_cw'], status['c_equiv_ccw'],
                              status['slope_same'], status['slope_other'], status['r_equiv'])
        status['H3'] = _joint(status['c_positive'], perm_positive,
                              status['r_drop'], status['r_diff_negative'])
        records.append(status)
    return pd.DataFrame(records)
