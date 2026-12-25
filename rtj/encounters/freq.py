"""Denominators and zero-event replicates for inventory table T7.

A contact is one pair event. Exposure is the sum of N * recorded seconds / 60
in eligible stages, common to all cells. Each M0 replay has that same exposure.
"""

import numpy as np
import pandas as pd

from .stats import CELLS, N_M0, SCOPES, _scope


KEYS = ['scope', 'zone', 'kind']


def _row(prefix, observed, values):
    finite = values[np.isfinite(values)]
    out = {prefix + '_obs': observed, prefix + '_m0_reps': len(finite)}
    intervals = np.quantile(finite, [.05, .50, .95]) if finite.size else (np.nan,)*3
    for name, value in zip(('p05', 'median', 'p95'), intervals):
        out[prefix + '_m0_' + name] = value
    out[prefix + '_m0_mean'] = finite.mean() if finite.size else np.nan
    return out


def _fraction(values, totals):
    return np.divide(values, totals, where=totals > 0,
                     out=np.full(totals.shape, np.nan, dtype=float))


def frequency(events, roster, t7):
    """Add frequency per robot-minute and censoring counts/bands to T7.

    Empty runs have zero frequency. Their *fraction* censored is undefined.
    A scope with no valid exposure has undefined rates, never zero rates.
    """
    roster = pd.DataFrame(roster)
    support = roster[roster.status.eq('ok') & roster.n.between(2, 10)].copy()
    if support.duplicated(['series', 'n']).any():
        raise ValueError('Expected exactly one exposure per eligible stage')
    for key in ('robot_min', 'seconds'):
        a = support[key].to_numpy(dtype=float)
        if not (np.isfinite(a) & (a > 0)).all():
            raise ValueError(f'Invalid stage exposure in {key}')
    columns = ['mu', 'series', 'n', 'rep', 'zone', 'kind', 'censored', 'third']
    if events.empty:
        data = pd.DataFrame(columns=columns)
    else:
        data = events.loc[events.mu.isin(['obs', 'M0']), columns].copy()
    data = data.merge(support[['series', 'n']], how='inner', on=['series', 'n'],
                      validate='many_to_one')
    if not data.loc[data.mu.eq('M0'), 'rep'].isin(range(N_M0)).all():
        raise ValueError('Unexpected M0 replicate index')
    data.loc[data.mu.eq('obs'), 'rep'] = N_M0
    data['rep'] = data.rep.astype(int)
    info = []
    for scope in SCOPES:
        stages = _scope(support, scope)
        selected = _scope(data, scope)
        exposure = float(stages.robot_min.sum())
        for zone, kind in CELLS:
            row = dict(scope=scope, zone=zone, kind=kind, exposure_stages=len(stages),
                       seconds=float(stages.seconds.sum()), robot_min=exposure)
            frame = selected[selected.zone.eq(zone) & selected.kind.eq(kind)]
            idx = frame.rep.to_numpy(int)
            count = np.bincount(idx, minlength=N_M0+1).astype(float)
            if not exposure:
                count[:] = np.nan
            rate = count / exposure if exposure else count
            row.update(_row('freq', rate[-1], rate[:-1]))
            row['freq_m0_zero_reps'] = int((rate[:-1] == 0).sum()) if exposure else np.nan
            for key in ('censored', 'third'):
                c = np.bincount(idx[frame[key].to_numpy(bool)], minlength=N_M0+1).astype(float)
                if not exposure:
                    c[:] = np.nan
                row.update(_row(key + '_count', c[-1], c[:-1]))
                fractions = _fraction(c, count)
                row.update(_row(key + '_fraction', fractions[-1], fractions[:-1]))
            info.append(row)
    extra = pd.DataFrame(info)
    both = [col for col in extra if col not in KEYS and col in t7]
    result = t7.drop(columns=both).merge(extra, on=KEYS, how='left', validate='one_to_one')
    if result.exposure_stages.isna().any():
        raise ValueError('Unknown T7 scope or cell')
    for col in both:
        if not np.allclose(t7[col].to_numpy(float), result[col].to_numpy(float), equal_nan=True):
            raise ValueError(f'Inconsistent support between roster and T7 for {col}')
    return result


def distributions(t7):
    """Tidy view of every T7 empirical metric and its across-run prediction band."""
    rows = []
    for key in t7:
        if not key.endswith('_obs'):
            continue
        name = key[:-4]
        columns = [name + '_m0_' + suffix for suffix in ('reps', 'p05', 'median', 'p95')]
        if not set(columns).issubset(t7.columns):
            continue
        frame = t7.loc[:, KEYS + [key] + columns].copy()
        frame.columns = KEYS + ['obs', 'm0_reps', 'm0_p05', 'm0_median', 'm0_p95']
        frame.insert(3, 'metric', name)
        rows.append(frame[frame.m0_reps.notna()])
    return pd.concat(rows, ignore_index=True).sort_values(KEYS + ['metric'], ignore_index=True)
