"""Wall trends for N=10..30. Series 0 means all internal recordings pooled.

P7 is signed along the spin direction here, i.e. minus the reported P7 for
cw and unchanged for ccw. The additional 'mag' is the mean of the absolute
values of the two subgroup means. Each recording gets one vote. Neither
initial coordinates nor observations of occupancy enter simulated trends.
"""
import numpy as np
from scipy.stats import rankdata

from .agent_data import _save

_GROUP = ['fold', 'calibration', 'arm']
_STAGE = ['series', 'n', 'label']
_METRICS = {'p7_cw': -1, 'p7_ccw': 1, 'mag': 1}


def _fit(x, y):
    """OLS slope with intercept, and Spearman with average ranks, row by row."""
    ok = np.isfinite(x) & np.isfinite(y)
    x = np.where(ok, x, np.nan)
    y = np.where(ok, y, np.nan)
    count = ok.sum(axis=1)

    def demean(z):
        means = np.nansum(z, axis=1) / np.maximum(count, 1)
        return np.where(ok, z - means[:, None], 0.)

    def normed(a, b, correlation):
        u, v = demean(a), demean(b)
        den = np.sum(u*u, axis=1)
        if correlation:
            den = np.sqrt(den * np.sum(v*v, axis=1))
        valid = (count >= 2) & (den > 0)
        # Repeated non-binary decimals can have tiny nonzero centered norms.
        hi = np.max(a, where=ok, axis=1, initial=-np.inf)
        lo = np.min(a, where=ok, axis=1, initial=np.inf)
        valid &= hi > lo
        return np.divide(np.sum(u*v, axis=1), den, where=valid,
                         out=np.full(len(count), np.nan))

    rx, ry = (rankdata(z, axis=1, method='average', nan_policy='omit') for z in (x, y))
    return dict(slope=normed(x, y, False), spearman=normed(rx, ry, True))


def _summary(values, observed):
    v = values[np.isfinite(values)]
    n = len(v)
    lo, mid, hi = np.percentile(v, [5, 50, 95]) if n else (np.nan,)*3
    rank = ((v < observed).sum() + .5*(v == observed).sum())/n if (
        n and np.isfinite(observed)) else np.nan
    return dict(observed=observed, n_finite=n, sufficient=n >= 25,
                p05=lo, p50=mid, p95=hi, midrank=rank,
                covered=(n >= 25 and lo <= observed <= hi) if np.isfinite(observed) else None)


def _internal(frame):
    return frame.loc[frame.series.isin([1, 2, 3]) & frame.n.between(10, 30)]


def trends(draws, obs, out):
    """Write trend_draws.csv and trends.csv. Return both tables in that order.

    Primary values use the same fixed set of recordings as the observation.
    An incomplete simulated trend is missing. For auditing, the available_*
    columns refit both slopes or correlations on their common finite subset.
    Comparisons with M0 pair by realization index within the same calibration.
    """
    ref = _internal(obs).sort_values(_STAGE).set_index(_STAGE, verify_integrity=True)
    data = _internal(draws.loc[draws['mask'] == 'observed'])
    if data.empty or ref.empty:
        raise ValueError('Internal N=10..30 with observed masks required')
    series = ref.index.get_level_values('series').to_numpy()
    values, bands = [], []
    for group, block in data.groupby(_GROUP, sort=True, observed=True):
        seeds = np.sort(block.j.unique())
        grid = block.sort_values(['j', *_STAGE]).set_index(['j', *_STAGE], verify_integrity=True)
        if (len(grid) != len(seeds)*len(ref)
                or not grid.index.droplevel('j').isin(ref.index).all()):
            raise ValueError(f'Incomplete or mismatched stage grid for {group}')
        q = grid.occ.to_numpy().reshape(len(seeds), -1)
        for metric, sign in _METRICS.items():
            velocity = sign * grid[metric].to_numpy().reshape(q.shape)
            q_obs, v_obs = ref.occ.to_numpy(), sign * ref[metric].to_numpy()
            support = np.isfinite(q_obs) & np.isfinite(v_obs)
            for s in (0, *np.unique(series)):
                keep = support & ((series == s) | (s == 0))
                x, y = q[:, keep], velocity[:, keep]
                paired = np.isfinite(x) & np.isfinite(y)
                counts = paired.sum(axis=1)
                # Same support per j for both coordinates, including the audit.
                x0 = np.where(paired, q_obs[keep], np.nan)
                y0 = np.where(paired, v_obs[keep], np.nan)
                obs_fit = _fit(q_obs[None, keep], v_obs[None, keep])
                available = _fit(x0, y0)
                for statistic, est in _fit(x, y).items():
                    key = dict(zip(_GROUP, group), series=int(s), metric=metric,
                               statistic=statistic, n_obs=int(keep.sum()))
                    target = obs_fit[statistic][0]
                    complete = np.where(counts == key['n_obs'], est, np.nan)
                    bands.append(dict(key, **_summary(complete, target)))
                    for i, j in enumerate(seeds):
                        values.append(dict(key, j=j, n_sim=counts[i], observed=target,
                                           value=complete[i], abs_error=abs(complete[i]-target),
                                           available_value=est[i],
                                           available_observed=available[statistic][i]))

    def pair_key(row):
        return tuple(row[k] for k in ('fold', 'calibration', 'series', 'metric', 'statistic', 'j'))

    base = {pair_key(row): row for row in values if row['arm'] == 'M0'}
    for row in values:
        control = base[pair_key(row)]
        row['delta_m0'] = row['value'] - control['value']
        row['abs_error_delta_m0'] = row['abs_error'] - control['abs_error']
    return _save(values, out, 'trend_draws.csv'), _save(bands, out, 'trends.csv')
