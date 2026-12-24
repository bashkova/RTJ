"""Equal-recording estimates, fixed-support nulls and descriptive wall profiles."""
import numpy as np
import pandas as pd

from .contrast import GROUPS
from .select import SEED

METRICS = ('c', 'slope_same', 'slope_other', 'r_same', 'r_other', 'r_diff')


def limits(values, min_count=950):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    ends = np.quantile(x, [.025, .975]) if len(x) >= min_count else (np.nan, np.nan)
    return (len(x), *ends)


def record_limits(rows, nulls):
    """Attach the null interval and, only for the two arenas, time intervals."""
    intervals = []
    for row in rows.itertuples():
        sample = nulls[(nulls.label == row.label) & (nulls.spin == row.spin)
                       & (nulls.variant == row.variant)]
        pn, pl, ph = limits(sample.loc[sample.kind == 'perm', 'c'])
        bn, bl, bh = limits(sample.loc[sample.kind == 'block', 'c'])
        if not np.isfinite(row.c):
            bl = bh = np.nan
        intervals.append(dict(perm_n=pn, perm_lo=pl, perm_hi=ph,
                              block_n=bn, c_lo=bl, c_hi=bh))
    return pd.concat([rows.reset_index(drop=True), pd.DataFrame(intervals)], axis=1)


def series_limits(records, nulls):
    """In a null draw no observed recording may disappear or change weight."""
    summary, samples = [], []
    rng = np.random.default_rng(SEED + 1)
    for s in (1, 2, 3):
        for spin, _ in GROUPS:
            x = records[(records.series == s) & (records.spin == spin)
                        & (records.variant == 'primary')].sort_values('n')
            if x.label.duplicated().any():
                raise ValueError('Repeated observation')
            chosen = x[np.isfinite(x.c)]
            valid = chosen.n_wall_valid.sum()
            possible = chosen.n_wall_possible.sum()
            row = dict(series=s, spin=spin, n_records=len(x), n_used=chosen.n_used.sum(),
                       n_cells=chosen.n_cells.sum(), n_wall_possible=possible,
                       n_wall_valid=valid, loss=1-valid/possible if possible else np.nan)
            draws = pd.DataFrame(dict(series=s, spin=spin, draw=np.arange(1000)))
            for measure in METRICS:
                y = x[measure].to_numpy(float)
                y = y[np.isfinite(y)]
                bootstrap = (rng.choice(y, size=(1000, len(y))).mean(axis=1)
                             if len(y) >= 3 else np.full(1000, np.nan))
                draws[measure] = bootstrap
                row[measure + '_n'] = len(y)
                row[measure] = np.mean(y) if len(y) else np.nan
                _, row[measure+'_lo'], row[measure+'_hi'] = limits(bootstrap)
            perm = nulls[(nulls.series == s) & (nulls.spin == spin) &
                         (nulls.variant == 'primary') & (nulls.kind == 'perm')]
            grid = (perm.pivot(index='draw', columns='label', values='c')
                    .reindex(index=np.arange(1000), columns=chosen.label))
            draws['perm'] = grid.mean(axis=1, skipna=False)
            row['perm_n'], row['perm_lo'], row['perm_hi'] = limits(draws.perm)
            summary.append(row)
            samples.append(draws)
    return pd.DataFrame(summary), pd.concat(samples, ignore_index=True)


def profiles(table):
    rows = []
    for spin, sign in GROUPS:
        frame = table if sign is None else table[table.spin == sign]
        for keys, g in frame.groupby(['series', 'n', 'label', 'variant', 'qbin']):
            s, n, label, mode, qbin = keys
            free = g.loc[~g.contact, 'u']
            n_other = (g.front == 'other').sum()
            both = n_other + (g.front == 'same').sum()
            rows.append(dict(series=s, n=n, label=label, variant=mode, spin=spin,
                             qbin=qbin, q=g.q.mean(), steps=len(g), free=len(free),
                             u_free=free.mean(), mean_abs_u=g.u.abs().mean(),
                             mean_u=g.u.mean(), n_other=n_other, n_unambiguous=both,
                             other_fraction=n_other/both if both else np.nan))
    return pd.DataFrame(rows)
