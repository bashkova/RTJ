"""Stationary-point controls for the delayed radial response at N=2,3,4,5.

Adapted from formula_diagnostics.py and phantom.points. Keep their first 1024
locations and row-weighted primary fit. Geometry is checked up to t only.
Intervals are conditional on the observed series, calibrations and point bank.
Run with python -m cutoff.empty after preparing own_params.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.distance import cdist

from rtj.rule import config as cfg

SEED, BOOT = 16122026, 10000
SERIES = (1, 2, 3)
SCOPES = (0, 1, 2, 3, 12, 13, 23)
K, LOW = 1024, .99
L, D = cfg.LAG, cfg.D
RADII = np.arange(115, 151, 5) / 100
# For x=c*(R-r)_+, z=1_{r<1.10}, y=calibrated residual, d=raw change.
COLS = ['xx', 'xz', 'zz', 'xy', 'zy', 'xd', 'zd']
assert cfg.TRAIN == (2, 3, 4, 5) and L == 10 and cfg.CUTOFF == 1.50


def bank(tracks, s, n):
    """Match the first K points of the original 4096-point bank exactly."""
    parts = []
    for q in SERIES:
        if q != s:
            tr = tracks[q]
            p = tr['positions'][tr['valid']]
            parts.append(p[np.linalg.norm(p, axis=1) <= cfg.RADIUS - D/2])
    pool = np.unique(np.vstack(parts), axis=0)
    rng = np.random.default_rng([SEED, s, n])
    return pool[rng.choice(len(pool), size=4096, replace=False)[:K]]


def focal(tr, par, i):
    """Predict velocity at [t+1, t+11] using the measured state at t."""
    p = tr['positions']
    pos = p[:, i]
    t = np.arange(cfg.WARMUP + L, len(pos) - L - 1)
    others = p[:, np.arange(p.shape[1]) != i]
    away = np.linalg.norm(others-pos[:, None], axis=2).min(axis=1) >= cfg.CUTOFF*D
    # Other robots are needed only up to the origin. Check future quality of
    # the focal measurements used for the target, with no geometry test.
    ok = tr['valid'].all(axis=1) & away
    use = sliding_window_view(ok, L+1)[t-L].all(axis=1)
    use &= sliding_window_view(tr['valid'][:, i], L+1)[t+1].all(axis=1)
    use &= np.linalg.norm(pos[t], axis=1) <= cfg.RADIUS-D*(.5+cfg.WALL)
    t = t[use]
    before = (pos[t] - pos[t-L]) / cfg.H
    after = (pos[t+1+L] - pos[t+1]) / cfg.H
    phi = tr['angles'][t, i]
    h = np.column_stack([np.cos(phi), np.sin(phi)])
    side = tr['sign'][i] * h[:, ::-1] * [-1., 1.]
    pred = par.rho*before + par.heading*h + par.lateral*side
    return t, before, after-pred, after-before


def labels(d, t, m):
    """Same cluster convention as the real pairs, within one focal and block.

    Use a separate label for each uninterrupted contact. All noncontact rows
    of a given 1.50 D visit share a label even across an intervening contact.
    Compute starts before applying the eligibility mask.
    """
    def number(radius):
        active = d < radius*D
        start = active.copy()
        start[1:] &= ~active[:-1]
        return m*len(d) + np.cumsum(start, axis=0, dtype=np.int32)[t, m]

    return np.where(d[t, m] < cfg.CONTACT*D, number(cfg.CONTACT), -number(cfg.CUTOFF))


def ghost_rows(tr, i, obs, pts, dist):
    t0, prev, err, raw = obs
    d = dist[i]
    r0 = d[t0]
    b, m = np.nonzero((r0 >= LOW*D) & (r0 < cfg.CUTOFF*D))
    t = t0[b]
    keep = np.ones(len(b), dtype=bool)
    past = keep.copy()
    for j, dj in enumerate(dist):
        for lag in range(-L, 1):
            if j == i:
                past &= dj[t + lag, m] >= LOW*D
            else:
                keep &= dj[t + lag, m] >= cfg.CUTOFF*D
    b, m, t = b[keep], m[keep], t[keep]
    r = d[t, m]
    u = (tr['positions'][t, i]-pts[m])/r[:, None]
    c = np.maximum(0., -(prev[b]*u).sum(1))
    y = (err[b]*u).sum(1)
    dy = (raw[b]*u).sum(1)
    return r/D, c, y, dy, labels(d, t, m), past[keep]


def sufficient(r, c, y, dy, cl):
    """Normal equations for all radii. Return row- and cluster-weighted sums."""
    _, ix, counts = np.unique(cl, return_inverse=True, return_counts=True)
    wt = 1. / counts[ix]
    x = c[:, None] * np.maximum(0., RADII-r[:, None])
    z = (r < cfg.CONTACT).astype(float)
    out = np.empty((2, len(RADII), len(COLS)+2))
    yz = np.column_stack([z, y, dy])
    for k, w in enumerate((1., wt)):
        xw = x if not k else x*wt[:, None]
        out[k, :, 0] = np.einsum('ij,ij->j', xw, x)
        out[k, :, [1, 3, 5]] = yz.T @ xw
        out[k, :, [2, 4, 6]] = (yz.T @ (w*z))[:, None]
        out[k, :, -2:] = [len(cl), len(counts)]
    return out


def stage(tr, par, pts):
    """Each point belongs to one block, so no event crosses block boundaries."""
    obs = [focal(tr, par.loc[rid], i) for i, rid in enumerate(tr['robot_ids'])]
    data = np.zeros((2, 2, 2, len(RADII), len(COLS)+2))
    for a in range(0, len(pts), 128):
        p = pts[a:a+128]
        dist = [cdist(path, p) for path in tr['positions'].transpose(1, 0, 2)]
        for i, rid in enumerate(tr['robot_ids']):
            r, c, y, dy, cl, past = ghost_rows(tr, i, obs[i], p, dist)
            direct = par.loc[rid, 'source'] == 'individual'
            for j, sel in enumerate((slice(None), past)):
                stats = sufficient(r[sel], c[sel], y[sel], dy[sel], cl[sel])
                data[0, j] += stats
                if direct:
                    data[1, j] += stats
    for i, sample in enumerate(('all', 'direct')):
        for j, selection in enumerate(('at_t', 'past_clear')):
            for k, weight in enumerate(('rows', 'events')):
                for R, row in zip(RADII, data[i, j, k]):
                    yield dict(sample=sample, selection=selection, weight=weight, R=R,
                               rows=int(row[-2]), events=int(row[-1]), **dict(zip(COLS, row[:-2])))


def refit(total, contact):
    """Fit both endpoints through zero, with or without a contact indicator."""
    xx, xz, zz, xy, zy, xd, zd = total.T
    if not contact:
        return {'a': xy/xx, 'raw_a': xd/xx}
    det = xx*zz - xz*xz
    if np.any(det <= 0):
        raise ValueError('Rank-deficient contact fit')
    return {'a': (xy*zz - zy*xz)/det, 'b': (zy*xx - xy*xz)/det,
            'raw_a': (xd*zz - zd*xz)/det, 'raw_b': (zd*xx - xd*xz)/det}


def bootstrap(sums):
    """Draw four stages with replacement separately within each series."""
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(4, np.full(4, .25), size=(BOOT, 3)).reshape(BOOT, 12)
    full = np.vstack([np.ones(12), counts])
    keys = ['sample', 'selection', 'weight', 'R']
    for group, df in sums.groupby(keys, sort=False):
        df = df.sort_values(['series', 'n'])
        assert list(zip(df.series, df.n)) == [(s, n) for s in SERIES for n in cfg.TRAIN]
        for scope in SCOPES:
            sel = df.series.isin(SERIES if not scope else list(map(int, str(scope)))).to_numpy()
            sub = df.loc[sel]
            total = full[:, sel] @ sub[COLS].to_numpy()
            for contact in (0, 1):
                rec = dict(zip(keys, group), series=scope, contact=contact, stages=len(sub),
                           rows=sub.rows.sum(), events=sub.events.sum())
                for key, values in refit(total, contact).items():
                    rec[key] = values[0]
                    rec[key+'_lo'], rec[key+'_hi'] = np.quantile(values[1:], [.025, .975])
                    rec[key+'_u95'] = np.quantile(values[1:], .95)
                yield rec


def run(folder, out):
    cals = pd.read_csv(out/'own_params.csv')
    records = []
    for n in cfg.TRAIN:
        tracks = {s: cfg.load_track(folder, s, n) for s in SERIES}
        for s, tr in tracks.items():
            par = cals[(cals.series == s) & (cals.n == n)].set_index('robot', verify_integrity=True)
            assert set(par.index) == set(tr['robot_ids'])
            rows = list(stage(tr, par, bank(tracks, s, n)))
            records.extend(dict(series=s, n=n, **r) for r in rows)
            print(f'Control S{s} N{n} - {rows[0]["rows"]} rows', flush=True)
    sums = pd.DataFrame(records)
    sums.to_csv(out/'empty_sums.csv', index=False)
    pd.DataFrame(bootstrap(sums)).to_csv(out/'empty.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('discovery'))
    parser.add_argument('--out', type=Path, default=Path('cutoff/out'))
    args = parser.parse_args()
    run(args.run, args.out)
