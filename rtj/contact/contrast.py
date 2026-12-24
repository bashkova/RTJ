"""One-recording matched contrasts, label permutations and circular block resampling.

Only certified wall links enter here. Every valid draw uses the same permutation
or the same clock resampling for the pooled population and both focal spins.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

SUPPORT = 10
BLOCK = 150  # 30 s at 5 Hz
GROUPS = (('all', None), ('cw', -1), ('ccw', 1))


def _divide(a, b):
    return np.divide(a, b, where=b > 0, out=np.full(np.shape(a), np.nan))


def _matched(ns, no, ss, so):
    """Last axis indexes cells. ns and no are counts, ss and so are sums."""
    w = np.minimum(ns, no)
    w = np.where(w >= SUPPORT, w, 0)
    ms, mo = _divide(ss, ns), _divide(so, no)
    total = w.sum(axis=-1)

    def pool(x):
        return _divide(np.where(w > 0, x * w, 0.).sum(axis=-1), total)

    return w, ms, mo, pool(ms), pool(mo)


def _slope(frame, side):
    """Within-q slope for one neighbour type with common q support."""
    xy = xx = 0.
    for _, q in frame.groupby('qbin', sort=True):
        if min((q.front == tag).sum() for tag in ('same', 'other')) < SUPPORT:
            continue
        part = q[q.front == side]
        if part.age.nunique() < 2:
            continue
        x = part.age.to_numpy(float)
        y = part.u.to_numpy(float)
        x = x - x.mean()
        xx += x @ x
        xy += x @ (y - y.mean())
    return float(xy / xx) if xx else np.nan


def _clock(rng, n_steps, draws):
    """Bootstrap on the full recording clock, including times without wall links."""
    start = rng.integers(n_steps, size=(draws, (n_steps + BLOCK - 1) // BLOCK))
    idx = (start[:, :, None] + np.arange(BLOCK)).reshape(draws, -1)[:, :n_steps]
    counts = np.zeros((draws, n_steps))
    np.add.at(counts, (np.arange(draws)[:, None], idx % n_steps), 1)
    return counts


def _permuted_types(frame, ids, permutations):
    """Group rows by the set of front IDs and the *observed* focal spin.

    Exact aggregates by this key avoid expanding all time steps 1000 times.
    Mixed sets may become pure after relabelling and vice versa.
    """
    lookup = {int(rid): j for j, rid in enumerate(ids)}

    @lru_cache(maxsize=None)
    def parse(value):
        if isinstance(value, (float, np.floating)) and value.is_integer():
            value = int(value)
        return tuple(sorted(lookup[int(key)] for key in str(value).split('|')))

    keys = {}
    code = np.empty(len(frame), dtype=int)
    for i, (sign, raw) in enumerate(zip(frame.spin, frame.front_ids)):
        key = (sign, parse(raw))
        code[i] = keys.setdefault(key, len(keys))
    # Pure same or pure other. A mixed set contributes to neither count.
    same = np.empty((len(permutations), len(keys)), dtype=bool)
    other = np.empty_like(same)
    for (sign, columns), j in keys.items():
        labels = permutations[:, columns]
        same[:, j] = (labels == sign).all(axis=1)
        other[:, j] = (labels == -sign).all(axis=1)
    return code, same, other


def _recompute(cell, u, keys, same, other, size):
    """Re-estimate both the support and matched weights for every draw."""
    nkeys = same.shape[1]
    index = keys * size + cell

    def aggregate(weights):
        return np.bincount(index, weights, minlength=nkeys * size).reshape(nkeys, size)

    data = np.column_stack((aggregate(None), aggregate(u))).astype(float)
    ns, ss = np.split(same @ data, 2, axis=1)
    no, so = np.split(other @ data, 2, axis=1)
    *_, ms, mo = _matched(ns, no, ss, so)
    return mo - ms


def _one(frame, meta, ids, permutations, clock):
    frame = frame[frame.front.isin(['same', 'other', 'mixed']) &
                  np.isfinite(frame.age) & (frame.agebin >= 0)].copy()
    levels, cell = np.unique(frame[['qbin', 'agebin']].to_numpy(int), axis=0,
                             return_inverse=True)
    size = len(levels)
    u, r = frame.u.to_numpy(float), frame.r_omega.to_numpy(float)
    same, other = [(frame.front == side).to_numpy() for side in ('same', 'other')]

    def count(mask, values=None):
        weights = None if values is None else values[mask]
        return np.bincount(cell[mask], weights=weights, minlength=size)

    ns, no = count(same), count(other)
    nm = count(~(same | other))
    w, ms, mo, us, uo = _matched(ns, no, count(same, u), count(other, u))
    rs, ro = same & np.isfinite(r), other & np.isfinite(r)
    sn, on = count(rs), count(ro)
    rw, sm, om, smean, omean = _matched(sn, on, count(rs, r), count(ro, r))

    cells = pd.DataFrame(dict(**meta, qbin=levels[:, 0], agebin=levels[:, 1],
                              n_same=ns, n_other=no, n_mixed=nm, u_same=ms, u_other=mo,
                              eligible=w > 0, weight=w, c=np.where(w > 0, mo-ms, np.nan),
                              r_n_same=sn, r_n_other=on, r_same=sm, r_other=om,
                              r_eligible=rw > 0, r_diff=np.where(rw > 0, sm-om, np.nan)))
    row = dict(**meta, c=float(uo-us), n_cells=(w > 0).sum(), weight=w.sum(),
               n_used=(ns+no)[w > 0].sum(), n_same=ns.sum(), n_other=no.sum(),
               n_mixed=nm.sum(), slope_same=_slope(frame, 'same'),
               slope_other=_slope(frame, 'other'), r_cells=(rw > 0).sum(),
               r_weight=rw.sum(), r_same=float(smean), r_other=float(omean),
               r_diff=float(smean-omean))
    draws = len(permutations)

    def samples(kind, values):
        return pd.DataFrame(dict(**meta, kind=kind, draw=np.arange(draws), c=values))

    if not size:
        empty = np.full(draws, np.nan)
        nulls = [samples('perm', empty)]
        if clock is not None:
            nulls.append(samples('block', empty))
        return row, cells, nulls

    code, ps, po = _permuted_types(frame, ids, permutations)
    nulls = [samples('perm', _recompute(cell, u, code, ps, po, size))]
    if clock is not None:
        # Keep observed labels here. Bin the contributions by original clock step,
        # then give all robots observed at that time the same multiplicity.
        step = frame.step.to_numpy(int) - 1

        def grouped(mask, values):
            idx = step[mask] * size + cell[mask]
            matrix = np.bincount(idx, values[mask], minlength=clock.shape[1] * size)
            return matrix.reshape(clock.shape[1], size)

        ones = np.ones_like(u)
        data = np.column_stack([grouped(k, v) for v in (ones, u) for k in (same, other)])
        *_, bs, bo = _matched(*np.split(clock @ data, 4, axis=1))
        nulls.append(samples('block', bo-bs))
    return row, cells, nulls


def analyze(df, ids, signs, n_steps, seed, *, draws=1000):
    """Return recording estimates, cell support and raw resampled contrasts.

    The ID vector includes all recording members, even those never seen ahead.
    If no wall links exist, supply label, series and n through df.attrs.
    """
    ids, signs = np.asarray(ids), np.asarray(signs)
    if (ids.ndim != 1 or signs.shape != ids.shape or len(np.unique(ids)) != len(ids)
            or not np.isin(signs, [-1, 1]).all() or n_steps <= 0 or draws <= 0):
        raise ValueError('Expected unique IDs, signed chiralities and positive sizes')
    if not df.empty and any(df[key].nunique(dropna=False) != 1 for key in ('label', 'series', 'n')):
        raise ValueError('Provide exactly one recording')
    source = df.iloc[0] if not df.empty else df.attrs
    meta = {key: source[key] for key in ('label', 'series', 'n')}
    if (not df.step.between(1, n_steps).all() or not df.spin.isin([-1, 1]).all()
            or not np.isfinite(df.u.to_numpy(float)).all()):
        raise ValueError('Expected certified finite steps on the original clock')
    pseed, bseed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(pseed)
    perm = np.array([rng.permutation(signs) for _ in range(draws)])
    clock = _clock(np.random.default_rng(bseed), n_steps, draws) if meta['series'] >= 4 else None
    estimates, cells, nulls = [], [], []
    for group, spin in GROUPS:
        frame = df if spin is None else df[df.spin == spin]
        result, table, samples = _one(frame, dict(**meta, spin=group), ids, perm, clock)
        estimates.append(result)
        cells.append(table)
        nulls.extend(samples)
    return (pd.DataFrame(estimates), pd.concat(cells, ignore_index=True),
            pd.concat(nulls, ignore_index=True))
