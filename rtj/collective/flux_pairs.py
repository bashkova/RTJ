"""Post-review decomposition of field moments at the original 1 cm scale.

The signed current T=s Jphi is a sum over IDs. Its second moment and the
right-hand side X'T, X=[dn,n_link W], have same-ID and different-ID terms.
Keep the *same full* Gram on both sides of the split so the two coefficient
contributions add to the joint OLS estimate. ID pairs are ordered, within
one chirality and regardless of angular separation. These are correlations
in an angle-averaged field, not evidence for a force between two robots.
"""
from pathlib import Path

from .stage1 import save
import numpy as np
import pandas as pd
from .fields import DT, temporal
from .particle_fields import kernels, NODES, SIGNS
from .tracks import block_weights, records, sample


def by_id(pos, valid, spin, links, r, length=17.565):
    """Return (link, ID, radius, channel) with channels g, n W, signed T."""
    spin = np.asarray(spin)
    good = valid & np.isfinite(pos).all(axis=-1)
    p = np.where(good[..., None], pos, 0.)
    keep = good[:-1] & good[1:] & links[1:]
    x = np.linalg.norm(p, axis=-1)
    mid = (p[1:] + p[:-1])/2
    v = np.diff(p, axis=0)/DT
    m = np.linalg.norm(mid, axis=-1)
    cross = mid[..., 0]*v[..., 1] - mid[..., 1]*v[..., 0]
    tangential = np.divide(cross, m, out=np.zeros_like(m), where=m > 0)

    n = np.zeros((*keep.shape, len(r)))
    g = np.zeros_like(n)
    for a in NODES:
        k, _, dk, _, _ = kernels(r, x[:-1] + a*np.diff(x, axis=0), length)
        n += k/2
        g += dk/2
    wall = length-r < .25*4.87
    channels = np.stack((g, n*wall, n*(spin*tangential)[..., None]), axis=-1)
    channels *= keep[..., None, None]
    return temporal(channels.swapaxes(0, 1), 'jphi').swapaxes(0, 1)


def _products(a):
    """For each leading index, average over radius, retain full and diagonal."""
    summed = a.sum(axis=1)
    full = np.einsum('tri,trj->tij', summed, summed)
    diag = np.einsum('tbri,tbrj->tij', a, a)
    return np.stack((full, diag), axis=1)/a.shape[2]


def moments(a, weights):
    """Weighted full/diagonal moments for original fields and fluctuations.

    The time mean of each (ID, R, channel) is recomputed in every bootstrap
    sample within the recording. No new links are made at block boundaries.
    """
    t = len(a)
    raw = (weights @ _products(a).reshape(t, -1)).reshape(-1, 2, 3, 3)
    means = (weights @ a.reshape(t, -1)).reshape(-1, *a.shape[1:])
    return np.stack((raw, raw - _products(means)))


def parts(m):
    """Map (..., full/diagonal, 3, 3) to (..., T²/kappa/w, total/self/pair)."""
    full, diag = m[..., 0, :, :], m[..., 1, :, :]
    all_parts = np.stack((full, diag, full-diag), axis=-1)
    beta = np.linalg.solve(full[..., :2, :2], all_parts[..., :2, 2, :])
    result = np.concatenate((all_parts[..., 2:3, 2, :], beta), axis=-2)
    if not np.allclose(result[..., 0], result[..., 1] + result[..., 2], atol=1e-11, rtol=1e-11):
        raise ArithmeticError('ID split is not additive')
    return result


def _summaries(grams, series, size, error):
    # Axes of grams: spin, raw/fluct, estimate and bootstrap draws, full/diag, 3, 3.
    draws = np.concatenate((grams, grams.mean(axis=0, keepdims=True)))
    split = parts(draws)
    lo, hi = np.quantile(split[:, :, 1:], [.025, .975], axis=2)
    for i, spin in enumerate(('cw', 'ccw', 'both')):
        for j, signal in enumerate(('raw', 'fluct')):
            for k, metric in enumerate(('T2', 'kappa', 'w')):
                row = dict(series=series, N=size, spin=spin, signal=signal, metric=metric,
                           n_records=15 if size == '16-30' else 1, n_boot=split.shape[2]-1,
                           resample='records' if size == '16-30' else 'blocks_5s',
                           max_field_error=error)
                for c, name in enumerate(('total', 'self', 'pair')):
                    row[name] = split[i, j, 0, k, c]
                    row[name+'_lo'] = lo[i, j, k, c]
                    row[name+'_hi'] = hi[i, j, k, c]
                yield row


def run(data: Path, fields: Path, out: Path):
    """Use only the internal series, keeping the v2 fields as a sum check."""
    rows = []
    for series in (1, 2, 3):
        stages, errors = [], []
        for record in records(data, series):
            size = len(record[0])
            if not 16 <= size <= 30:
                continue
            with np.load(fields/f'S{series}_N{size}.npz', allow_pickle=False) as f:
                r = f['r']
                if not np.array_equal(f['signs'], SIGNS):
                    raise ValueError('Unexpected chirality order')
                reference = np.stack((f['dn'], f['n_link']*(record[-1]-r < .25*4.87),
                                      f['jphi']*f['signs'][:, None, None]), axis=-1)
            p, valid, spin, links, _ = sample(*record)
            contribution = by_id(p, valid, spin, links, r, record[-1])
            t = len(contribution)
            w = np.vstack((np.ones(t), block_weights(t, 62200 + series*100 + size)))/t
            groups = [contribution[:, spin == s] for s in SIGNS]
            summed = np.stack([a.sum(axis=1) for a in groups])
            error = np.max(np.abs(summed-reference))
            if not np.isfinite(error) or error > 1e-10:
                raise ArithmeticError(f'S{series}_N{size}: particle sum error {error}')
            grams = np.stack([moments(a, w) for a in groups])
            rows.extend(_summaries(grams, series, size, error))
            stages.append(grams[:, :, 0])
            errors.append(error)
        if len(stages) != 15:
            raise ValueError(f'Series {series} needs all 15 stages')
        # Equal weight per recording. Resample whole stages within one series.
        pool = np.stack(stages)
        idx = np.random.default_rng(62100+series).integers(15, size=(1000, 15))
        draws = np.concatenate((pool.mean(axis=0, keepdims=True), pool[idx].mean(axis=1)))
        rows.extend(_summaries(np.moveaxis(draws, 0, 2), series, '16-30', max(errors)))
    out.mkdir(parents=True, exist_ok=True)
    save(pd.DataFrame(rows), out/'flux_pairs.csv')
