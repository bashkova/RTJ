"""Conditional M0 forecasts, one row per selected episode.

A trial contributes only its first qualifying onset in the recorded region.
The chance of such an onset uses all 200 trials. Each prediction interval
and categorical distribution uses its own nonmissing matched trials.
"""
import numpy as np
import pandas as pd

from . import detect, sim
from .stats import MEASURES


REPEATS = 200
CHUNK = 64
# One second to the original onset, up to one more to the forecast onset,
# five seconds of contact and one second of post-separation motion.
STEPS = 5 + 5 + 25 + 5
INDEX = {name: i for i, name in enumerate(detect.FIELDS)}


def _numeric(values, observed, name, dst):
    """Rowwise linear quantiles without per-episode Python loops."""
    ordered = np.sort(values, axis=1)
    n = np.isfinite(ordered).sum(axis=1)
    rows = np.arange(len(n))
    def quantile(p):
        loc = np.maximum(0, n-1)*p
        i = loc.astype(np.intp)
        a = ordered[rows, i]
        b = ordered[rows, np.ceil(loc).astype(np.intp)]
        return a + (b-a)*(loc-i)
    lo, hi = quantile(.05), quantile(.95)
    dst[name+'_n'] = n
    dst[name+'_p05'] = lo
    dst[name+'_p95'] = hi
    dst[name+'_outside'] = np.where(np.isfinite(observed) & (n > 0),
                                     (observed < lo) | (observed > hi), np.nan)


def _summarize(df, events, warm):
    n = len(df)
    rep = events[:, INDEX['rep']].astype(np.intp)
    owner = rep // REPEATS
    matched = np.bincount(owner, minlength=n)
    known = events[:, INDEX['known']] == 1
    dst = dict(matched=matched, p_match=matched / REPEATS,
               matched_known=np.bincount(owner[known], minlength=n),
               warm1=warm[:, 0], warm2=warm[:, 1])

    # The detector yields at most one match per trial, so each assigned
    # element is unique. Preserve individual slots i, j across all draws.
    work = np.full((n, REPEATS), np.nan)
    for name in MEASURES:
        observed = df[name].to_numpy(dtype=float)
        values = events[:, INDEX[name]]
        if name == 'duration':
            capped = known & (events[:, INDEX['z']] == 2) & (events[:, INDEX['stop']] == 4)
            values = np.where(capped, 5., values)
            measured = (df.z == 2) & (df.stop == 4) & df.known.eq(True)
            observed = np.where(measured, 5., observed)
        work.flat[rep] = values
        _numeric(work, observed, name, dst)

    for name, labels in [('fate', ('pass', 'stall', 'other')),
                         ('side', ('side1', 'side2', 'both', 'neither'))]:
        category = events[:, INDEX[name]]
        total = np.bincount(owner[np.isfinite(category)], minlength=n)
        dst[name+'_n'] = total
        for code, label in enumerate(labels, 1):
            count = np.bincount(owner[category == code], minlength=n)
            dst['p_'+label] = np.divide(count, total, out=np.full(n, np.nan), where=total > 0)
    return pd.DataFrame(dst, index=df.index)


def forecast(st, profiles, pos, angle, df, sigma, seed):
    """Append conditional bands, probabilities and support to isolated episodes.

    The input has one stage, eligible pairs and local batch indices in rep.
    The forecast has no third robot and no recording losses. Undefined
    comparisons are missing, never counted as covered by the interval.
    """
    if df.empty:
        empty = pd.DataFrame(columns=detect.FIELDS)
        extra = _summarize(empty, np.empty((0, detect.NF)), np.empty((0, 2), bool))
        extra.index = df.index
    else:
        mask = np.ones((STEPS+1, 2), bool)
        results = []
        for offset in range(0, len(df), CHUNK):
            sub = df.iloc[offset:offset+CHUNK]
            indices = [sub[key].to_numpy(dtype=np.intp) for key in ('rep', 't', 'i', 'j')]
            batch = sim.conditional_many(st, profiles, pos, angle, *indices,
                                         [*seed, offset], repeats=REPEATS, steps=STEPS)
            if batch.status != 'ok':
                raise ValueError(f'Cannot simulate eligible pair: {batch.status}')
            zones = np.repeat(sub.z.to_numpy(dtype=np.int64), REPEATS)
            matches = detect.scan(batch.pos, batch.angle, mask, mask, *detect.BASE,
                                  sigma, False, zones)
            results.append(_summarize(sub, matches, batch.warm))
            del batch
        extra = pd.concat(results)
    return pd.concat([df, extra], axis=1, verify_integrity=True)
