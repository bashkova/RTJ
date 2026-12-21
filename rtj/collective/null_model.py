"""Static geometric controls. No trajectory, fitting or motion model is used."""

from __future__ import annotations

import numpy as np

MAX_PROBES = 16_384
MAX_ATTEMPTS = 2_000
PAIR_COUNT = 1_000_000
CONFIGS = 1_000


def _points(rng, radius, count, batch):
    """IID points uniform in area, including the radial Jacobian."""
    draws = rng.random((count, batch, 2))
    r = radius * np.sqrt(draws[..., 0])
    theta = 2 * np.pi * draws[..., 1]
    return np.stack((r * np.cos(theta), r * np.sin(theta)), axis=-1)


def reference_uniform(radius, diameter, edges, seed, pairs=PAIR_COUNT):
    """Bin masses for all possible pairs of independent uniform points.

    Distances and bin edges are in units of the robot diameter. The divisor
    includes all pairs outside the displayed interval too.
    """
    if not (0 < diameter < np.inf and 0 < radius < np.inf and pairs > 0):
        raise ValueError("Invalid pair count or length scale")
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not (np.diff(edges) > 0).all():
        raise ValueError("Need strictly increasing bin edges")
    rng = np.random.default_rng(seed)
    hist = np.zeros(len(edges) - 1, dtype=np.int64)
    for start in range(0, pairs, 65_536):
        z = _points(rng, radius, min(pairs - start, 65_536), 2)
        dx, dy = (z[:, 0] - z[:, 1]).T
        hist += np.histogram(np.hypot(dx, dy) / diameter, edges)[0]
    return hist / pairs


def _place(rng, n, count, radius, diameter, probes):
    """Attempt count independent sequential placements; return successes."""
    positions = np.empty((count, n, 2), dtype=float)
    live = np.arange(count)
    for i in range(n):
        waiting = live
        made = 0
        while waiting.size and made < probes:
            # Vectorize independent placements. For each configuration always
            # retain the FIRST feasible draw. No sorting by free area or radius.
            batch = min(1 + made, 16_384 // len(waiting) or 1, probes - made)
            points = _points(rng, radius, len(waiting), batch)
            distances2 = (
                (points[:, :, None, 0] - positions[waiting, None, :i, 0]) ** 2
                + (points[:, :, None, 1] - positions[waiting, None, :i, 1]) ** 2
            )
            blocked = (distances2 < diameter**2).any(axis=2)
            accepted = ~blocked.all(axis=1)
            first = blocked.argmin(axis=1)
            positions[waiting[accepted], i] = points[accepted, first[accepted]]
            waiting = waiting[~accepted]
            made += batch
        if waiting.size:
            # Discard the whole partial configuration upon reaching the cap.
            live = live[~np.isin(live, waiting)]
        if not live.size:
            break
    return positions[live]


def rsa(n, radius, diameter, seed, configs=CONFIGS, *,
        max_probes=MAX_PROBES, max_attempts=MAX_ATTEMPTS):
    """Sequential random adsorption (RSA) in a circle accessible to centres.

    Produce independent static configurations, NOT a sample uniform on the
    space of hard-disc configurations. Random relabelling after placement
    makes the disk index exchangeable, avoiding order effects for P5.

    Returns (positions, attempts). On exhaustion return (None, attempts),
    never a smaller control sample or a replacement geometric null.
    """
    positions, attempts, _ = _rsa_counted(
        n, radius, diameter, seed, configs, max_probes=max_probes, max_attempts=max_attempts
    )
    return positions, attempts


def _rsa_counted(n, radius, diameter, seed, configs=CONFIGS, *,
                 max_probes=MAX_PROBES, max_attempts=MAX_ATTEMPTS):
    if min(n, configs, max_probes, max_attempts) < 1:
        raise ValueError("Counts and limits must be positive")
    if not (0 < radius < np.inf and 0 < diameter < np.inf):
        raise ValueError("Invalid length scale")
    rng = np.random.default_rng(seed)
    result = np.empty((configs, n, 2), dtype=float)
    done = attempts = 0
    while done < configs and attempts < max_attempts:
        count = min(configs - done, max_attempts - attempts)
        good = _place(rng, n, count, radius, diameter, max_probes)
        attempts += count
        result[done:done + len(good)] = good
        done += len(good)
    if done < configs:
        return None, attempts, done
    order = rng.permuted(np.broadcast_to(np.arange(n), (configs, n)), axis=1)
    return result[np.arange(configs)[:, None], order], attempts, done


def reference_hist(radius=17.565, seed=421):
    """P1 denominator for 62 fixed 0.05D-wide bins from 0.90 to 4.00D."""
    from .geometry import PAIR_EDGES

    return reference_uniform(radius, 4.87, PAIR_EDGES, seed)


def _summary(values):
    finite = values[np.isfinite(values)]
    if not finite.size:
        return dict(null_mean=np.nan, null_lo=np.nan, null_hi=np.nan)
    lo, hi = np.quantile(finite, [0.025, 0.975])
    return dict(null_mean=float(finite.mean()), null_lo=float(lo), null_hi=float(hi))


def null_model(n, reference, radius=17.565, seed=422):
    """Evaluate the same static statistics as observations on 1000 RSA draws.

    Each frame is one independent configuration. Intervals describe pointwise
    configuration variability, not uncertainty in the Monte Carlo mean.
    P5 uses the separately evaluated sign permutation control.
    """
    from .geometry import spatial_stats

    positions, attempts, successes = _rsa_counted(n, radius, 4.87, seed + n)
    diagnostics = dict(
        attempts=attempts, successes=successes,
        status="ok" if positions is not None else "unavailable",
    )
    if positions is None:
        return [], [], diagnostics

    valid = np.ones(positions.shape[:2], dtype=bool)
    stats, profiles = spatial_stats(positions, valid, None, reference, radius)
    scalars = [
        dict(param=p, subgroup=sub, **_summary(values))
        for (p, sub), values in stats.items()
    ]
    curves = [
        dict(param=p, subgroup="all", x=float(x), **_summary(column))
        for p, (bins, values) in profiles.items()
        for x, column in zip(bins, values.T, strict=True)
    ]
    return scalars, curves, diagnostics
