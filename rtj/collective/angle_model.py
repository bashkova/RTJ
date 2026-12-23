"""Static controls conditional on the valid radii at each observed instant.

Starts and repairs use only radii, never the measured angular order. The
conditional updates preserve a uniform law on feasible angles. A finite chain
from a sequential start need not have reached equilibrium, particularly when
the feasible set has disconnected components.
"""
import numpy as np

from .geometry import D

ATTEMPTS = 32
SWEEPS = 8
TAU = 2 * np.pi


def _separations(r):
    """Minimum unsigned angular gaps. Zero denotes a redundant constraint."""
    left, right = r[:, :, None], r[:, None, :]
    # Radii are sorted, with missing entries last. A pair with r_i + r_j < D
    # cannot be separated even at diametrically opposite positions.
    impossible = (r[:, 0] + r[:, 1] < D) if r.shape[1] > 1 else np.zeros(len(r), bool)
    active = (np.abs(left - right) < D) & ~np.eye(r.shape[1], dtype=bool)
    active &= ~impossible[:, None, None]
    cosine = np.ones(active.shape)
    np.divide(left**2 + right**2 - D**2, 2 * left * right, out=cosine, where=active)
    gap = np.arccos(np.clip(cosine, -1, 1))
    # A tiny safety margin for projection roundoff. Exact diametric
    # constraints remain admissible.
    return np.minimum(np.pi, gap + 1.e-12 * active), impossible


def _uniform_free(others, minimum, rng):
    """Sample from the complement of the union of forbidden circular arcs.

    Sorted arc starts split the circle into gaps. Each gap starts after *all*
    preceding ends, including the last end wrapped around the origin. A
    uniform point measured along total free length chooses arcs in proportion
    to their length. If the free length is zero, return a random repair start
    and flag it for the caller.
    """
    u = rng.random(len(others))
    if not others.shape[1]:
        return TAU * u, np.ones(len(u), bool)
    starts = others - minimum
    starts += TAU * (starts < 0.)
    order = np.argsort(starts, axis=1)
    ends = np.take_along_axis(starts + 2 * minimum, order, axis=1)
    starts = np.take_along_axis(starts, order, axis=1)
    ends = np.maximum.accumulate(ends, axis=1)
    np.maximum(ends, ends[:, -1:] - TAU, out=ends)
    limits = np.concatenate((starts[:, 1:], starts[:, :1] + TAU), axis=1)
    lengths = np.cumsum(np.maximum(0., limits - ends), axis=1)
    total = lengths[:, -1]
    distance = u * total
    idx = np.arange(len(others)), (lengths > distance[:, None]).argmax(axis=1)
    theta = limits[idx] - (lengths[idx] - distance)
    return np.where(total > 0., theta % TAU, u * TAU), total > 0.


def _relax(theta, gap):
    """Separate overlaps at fixed radii by solving angular inequalities.

    For every constrained ordered pair i,j, use the initial counterclockwise
    arc a_ij and require x_j >= x_i + gap_ij - a_ij for the corrections x.
    Both directions are enforced. The maximum over paths of length <= n-1
    solves all constraints unless that ordering has a positive cycle.
    """
    arcs = theta[:, None, :] - theta[:, :, None]
    arcs += TAU * (arcs < 0.)
    # At exactly coincident starts, break the tie by particle order.
    arcs += TAU * ((arcs == 0) & np.tri(theta.shape[1], k=-1, dtype=bool))
    edges = np.where(gap > 0, gap - arcs, -np.inf)
    offsets = np.zeros_like(theta)
    for _ in range(theta.shape[1] - 1):
        next_min = (offsets[:, :, None] + edges).max(axis=1)
        if not (next_min > offsets).any():
            break
        np.maximum(offsets, next_min, out=offsets)
    residual = offsets[:, :, None] + edges - offsets[:, None, :]
    return (theta + offsets) % TAU, residual.max(axis=(1, 2)) <= 1.e-13


def _initial(gap, rng):
    theta = np.empty(gap.shape[:2])
    direct = np.ones(len(theta), dtype=bool)
    for i in range(theta.shape[1]):
        theta[:, i], feasible = _uniform_free(theta[:, :i], gap[:, i, :i], rng)
        direct &= feasible
    return theta, direct


def _mix(theta, gap, rng):
    # For single-site conditional draws exclude the current angle. Restrict
    # sorting to columns containing an actual constraint in at least one row.
    neighbors = [np.flatnonzero(row) for row in (gap > 0).any(axis=0)]
    for _ in range(SWEEPS):
        for i, j in enumerate(neighbors):
            angle, free = _uniform_free(theta[:, j], gap[:, i, j], rng)
            theta[:, i] = np.where(free, angle, theta[:, i])


def draw_angles(radii, replicas, rng):
    """Draw independent starts for each replica and frame, with diagnostics.

    Input radii (frames, robots) in cm with NaN for missing observations.
    Return coordinates (replicas, frames, robots, 2), with NaNs for missing
    robots or a whole failed frame, and boolean flags (replicas, frames).
    'relaxed' marks an attempted repair, even if it did not converge.
    'impossible' is a proven pairwise obstruction, not all infeasibility.
    """
    radii = np.asarray(radii, float)
    if (radii.ndim != 2 or not all(radii.shape) or replicas < 1
            or np.isinf(radii).any() or (radii < 0).any()):
        raise ValueError('Need nonnegative radii (or NaN) and a positive replica count')
    shape = (replicas,) + radii.shape
    order = np.argsort(radii, axis=1, kind='stable')
    r = np.take_along_axis(radii, order, axis=1)
    minimum, bad = _separations(r)
    gap = np.tile(minimum, (replicas, 1, 1))
    impossible = np.tile(bad, replicas)
    initial = impossible.copy()
    relaxed = np.zeros(len(gap), bool)
    restarted = relaxed.copy()
    theta = np.full(gap.shape[:2], np.nan)
    pending = np.flatnonzero(~impossible)
    for attempt in range(ATTEMPTS):
        if not pending.size:
            break
        candidates, good = _initial(gap[pending], rng)
        repair = pending[~good]
        if attempt:
            restarted[pending] = True
        else:
            initial[repair] = True
        if repair.size:
            relaxed[repair] = True
            candidates[~good], fixed = _relax(candidates[~good], gap[repair])
            good[~good] = fixed
        theta[pending[good]] = candidates[good]
        pending = pending[~good]
    failed = impossible.copy()
    failed[pending] = True
    success = ~failed
    if success.any():
        state = theta[success]
        _mix(state, gap[success], rng)
        theta[success] = state
    angles = np.take_along_axis(theta.reshape(shape), order.argsort(axis=1)[None], axis=2)
    xy = radii[None, ..., None] * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    flags = dict(init_failed=initial, relaxed=relaxed, restarted=restarted,
                 failed=failed, impossible=impossible)
    return xy, {name: flag.reshape(shape[:2]) for name, flag in flags.items()}
