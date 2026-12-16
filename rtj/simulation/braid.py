"""Projected braid crossings and proximity graphs on a common time grid."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from rtj.local.drift_transfer import ALPHA, DIAMETER


AXES = (np.arange(8) + .5) * (np.pi / 8)


def _order(projection, tolerance):
    """Keep the previous strict order across ties. Ignore ties at either end."""
    side = projection > 0
    ties = np.abs(projection) <= tolerance
    if ties.any():
        last = np.maximum.accumulate(np.where(ties, -1, np.arange(side.shape[1])), axis=1)
        first = np.argmin(ties, axis=1)[:, None]
        side = np.take_along_axis(side, np.maximum(last, first), axis=1)
    return side


def _crossings(x, y, duration):
    """Rows are unordered robot pairs, columns are times."""
    det = x[:, :-1] * y[:, 1:] - y[:, :-1] * x[:, 1:]
    dot = x[:, :-1] * x[:, 1:] + y[:, :-1] * y[:, 1:]
    eps = 32 * np.finfo(float).eps
    if np.any((dot <= 0) & (np.abs(det) <= eps * np.abs(dot))):
        raise ValueError("Coincident centres on a linear segment give an undefined braid")
    tolerance = eps * (np.abs(x) + np.abs(y))
    count = signed = 0
    for angle in AXES:
        order = _order(x * np.cos(angle) + y * np.sin(angle), tolerance)
        changes = order[:, 1:] != order[:, :-1]
        count += np.count_nonzero(changes)
        signed += np.sign(det[changes]).sum()
    return float(count / (len(AXES) * duration)), float(signed / (len(AXES) * duration))


def _graphs(edges, i, j, n):
    """One disjoint sparse graph per time step, keeping isolated vertices."""
    frames = edges.shape[1]
    pair, time = np.nonzero(edges)
    a, b = time * n + i[pair], time * n + j[pair]
    size = frames * n
    graph = csr_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(size, size))
    number, labels = connected_components(graph, directed=False)
    largest = np.bincount(labels)[labels].reshape(frames, n).max(axis=1)
    return float(largest.mean() / n), float(number / frames)


def metrics(pos, step=0.2):
    """Summarise tracked centres (frames, robots, 2) in cm, sampled every step seconds.

    For each of eight equally spaced axes, count pairwise order changes over
    piecewise linear paths. A crossing is positive when the relative vector
    rotates towards increasing polar angle in the supplied coordinates.
    The unsigned and signed totals per second are averaged across the axes.
    A projection crossing alone gives no evidence of a physical collision.

    Graphs use strict separation below 1.10 diameters at step endpoints,
    excluding the initial condition. Each robot contributes one vertex.
    """
    p = np.asarray(pos, dtype=float)
    if p.ndim != 3 or p.shape[2] != 2 or len(p) < 2 or p.shape[1] < 1:
        raise ValueError("Expected (T,N,2) positions for T >= 2 and N >= 1")
    if not np.isfinite(p).all() or not np.isfinite(step) or step <= 0:
        raise ValueError("Need finite coordinates and a positive time step")
    n = p.shape[1]
    i, j = np.triu_indices(n, 1)
    x, y = p.transpose(2, 1, 0)
    x, y = x[i] - x[j], y[i] - y[j]
    crossings, writhe = _crossings(x, y, (len(p) - 1) * step)
    edges = x[:, 1:]**2 + y[:, 1:]**2 < (ALPHA * DIAMETER)**2
    fraction, components = _graphs(edges, i, j, n)
    return dict(crossings_s=crossings, writhe_s=writhe,
                largest_fraction=fraction, components=components)
