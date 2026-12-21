"""Instantaneous order parameters on the 0.2 s grid, in centimetres."""
import numpy as np

D = 4.87
PAIR_EDGES = np.arange(18, 81, dtype=float) / 20
RADIAL_EDGES = np.arange(19, dtype=float)
N_PERMUTATIONS = 1000


def _divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, where=b > 0, out=np.full(a.shape, np.nan))


def _histogram(x, valid, edges):
    """Frame-wise counts, with the right edge included in the last bin."""
    keep = valid & (x >= edges[0]) & (x <= edges[-1])
    t, j = np.nonzero(keep)
    width = len(edges) - 1
    k = np.minimum(np.searchsorted(edges, x[t, j], side='right') - 1, width - 1)
    return np.bincount(t * width + k, minlength=len(x) * width).reshape(-1, width)


def _cluster_totals(valid, contact, i, j):
    """Propagate the smallest vertex label in each connected component."""
    t, edge = np.nonzero(contact)
    left, right = t * valid.shape[1] + i[edge], t * valid.shape[1] + j[edge]
    labels = np.arange(valid.size)
    while True:
        smaller = np.minimum(labels[left], labels[right])
        if np.array_equal(labels[left], labels[right]):
            break
        np.minimum.at(labels, left, smaller)
        np.minimum.at(labels, right, smaller)
        labels = labels[labels]
    # Invalid vertices have no edges. Remove their singleton components.
    size = np.bincount(labels, minlength=valid.size)[labels].reshape(valid.shape)
    return (size * valid).sum(1), ((size >= 3) & valid).sum(1)


def _frames(pos, valid):
    """Use unordered pairs. Drop invalid vertices and their incident pairs."""
    i, j = np.triu_indices(valid.shape[1], 1)
    # Round only at machine precision to stabilize exact bin boundaries
    # after rotation of a synthetic configuration.
    r = np.round(np.linalg.norm(pos, axis=-1), 12)
    d = np.round(np.linalg.norm(pos[:, i] - pos[:, j], axis=-1) / D, 12)
    pair_valid = valid[:, i] & valid[:, j]
    contact = pair_valid & (d < 1.10)
    return i, j, r, d, pair_valid, contact


def _statistics(valid, weights, reference, radius, frames):
    i, j, r, d, pair_valid, contact = frames

    def pool(x):
        return x.astype(float) if weights is None else weights @ x.astype(float)

    robots, pairs = pool(valid.sum(1)), pool(pair_valid.sum(1))
    # The denominator counts *all* eligible pairs, including distances
    # outside the displayed interval. The reference uses the same convention.
    hist = pool(_histogram(d, pair_valid, PAIR_EDGES))
    g = _divide(hist, pairs[:, None] * np.asarray(reference))
    centers = (PAIR_EDGES[1:] + PAIR_EDGES[:-1]) / 2
    shell = g[:, centers < 1.30]
    index = np.argmax(np.where(np.isfinite(shell), shell, -np.inf), axis=1)
    height = shell[np.arange(len(shell)), index]
    location = np.where(height > 0, centers[index], np.nan)

    areas = np.pi * np.diff(RADIAL_EDGES**2)
    rho = _divide(pool(_histogram(r, valid, RADIAL_EDGES)), robots[:, None] * areas)
    cluster, large = _cluster_totals(valid, contact, i, j)
    scalars = {
        ('P1', 'peak_height'): height,
        ('P1', 'peak_position'): location,
        ('P2', 'mean_radius'): _divide(pool(np.where(valid, r, 0).sum(1)), robots),
        ('P3', 'all'): _divide(pool(((r > round(radius - .25 * D, 12)) & valid).sum(1)), robots),
        ('P4', 'mean_size'): _divide(pool(cluster), robots),
        ('P4', 'share_ge3'): _divide(pool(large), robots),
        ('P10', 'all'): _divide(pool(contact.sum(1)), pairs),
    }
    curves = {
        'P1': (centers, g),
        'P2': ((RADIAL_EDGES[1:] + RADIAL_EDGES[:-1]) / 2, rho),
    }
    return scalars, curves


def spatial_stats(pos, valid, weights, reference, radius=17.565):
    """One result per row of frame weights, or one per frame if weights is None."""
    valid = np.asarray(valid, dtype=bool)
    return _statistics(valid, weights, reference, radius, _frames(np.asarray(pos), valid))


def _order(pos, valid, r):
    """Canonical trajectory order for reproducible finite random permutations.

    Use the earliest frame with a nonzero radius as an anchor. Resolve radial
    ties in the frame of the anchor and consider both orientations of the arena.
    Identical trajectories have identical incident contact histories.
    """
    radii = np.where(valid, r, -1.)
    live = np.flatnonzero(radii.max(1) > 0)
    if not len(live):
        return np.lexsort(valid[::-1])
    t = live[0]
    if len(np.unique(radii[t])) == len(radii[t]):
        return np.argsort(radii[t])
    best, order = None, None
    for anchor in np.flatnonzero(radii[t] == radii[t].max()):
        x, y = pos[t, anchor] / np.linalg.norm(pos[t, anchor])
        xy = np.round(pos @ np.array([[x, -y], [y, x]]), 10)
        for side in (-1, 1):
            aligned = np.where(valid[..., None], xy * [1, side], -100.)
            keys = aligned.transpose(1, 0, 2).reshape(len(radii[t]), -1)
            idx = np.lexsort(keys.T[::-1])
            candidate = tuple(keys[idx].ravel())
            if best is None or candidate < best:
                best, order = candidate, idx
    return order


def _sorting(pos, valid, spin, weights, frames, seed):
    """P5. Relabel robots once per permutation and keep the labels over time."""
    i, j, r, _, _, contact = frames
    count = contact.sum(1)
    if not count.sum():
        return np.full(len(weights), np.nan), np.nan, np.nan
    spin = np.asarray(spin)
    order = _order(pos, valid, r)
    rank = np.argsort(order)
    minority = min((spin < 0).sum(), (spin > 0).sum())
    rng = np.random.default_rng(seed)
    # Sampling the minority indices uniformly gives the same distribution as
    # shuffling all signs. Its equality matrix is unchanged by a global reversal.
    template = np.arange(len(spin)) < minority
    shuffled = rng.permuted(np.tile(template, (N_PERMUTATIONS, 1)), axis=1)
    equal = shuffled[:, rank[i]] == shuffled[:, rank[j]]
    permuted = equal.astype(float) @ contact.sum(0) / count.sum()
    lo, hi = np.quantile(permuted - permuted.mean(), [.025, .975])
    # Linearity allows the same 1000 shuffled labelings to be used in each
    # bootstrap sample, with each sample's own number of contact pair-frames.
    contrast = (spin[i] == spin[j]).astype(float) - equal.mean(0)
    by_frame = contact.astype(float) @ contrast
    return _divide(weights @ by_frame, weights @ count), lo, hi


def _row(param, subgroup, samples, n_frames):
    draws = samples[1:]
    draws = draws[np.isfinite(draws)]
    lo, hi = np.quantile(draws, [.025, .975]) if len(draws) else (np.nan, np.nan)
    return dict(param=param, subgroup=subgroup, value=samples[0],
                lo=lo, hi=hi, n_frames=n_frames)


def geometry(pos, valid, spin, weights, reference, radius=17.565, seed=123):
    """Estimate P1–P5 and P10 with caller-provided bootstrap multiplicities."""
    pos, valid = np.asarray(pos), np.asarray(valid, dtype=bool)
    frames = _frames(pos, valid)
    w = np.vstack((np.ones(len(pos)), weights))
    values, profiles = _statistics(valid, w, reference, radius, frames)
    sort, lo, hi = _sorting(pos, valid, spin, w, frames, seed)
    n_pair = int(frames[4].any(1).sum())
    n_contact = int(frames[5].any(1).sum())
    n_vertex = int(valid.any(1).sum())

    def size(param):
        return n_pair if param in ('P1', 'P10') else n_vertex

    scalars = [_row(p, subgroup, draws, size(p))
               for (p, subgroup), draws in values.items()]
    scalars.append(dict(_row('P5', 'all', sort, n_contact), perm_lo=lo, perm_hi=hi))
    curves = [dict(_row(p, 'all', draws, size(p)), x=x)
              for p, (centers, profile) in profiles.items()
              for x, draws in zip(centers, profile.T)]
    return scalars, curves
