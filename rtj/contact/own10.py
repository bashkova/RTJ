"""Fit the Gaussian M0 population on fully free native-frame triples only."""
import numpy as np

from ..collective.agent_motion import BLOCK, DT, MIN_ANCHORS
from .free_anchors import free_anchors


def _free_spin(angle, t, stride):
    """Count each native increment inside eligible triples exactly once."""
    starts = np.union1d(t - stride, t)
    k = (starts[:, None] + np.arange(stride)).ravel()
    delta = angle[k+1] - angle[k]
    return int(np.sign(np.arctan2(np.sin(delta), np.cos(delta)).sum()))


def _angular(theta):
    """M0 angular regression with one pair of velocities per free triple."""
    delta = np.diff(theta, axis=1)
    before, after = (np.arctan2(np.sin(delta), np.cos(delta)) / DT).T
    mu = .5 * (before.mean() + after.mean())
    x, y = before - mu, after - mu
    den = x @ x
    phi = (x @ y) / den if den > 1e-10 else 0.
    if not np.isfinite(phi) or abs(phi) >= 1:
        phi = 0.
    return mu, phi, y - phi*x


def _profile(pos, angle, t, stride):
    spin = _free_spin(angle, t, stride)
    if not spin:
        return None
    triples = t[:, None] + np.array([-stride, 0, stride])
    theta = angle[triples]
    e = np.column_stack((np.cos(theta[:, 1]), np.sin(theta[:, 1])))
    axes = np.stack((e, spin * e[:, ::-1] * [-1., 1.]), axis=1)
    velocity = np.diff(pos[triples], axis=1) / DT
    before = np.einsum('tij,tj->ti', axes, velocity[:, 0])
    after = np.einsum('tij,tj->ti', axes, velocity[:, 1])
    centered = before - before.mean(axis=0)
    den = np.sum(centered**2)
    if den <= 1e-10:
        return None
    rho = np.sum(centered * (after - after.mean(axis=0))) / den
    if not np.isfinite(rho) or abs(rho) >= 1:
        return None
    body = after - rho * before
    h, g = body.mean(axis=0)
    eps = body - [h, g]
    mu, phi, angular = _angular(theta)
    params = np.array([rho, h, g, mu, phi])
    residuals = np.column_stack((eps, angular))
    if not (np.isfinite(params).all() and np.isfinite(residuals).all()):
        raise ValueError('Nonfinite parameter or residual on a free triple')
    # Keep the M0 profile schema. A five-row block is optional for Gaussian noise.
    starts = np.flatnonzero(t[BLOCK-1:] - t[:1-BLOCK] == (BLOCK-1)*stride)
    return dict(spin=spin, params=params.tolist(), count=len(t),
                sigma=float(np.sqrt(np.mean(eps**2))),
                sdw=float(np.sqrt(np.mean(angular**2))),
                residuals=residuals.tolist(), block_starts=starts.tolist())


def fit_free(pos, angle, valid, radius, stride, ids, label):
    """Return one M0 profile per eligible ID, in the supplied ID order.

    All input arrays are native; y is up and headings in radians are positive
    counterclockwise. Stride spans 0.2 s. Radius is accessible to centres in cm.
    Only a single-robot assay can explicitly omit the wall test (radius=None).
    The caller must verify both spins are present in the combined population.
    """
    x = np.asarray(pos, dtype=float)
    theta = np.asarray(angle, dtype=float)
    mask = np.asarray(valid)
    ids = np.asarray(ids)
    if (x.ndim != 3 or x.shape[-1] != 2 or x.shape[1] == 0
            or theta.shape != x.shape[:2] or mask.shape != theta.shape
            or ids.shape != (x.shape[1],) or len(np.unique(ids)) != len(ids)
            or not np.isin(mask, [False, True]).all()):
        raise ValueError('Expected native arrays, a visibility mask and unique IDs')
    if radius is None and len(ids) != 1:
        raise ValueError('A centre-accessible radius is required for a swarm')
    limit = np.finfo(float).max if radius is None else radius
    seen = mask.astype(bool) & np.isfinite(theta)
    profiles = []
    for i, rid in enumerate(ids.tolist()):
        t = free_anchors(x, seen, limit, stride, i)
        if len(t) < MIN_ANCHORS:
            continue
        profile = _profile(x[:, i], theta[:, i], t, int(stride))
        if profile is not None:
            profiles.append(dict(label=str(label), n=len(ids), id=rid,
                                 wall_checked=radius is not None, **profile))
    return profiles
