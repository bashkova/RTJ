"""Secondary Cartesian maps for held-out recordings.

Each lattice point inside the disk has quadrature weight 4 cm², including
points near the wall. A particle's Gaussian is renormalised on these nodes
at each evaluation. This preserves the total number under the discrete
area sum. The lattice approximates the disk and does not impose a local
zero-normal-current condition at its edge. These maps are descriptive
only and do not enter the radial conservation check or closure selection.

Output axes are (spin, time, node). rho is in robots/cm² on sample times,
jx and jy in robots/(cm s) on half steps. Both components use physical
coordinate signs, independent of the spin label. Times start at the first
retained sample after calibration. Temporal smoothing is Gaussian (1 s)
with even continuation about the first and last sample times.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .fields import DT, SIGNS, temporal
from .particle_fields import NODES

STEP = 2.
SIGMA = 4.87
CHUNK = 32


def _grid(length):
    half = int(np.floor(length / STEP))
    axis = STEP * np.arange(-half, half + 1)
    x, y = np.meshgrid(axis, axis)
    inside = x*x + y*y <= length*length
    return np.column_stack((x[inside], y[inside]))


def _weights(pos, nodes):
    """Return one Gaussian per particle, with unit discrete area integral."""
    w = cdist(pos.reshape(-1, 2), nodes, metric='sqeuclidean')
    w *= -.5 / SIGMA**2
    np.exp(w, out=w)
    w /= STEP**2 * w.sum(axis=1, keepdims=True)
    return w.reshape(*pos.shape[:-1], len(nodes))


def _maps(pos, valid, spin, links, length):
    pos, valid = np.asarray(pos, float), np.asarray(valid, bool)
    spin, links = np.asarray(spin), np.asarray(links, bool)
    if (valid.ndim != 2 or len(valid) < 2 or pos.shape != (*valid.shape, 2)
            or spin.shape != (valid.shape[1],) or links.shape != valid.shape
            or not np.isin(spin, SIGNS).all() or not np.isfinite(length) or length <= 0):
        raise ValueError('Invalid sampled tracks or arena radius')

    nodes = _grid(length)
    valid = valid & np.isfinite(pos).all(axis=2)
    pos = np.where(valid[..., None], pos, 0.)
    certified = valid[:-1] & valid[1:] & links[1:]
    delta = np.diff(pos, axis=0)
    velocity = delta * certified[..., None] / DT
    rho = np.empty((2, len(pos), len(nodes)))
    flux = np.empty((2, len(delta), len(nodes), 2))
    # Bound temporary arrays in both the position and the link quadrature.
    for start in range(0, len(pos), CHUNK):
        sl = slice(start, start + CHUNK)
        w = _weights(pos[sl], nodes)
        for i, sign in enumerate(SIGNS):
            rho[i, sl] = np.einsum('tr,trp->tp', valid[sl] & (spin == sign), w)
        if start >= len(delta):
            break
        base = pos[:-1][sl]
        w = _weights(base + NODES[0] * delta[sl], nodes)
        w += _weights(base + NODES[1] * delta[sl], nodes)
        for i, sign in enumerate(SIGNS):
            v = velocity[sl] * (spin == sign)[None, :, None]
            flux[i, sl] = .5 * np.einsum('trc,trp->tpc', v, w)

    rho = temporal(rho, 'rho')
    flux = temporal(flux, 'jphi')  # even reflection for staggered samples
    counts = np.stack([valid[:, spin == s].sum(axis=1) for s in SIGNS])
    total_v = np.stack([velocity[:, spin == s].sum(axis=1) for s in SIGNS])
    if not (np.allclose(STEP**2 * rho.sum(axis=2), temporal(counts, 'rho'),
                        rtol=0, atol=1e-10)
            and np.allclose(STEP**2 * flux.sum(axis=2), temporal(total_v, 'jphi'),
                            rtol=0, atol=1e-10)):
        raise ArithmeticError('Inconsistent Cartesian map integrals')
    return dict(x=nodes[:, 0], y=nodes[:, 1], signs=np.asarray(SIGNS),
                time=DT * np.arange(len(pos)), t_mid=DT * (np.arange(len(delta)) + .5),
                length_cm=length, step_cm=STEP, sigma_cm=SIGMA, sigma_s=1.,
                rho=rho, jx=flux[..., 0], jy=flux[..., 1])


def build(pos, valid, spin, links, length, label, out):
    """Write maps/<label>.npz and return the time means at each spin and node."""
    f = _maps(pos, valid, spin, links, length)
    folder = Path(out) / 'maps'
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f'{label}.npz', **f)
    rho, jx, jy = (f[name].mean(axis=1) for name in ('rho', 'jx', 'jy'))
    return [dict(recording=label, spin=sign, x_cm=x, y_cm=y, rho_cm2=rho[i, p],
                 jx_cm_s=jx[i, p], jy_cm_s=jy[i, p])
            for i, sign in enumerate(('cw', 'ccw'))
            for p, (x, y) in enumerate(zip(f['x'], f['y']))]
