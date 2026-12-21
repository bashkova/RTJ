"""Reflected line density and measured line currents, not areal densities."""
from __future__ import annotations

import numpy as np
from .fields import temporal, DT

SIGNS = (-1, 1)
NODES = (.5 - 1/np.sqrt(12), .5 + 1/np.sqrt(12))


def kernels(grid, x, length):
    """K+, K-, d_R K+, d_R K-, d_RR K+ for unit Gaussian width (cm)."""
    x = np.asarray(x)[..., None]
    plus, minus = [], []
    for side, dest in ((1, plus), (-1, minus)):
        g = np.zeros(x.shape[:-1] + (len(grid),))
        d, dd = np.zeros_like(g), np.zeros_like(g)
        for k in (-1, 0, 1):
            z = grid - side*x - 2*k*length
            y = np.exp(-.5*z*z)/np.sqrt(2*np.pi)
            g += y
            d -= z*y
            dd += (z*z-1)*y
        dest.extend([g, d, dd])
    return (plus[0]+minus[0], plus[0]-minus[0], plus[1]+minus[1],
            plus[1]-minus[1], plus[2]+minus[2])


def quotient(d, residual):
    """Equal weights for all radius and time points, one answer per sign."""
    denom = d.var(axis=(1, 2))
    mse = (residual**2).mean(axis=(1, 2))
    return np.divide(mse, denom, out=np.full_like(mse, np.nan), where=denom > 0)


def particles(pos, valid, spin, links, length=17.565):
    """All arrays use (spin, time, R). Time differences and fluxes live on links."""
    pos, valid = np.asarray(pos, float), np.asarray(valid, bool)
    spin, links = np.asarray(spin), np.asarray(links, bool)
    if (valid.ndim != 2 or pos.shape != (*valid.shape, 2)
            or len(pos) < 2 or links.shape != valid.shape
            or spin.shape != (pos.shape[1],) or not np.isin(spin, SIGNS).all()):
        raise ValueError('Invalid trajectories, flags or spin')
    valid = valid & np.isfinite(pos).all(axis=2)
    pos = np.where(valid[..., None], pos, 0.)
    edges = np.append(np.arange(0., length), length)
    r = (edges[:-1]+edges[1:])/2
    x = np.linalg.norm(pos, axis=2)
    dx = np.diff(x, axis=0)
    cert = valid[:-1] & valid[1:] & links[1:]
    midpoint = (pos[:-1]+pos[1:]) / 2
    velocity = np.diff(pos, axis=0)/DT
    m = np.linalg.norm(midpoint, axis=2)
    cross = midpoint[..., 0]*velocity[..., 1] - midpoint[..., 1]*velocity[..., 0]
    vphi = np.divide(cross, m, out=np.zeros_like(m), where=m > 0.)

    def pool(w, y):
        return np.stack([np.einsum('ti,tir->tr', w*(spin == s), y) for s in SIGNS])

    even = kernels(r, x, length)[0]
    n_raw = pool(valid, even)
    change = pool(cert, np.diff(even, axis=0))/DT
    gains = pool(valid[1:] & ~cert, even[1:])
    losses = pool(valid[:-1] & ~cert, even[:-1])
    source_raw = (gains-losses)/DT
    # Evaluate measured velocities on the radial path, independently of n(t+dt)-n(t).
    def quadrature(a):
        e, o, de, do, dde = kernels(r, x[:-1]+a*dx, length)
        return dict(n_link=pool(cert, e), dn=pool(cert, de), ddn=pool(cert, dde),
                    phi=pool(cert*dx/DT, o), div=pool(cert*dx/DT, do), jphi=pool(cert*vphi, e))

    left, right = map(quadrature, NODES)
    raw = {k: (left[k]+right[k])/2 for k in left}
    raw['div_mid'] = quadrature(.5)['div']
    smoothed = {k: temporal(v, 'jr' if k in ('phi','div','div_mid') else 'jphi')
                for k, v in raw.items()}
    n = temporal(n_raw, 'rho')
    dt_all = np.diff(n, axis=1)/DT
    dt_cert = temporal(change, 'jr')
    source = temporal(source_raw, 'jr')
    if not np.allclose(dt_all, dt_cert+source, atol=1e-12, rtol=0):
        raise ArithmeticError('Unmatched endpoint source is inconsistent')
    residual = dt_cert+smoothed['div']
    return dict(n=n, r=r, signs=np.asarray(SIGNS), time=DT*np.arange(len(pos)),
                t_mid=DT*(np.arange(len(pos)-1)+.5), dt_cert=dt_cert, dt_all=dt_all,
                source=source, residual=residual, k2=quotient(dt_cert, residual),
                dt_cert_raw=change, dt_all_raw=np.diff(n_raw, axis=1)/DT, source_raw=source_raw,
                div_raw=raw['div'], div_mid_raw=raw['div_mid'], **smoothed)
