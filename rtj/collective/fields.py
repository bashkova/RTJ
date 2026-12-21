"""Stage 2. Annular density, currents and the continuity diagnostic.

Axes are chirality (-1 cw, +1 ccw), time, radius. Lengths are cm, times s.
A_i = pi (b[i+1]^2 - b[i]^2) for 1 cm rings, clipped at the arena radius.
A valid centre beyond the nominal wall stays in the last bin. Counts refer
to sample times. Each certified displacement contributes velocity at its
spatial and temporal midpoint, projected on e_R and e_phi=(-e_Ry,e_Rx).
Raw density and both currents are sums divided by A_i. jphi retains its
physical sign. Multiply by signs[:, None, None] to pool reflected systems.

The time Gaussian has sigma 1 s. The radial Gaussian has sigma 1 cm and
uses annular areas. Both are reflected, with odd reflection for jr only.
The primary test uses all links and equal weight for each radial bin.
Its finite-volume divergence is diff(2 pi b * jr_at_faces) / A. Interior
faces interpolate the neighbouring smoothed currents linearly, and flux at
the axis and wall is zero. Residual = diff(rho)/0.2 + divergence. K2 is
mean(residual**2) / var(diff(rho)/0.2) separately for each chirality.

An independent *raw* count budget uses signed net outward crossings of
each edge per second ('face_flux') and the net density source caused by
unlinked endpoints ('tracking_source'). The budget identity checks the
binning and masks. It never replaces measured velocities in K2.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d


DT = 0.2
SIGNS = (-1, 1)


def radial_kernels(edges):
    """Return even and odd Gaussian matrices, applied as field @ K.T.

    Sum reflected images out to at least 9 sigma. For the even kernel G
    solve d_i sum_j G_ij A_j d_j = 1 by symmetric matrix balancing.
    Thus both a constant density and integrated mass are preserved. Apply
    the same factors to the odd kernel without normalising away its zeros.
    """
    r = (edges[1:] + edges[:-1]) / 2
    area = np.pi * np.diff(edges**2)
    radius = edges[-1]
    direct = np.zeros((len(r), len(r)))
    image = np.zeros_like(direct)
    m = int(np.ceil(9 / (2 * radius)))
    for k in range(-m, m + 1):
        shift = 2 * k * radius
        direct += np.exp(-0.5 * (r[:, None] - r - shift)**2)
        image += np.exp(-0.5 * (r[:, None] + r - shift)**2)
    g = direct + image
    d = np.ones_like(r)
    for _ in range(200):
        total = d * (g @ (area * d))
        if np.max(np.abs(total - 1)) < 1e-14:
            scale = d[:, None] * (area * d)
            return g * scale, (direct - image) * scale
        d /= np.sqrt(total)
    raise ArithmeticError("Annular kernel normalization did not converge")


def temporal(x, kind):
    """Reflect about *sample* endpoints, including for staggered links."""
    x = np.asarray(x, dtype=float)
    modes = {"rho": "mirror", "jr": "wrap", "jphi": "reflect"}
    t = x.shape[1]
    if kind == "jr":
        x = np.concatenate((x, -x[:, ::-1]), axis=1)
    return gaussian_filter1d(x, 1 / DT, axis=1, mode=modes[kind], radius=20)[:, :t]


def _bins(position, edges):
    # Stabilize exact ring edges under rotations of synthetic tracks.
    r = np.round(np.linalg.norm(position, axis=-1), 12)
    return np.searchsorted(edges[1:-1], r, side="right")


def _aggregate(bins, mask, spin, width, values=None):
    """Sum scalar contributions into (chirality, time, radius) arrays."""
    t, j = np.nonzero(mask)
    out = np.zeros((2, len(mask), width), dtype=np.int32 if values is None else float)
    index = ((spin[j] > 0).astype(int), t, bins[t, j])
    np.add.at(out, index, 1 if values is None else values[t, j])
    return out


def _budget(bins, valid, spin, certified, counts, area):
    # Crossing an edge means leaving its enclosed disk minus entering it.
    # This includes multi-ring jumps. Passages out and back cancel.
    width = len(area)
    faces = np.arange(width + 1)
    inside = bins[..., None] < faces
    delta = (inside[:-1].astype(np.int8) - inside[1:]) * certified[..., None]
    flux = np.stack([delta[:, spin == s].sum(axis=1) for s in SIGNS]) / DT
    reappeared = _aggregate(bins[1:], valid[1:] & ~certified, spin, width)
    lost = _aggregate(bins[:-1], valid[:-1] & ~certified, spin, width)
    source = (reappeared - lost) / (DT * area)
    error = np.diff(counts, axis=1) / (DT * area) + np.diff(flux, axis=2) / area - source
    return flux, source, error


def fields(pos, valid, spin, links, radius=17.565):
    """Return numeric arrays for one recording on the 0.2 s grid.

    Pass the first four outputs of tracks.sample. time starts at the first
    retained sample. links[t,j] certifies all native frames from t-1 to t.
    Undefined K2 (zero derivative variance) is represented by NaN.
    """
    pos = np.asarray(pos, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    spin = np.asarray(spin)
    links = np.asarray(links, dtype=bool)
    if (valid.ndim != 2 or len(valid) < 2 or pos.shape != valid.shape + (2,)
            or links.shape != valid.shape or spin.shape != (valid.shape[1],)
            or not np.isin(spin, SIGNS).all() or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Invalid sampled positions, mask, spins, links or radius")
    valid = valid & np.isfinite(pos).all(axis=2)
    pos = np.where(valid[..., None], pos, 0)
    certified = valid[:-1] & valid[1:] & links[1:]

    edges = np.append(np.arange(0., radius), radius)
    area = np.pi * np.diff(edges**2)
    r = (edges[1:] + edges[:-1]) / 2
    time = np.arange(len(pos)) * DT

    bins = _bins(pos, edges)
    counts = _aggregate(bins, valid, spin, len(r))
    midpoint = (pos[1:] + pos[:-1]) / 2
    vbins = _bins(midpoint, edges)
    norm = np.linalg.norm(midpoint, axis=2, keepdims=True)
    # The radial frame is undefined at the axis. Give both projections
    # zero there, keeping any integer crossings in the independent budget.
    er = np.divide(midpoint, norm, out=np.zeros_like(midpoint), where=norm > 0)
    v = np.diff(pos, axis=0) / DT
    vr = (v * er).sum(axis=2)
    vphi = er[..., 0] * v[..., 1] - er[..., 1] * v[..., 0]
    jr_raw = _aggregate(vbins, certified, spin, len(r), vr) / area
    jphi_raw = _aggregate(vbins, certified, spin, len(r), vphi) / area

    even, odd = radial_kernels(edges)
    rho = temporal(counts / area, "rho") @ even.T
    jr = temporal(jr_raw, "jr") @ odd.T
    jphi = temporal(jphi_raw, "jphi") @ even.T
    weight = (edges[1:-1] - r[:-1]) / np.diff(r)
    interior = jr[..., :-1] * (1 - weight) + jr[..., 1:] * weight
    wall_zero = np.pad(interior, ((0, 0), (0, 0), (1, 1)))
    div = np.diff((2 * np.pi * edges) * wall_zero, axis=2) / area
    dt_rho = np.diff(rho, axis=1) / DT
    residual = dt_rho + div
    var = np.var(dt_rho, axis=(1, 2))
    mse = np.mean(residual**2, axis=(1, 2))
    k2 = np.divide(mse, var, out=np.full_like(var, np.nan), where=var > 0)
    face_flux, source, error = _budget(bins, valid, spin, certified, counts, area)
    return dict(signs=np.array(SIGNS), time=time, t_mid=time[:-1] + DT / 2,
                edges=edges, r=r, area=area, counts=counts, jr_raw=jr_raw,
                jphi_raw=jphi_raw, rho=rho, jr=jr, jphi=jphi, dt_rho=dt_rho,
                div=div, residual=residual, k2=k2, face_flux=face_flux,
                tracking_source=source, balance_error=error)
