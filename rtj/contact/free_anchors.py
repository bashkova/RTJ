"""Geometry-only eligibility for the PWM 10 own-motion fit."""

import numpy as np

from ..collective.geometry import D


def free_anchors(pos, valid, radius, stride, focal):
    """Return native frame indices t for triples (t-stride, t, t+stride).

    Positions [frames, robots, 2] are in cm relative to the arena centre.
    radius is the accessible radius for disc centres. valid [frames, robots]
    must already certify all measurements needed for both autoregressions.
    stride spans 0.2 s, and the grid starts at frame zero. No decimation is
    performed before checking the two closed intervals. The minimum of ten
    triples per profile is applied separately, after counting eligible anchors.
    """
    p = np.asarray(pos, dtype=float)
    mask = np.asarray(valid)
    if p.ndim != 3 or p.shape[2] != 2 or mask.shape != p.shape[:2]:
        raise ValueError('Expected [frames, robots, 2] positions and matching valid mask')
    if not np.isin(mask, [False, True]).all():
        raise ValueError('Invalid visibility mask')
    if not np.isscalar(radius) or not np.isfinite(radius) or radius <= 0.:
        raise ValueError('Expected a positive centre-accessible radius')
    for index in (stride, focal):
        if not isinstance(index, (int, np.integer)) or isinstance(index, bool):
            raise ValueError('Expected integer stride and focal index')
    stride, focal = int(stride), int(focal)
    if stride < 1 or not 0 <= focal < p.shape[1]:
        raise ValueError('Invalid stride or focal index')

    visible = mask.all(axis=1) & np.isfinite(p).all(axis=(1, 2))
    x = p[visible]
    centre = x[:, focal]
    free = np.zeros(len(p), dtype=bool)
    interior = np.hypot(centre[:, 0], centre[:, 1]) < radius - D
    delta = x - centre[:, None, :]
    far = np.hypot(delta[..., 0], delta[..., 1]) >= 1.5 * D
    far[:, focal] = True
    free[visible] = interior & far.all(axis=1)

    # Prefix sums also catch single-frame violations between grid points.
    blocked = np.r_[0, np.cumsum(~free, dtype=np.int64)]
    t = np.arange(stride, len(p) - stride, stride, dtype=np.intp)
    return t[blocked[t + stride + 1] == blocked[t - stride]]
