"""Small-stage body-frame velocity and angular-rate autoregressions.

Only the two training series at N<=5 contribute. A source is one eligible
robot-stage. Both noise candidates and both pairing arms can use the same
source index and initial phase without touching any measured test velocities.
"""
import numpy as np

DT = .2
D = 4.87
BLOCK = 5
MIN_ANCHORS = 10


def _free_anchors(stage, i):
    """Grid index t requires both certified links, t-1 to t and t to t+1."""
    x = stage.pos[:, i]
    seen = stage.valid.all(axis=1)
    wall_free = np.linalg.norm(x, axis=1) <= stage.radius - .25 * D
    dist = np.linalg.norm(stage.pos - x[:, None, :], axis=2)
    dist[:, i] = np.inf
    free = seen & wall_free & (dist.min(axis=1) >= 2 * D)
    return 1 + np.flatnonzero(free[1:-1] & stage.links[1:-1, i] & stage.links[2:, i])


def _angular(angle, links):
    delta = np.diff(angle)
    omega = np.arctan2(np.sin(delta), np.cos(delta)) / DT
    valid = links[1:-1] & links[2:]
    prev, nxt = omega[:-1][valid], omega[1:][valid]
    mu = .5 * (prev.mean() + nxt.mean())
    den = (prev - mu) @ (prev - mu)
    phi = (prev - mu) @ (nxt - mu) / den if den > 1e-10 else 0.
    if not np.isfinite(phi) or abs(phi) >= 1:
        phi = 0.
    eps = (omega[1:] - mu) - phi * (omega[:-1] - mu)
    return mu, phi, np.sqrt(np.mean(eps[valid]**2)), eps


def _source(stage, i):
    anchor = _free_anchors(stage, i)
    if len(anchor) < MIN_ANCHORS:
        return None
    # Offsets index the compressed residual array. A five-row window must
    # cover exactly five consecutive grid indices in the original stage.
    starts = np.flatnonzero(anchor[BLOCK-1:] - anchor[:1-BLOCK] == BLOCK - 1)
    if not len(starts):
        return None

    spin = int(stage.spin[i])
    theta = stage.angle[anchor, i]
    e = np.column_stack((np.cos(theta), np.sin(theta)))
    axes = np.stack((e, spin * e[:, ::-1] * [-1., 1.]), axis=1)
    velocity = np.diff(stage.pos[:, i], axis=0) / DT
    prev = np.einsum('tij,tj->ti', axes, velocity[anchor-1])
    nxt = np.einsum('tij,tj->ti', axes, velocity[anchor])
    centered = prev - prev.mean(axis=0)
    den = np.sum(centered**2)
    if den <= 1e-10:
        return None
    rho = np.sum(centered * (nxt - nxt.mean(axis=0))) / den
    if not np.isfinite(rho) or abs(rho) >= 1:
        return None
    body = nxt - rho * prev
    h, g = body.mean(axis=0)
    eps = body - [h, g]
    sigma = np.sqrt(np.mean(eps**2))
    mu, phi, sdw, angular = _angular(stage.angle[:, i], stage.links[:, i])
    residuals = np.column_stack((eps, angular[anchor-1]))
    params = np.array([rho, h, g, mu, phi])
    if not (np.isfinite(params).all() and np.isfinite(residuals).all()
            and np.isfinite(sdw)):
        raise ValueError('Nonfinite parameter or residual on a certified link')
    return dict(series=int(stage.series), n=int(stage.n), id=int(stage.ids[i]),
                spin=spin, params=params.tolist(), count=len(anchor),
                sigma=float(sigma), sdw=float(sdw), residuals=residuals.tolist(),
                block_starts=starts.tolist())


def fit_pool(stages, held):
    """Fit one profile per eligible training robot-stage in deterministic order."""
    if held not in (1, 2, 3):
        raise ValueError('Expected held series 1, 2 or 3')
    pool = []
    for s in (1, 2, 3):
        if s == held:
            continue
        for n in range(1, 6):
            stage = stages[s, n]
            if (stage.series, stage.n) != (s, n) or not np.isin(stage.spin, [-1, 1]).all():
                raise ValueError(f'Bad stage key or spin in S{s} N{n}')
            for i in range(n):
                profile = _source(stage, i)
                if profile is not None:
                    pool.append(profile)
    if {src['spin'] for src in pool} != {-1, 1}:
        raise ValueError(f'Missing training chirality when holding out series {held}')
    return pool


def prepare_pool(pool):
    """Optional array views for repeated draws. Keep the original JSON intact."""
    return [dict(src, residuals=np.asarray(src['residuals'], dtype=float),
                 block_starts=np.asarray(src['block_starts'], dtype=int))
            for src in pool]


def _by_spin(pool):
    return {s: [j for j, src in enumerate(pool) if src['spin'] == s] for s in (-1, 1)}


def mean_params(pool, stage):
    """Conditional body parameters for deterministic training-step calibration."""
    means = {s: np.mean([pool[j]['params'] for j in indices], axis=0)
             for s,indices in _by_spin(pool).items() if indices}
    return np.stack([means[s] for s in stage.spin])


def draw(pool, stage, seed, noise_kind, personal=False):
    """Return parameters, initial angles, innovations and source indices.

    The seed is an integer or a sequence of integers. Reusing the seed with
    a different noise kind preserves source selections and initial phases.
    Only duration, spin and (for the personal variant) IDs and N are read.
    """
    if noise_kind not in ('gaussian', 'block'):
        raise ValueError('Expected gaussian or block')
    choose, phases, noise = [np.random.default_rng(seq)
                             for seq in np.random.SeedSequence(seed).spawn(3)]
    groups = _by_spin(pool)
    # Use one uniform variate per ID even if there is just one matching source.
    uniforms = choose.random(stage.n)
    sources = []
    for i, spin in enumerate(stage.spin):
        choices = groups[spin]
        if personal:
            matches = [j for j in choices
                       if pool[j]['id'] == stage.ids[i] and pool[j]['n'] < stage.n]
            if matches:
                latest = max(pool[j]['n'] for j in matches)
                choices = [j for j in matches if pool[j]['n'] == latest]
        if not choices:
            raise ValueError(f'No eligible profile for spin {spin}')
        sources.append(choices[int(uniforms[i] * len(choices))])
    src = [pool[j] for j in sources]
    params = np.array([p['params'] for p in src], dtype=float)
    phase = phases.uniform(0., 2*np.pi, size=stage.n)
    steps = len(stage.pos) - 1
    shape = (steps, stage.n, 3)
    if noise_kind == 'gaussian':
        scale = np.array([[p['sigma'], p['sigma'], p['sdw']] for p in src])
        eps = noise.standard_normal(shape) * scale
    else:
        count = (steps + BLOCK - 1) // BLOCK
        draws = noise.random((stage.n, count))
        eps = np.empty(shape)
        for i,p in enumerate(src):
            starts = np.asarray(p['block_starts'], dtype=int)
            selected = starts[(draws[i] * len(starts)).astype(int)]
            idx = (selected[:, None] + np.arange(BLOCK)).ravel()[:steps]
            eps[:, i] = np.asarray(p['residuals'], dtype=float)[idx]
    return params, phase, eps, sources
