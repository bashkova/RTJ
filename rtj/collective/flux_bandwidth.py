"""Descriptive spatial bandwidth sensitivity on the 45 internal records only.

All fits give each recording equal weight. Centring subtracts a separate time
mean at each radius for each spin and recording, including in every bootstrap
draw. Centred scores describe deviations from an observed mean profile.
"""
import numpy as np
import pandas as pd

from .fields import DT, temporal
from .particle_fields import NODES, SIGNS
from .stage1 import save
from .tracks import block_weights, records, sample

BANDWIDTHS = (1., 2.5, 5.)
LENGTH = 17.565
NAMES = ('D_area', 'D_line', 'kappa', 'w')
# Sufficient statistics use [n/R - g, g, n W, Phi, s Jphi].
SPINS = ('cw', 'ccw', 'both')


def reflected(r, x, sigma, length=LENGTH):
    """Even, odd and d_R even. Next omitted images are >13 sigma away at 5 cm."""
    x = np.asarray(x)[..., None]
    even = np.zeros(x.shape[:-1] + (len(r),))
    odd, grad = np.zeros_like(even), np.zeros_like(even)
    for sign in (-1, 1):
        for k in range(-2, 3):
            z = (r - sign*x - 2*k*length) / sigma
            weight = np.exp(-.5 * z**2) / (sigma*np.sqrt(2*np.pi))
            even += weight
            odd += sign*weight
            grad -= (z/sigma)*weight
    return even, odd, grad


def measured(pos, valid, spin, links, sigma):
    """Same certified steps, quadrature and time smoothing as v2."""
    edges = np.append(np.arange(0., LENGTH), LENGTH)
    r = (edges[:-1] + edges[1:])/2
    valid = valid & np.isfinite(pos).all(axis=2)
    pos = np.where(valid[..., None], pos, 0.)
    keep = valid[:-1] & valid[1:] & links[1:]
    x = np.linalg.norm(pos, axis=2)
    delta = np.diff(x, axis=0)
    mid = (pos[1:] + pos[:-1])/2
    v = np.diff(pos, axis=0)/DT
    m = np.linalg.norm(mid, axis=2)
    cross = mid[..., 0]*v[..., 1] - mid[..., 1]*v[..., 0]
    tangent = np.divide(cross, m, out=np.zeros_like(m), where=m > 0)

    def combine(a, weight, kind='jphi'):
        totals = np.stack([np.einsum('ti,tir->tr', keep*(spin == s)*weight, a)
                           for s in SIGNS])
        return temporal(totals, kind)

    kernels = [reflected(r, x[:-1]+node*delta, sigma) for node in NODES]
    even, odd, grad = [(a+b)/2 for a, b in zip(*kernels)]
    return dict(r=r, n_link=combine(even, 1.), dn=combine(grad, 1.),
                phi=combine(odd, delta/DT, 'jr'), jphi=combine(even, tangent))


def design(f):
    n, g, r = f['n_link'], f['dn'], f['r']
    w = LENGTH-r < .25*4.87
    return np.stack((n/r-g, g, n*w, f['phi'], np.asarray(SIGNS)[:, None, None]*f['jphi']),
                    axis=-1)


def moments(z, weights):
    """Exact block-resampled moments per spin. Row zero of weights is uniform."""
    _, t, nr, p = z.shape
    by_time = np.einsum('strj,strk->tsjk', z, z)/nr
    raw = (weights @ by_time.reshape(t, -1)).reshape(len(weights), 2, p, p)
    means = (weights @ z.swapaxes(0, 1).reshape(t, -1)).reshape(len(weights), 2, nr, p)
    var = raw - np.einsum('bsrj,bsrk->bsjk', means, means)/nr
    return {'full': raw, 'fluct': var}


def fit(a):
    """Return signed diffusion slopes and the two azimuthal coefficients."""
    area = a[..., 0, 3]/a[..., 0, 0]
    line = -a[..., 1, 3]/a[..., 1, 1]
    # Explicit column RHS works with NumPy 2.x and batched Gram matrices.
    coeff = np.linalg.solve(a[..., 1:3, 1:3], a[..., 1:3, 4:5])[..., 0]
    return np.stack((area, line, coeff[..., 0], coeff[..., 1]), axis=-1)


def estimates(a, intervals):
    out = {}
    for spin, h in zip(SPINS, (a[:, 0], a[:, 1], a.mean(axis=1))):
        values = fit(h if intervals else h[:1])
        row = dict(zip(NAMES, values[0]))
        if intervals:
            for label, x in zip(('lo', 'hi'), np.quantile(values[1:], [.025, .975], axis=0)):
                row.update({name+'_'+label: v for name, v in zip(NAMES, x)})
        for key in ('D_area', 'D_line'):
            row[key+'_nonneg'] = max(0., row[key])
        out[spin] = row
    return out


def evaluate(train, test):
    """Freeze nonnegative D on both training series, pair held errors by block."""
    for label, col, sign in [('area', 0, 1.), ('line', 1, -1.)]:
        signed = sign*train[col, 3]/train[col, col]
        d = max(0., signed)
        base = test[:, 3, 3]
        mse = base + d**2 * test[:, col, col] - 2*d*sign*test[:, col, 3]
        gain = 100*(1 - np.sqrt(np.maximum(mse, 0.)/base))
        lo, hi = np.quantile(gain[1:], [.025, .975])
        yield dict(diffusion=label, D_signed=signed, D_nonneg=d, rmse_zero=np.sqrt(base[0]),
                   rmse_fit=np.sqrt(max(mse[0], 0.)), gain_pct=gain[0], gain_lo=lo, gain_hi=hi)


def run(data, fields, out):
    """Rebuild from the three internal archives. Check sigma=1 against all v2 arrays used."""
    out.mkdir(parents=True, exist_ok=True)
    by_stage, by_series, scores = [], [], []
    pool = {}
    for series in (1, 2, 3):
        stages = []
        for record in records(data, series):
            n = len(record[0])
            if not 16 <= n <= 30:
                continue
            stages.append(n)
            tracks = sample(*record)[:4]
            t = len(tracks[0])-1
            weights = np.vstack((np.ones(t), block_weights(t, 47000 + 100*series + n)))/t
            for sigma in BANDWIDTHS:
                f = measured(*tracks, sigma)
                if sigma == 1.:
                    with np.load(fields/f'S{series}_N{n}.npz', allow_pickle=False) as ref:
                        for k, values in f.items():
                            np.testing.assert_allclose(values, ref[k], rtol=0., atol=1e-12)
                for component, a in moments(design(f), weights).items():
                    key = (sigma, component, series)
                    if key not in pool:
                        pool[key] = np.zeros_like(a)
                    pool[key] += a / 15
                    for spin, row in estimates(a, False).items():
                        by_stage.append(dict(series=series, N=n, spin=spin, sigma_cm=sigma,
                                             component=component, **row))
        if stages != list(range(16, 31)):
            raise ValueError(f'Incomplete internal series {series}')

    for sigma in BANDWIDTHS:
        for component in ('full', 'fluct'):
            for fold, held in zip('ABC', (3, 2, 1)):
                test = pool[sigma, component, held]
                for spin, row in estimates(test, True).items():
                    by_series.append(dict(series=held, spin=spin, sigma_cm=sigma,
                                          component=component, **row))
                train = np.mean([pool[sigma, component, s][0] for s in (1, 2, 3) if s != held],
                                axis=(0, 1))
                for row in evaluate(train, test.mean(axis=1)):
                    scores.append(dict(fold=fold, held_series=held, sigma_cm=sigma,
                                       component=component, **row))

    # Descriptive decomposition added after observing a sign change. Use one
    # common inverse for both parts. These are not two separate regressions.
    split = []
    for sigma in BANDWIDTHS:
        for series in (1,2,3):
            full, fluct = (pool[sigma,c,series][0].mean(axis=0) for c in ('full','fluct'))
            rhs = np.stack([m[1:3,4] for m in (full,full-fluct,fluct)], axis=1)
            for name, coeffs in zip(('kappa','w'), np.linalg.solve(full[1:3,1:3], rhs)):
                total, average, residual = coeffs
                np.testing.assert_allclose(total,average+residual,atol=1e-12)
                split.append(dict(sigma_cm=sigma,series=series,term=name,total=total,
                                  time_mean=average,fluctuation=residual))
    for tag, rows in (('stages', by_stage), ('series', by_series), ('cv', scores), ('split',split)):
        df = pd.DataFrame(rows)
        if not np.isfinite(df.select_dtypes(include=np.number)).all().all():
            raise ArithmeticError(f'Undefined estimate in bandwidth_{tag}')
        save(df, out/f'bandwidth_{tag}.csv')
