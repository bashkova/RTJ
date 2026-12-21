"""Reproduce the internal stage 2 continuity gate. No external data or fallback fits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .stage1 import HERE, save  # thread limits before numpy / scipy
import numpy as np
import pandas as pd
from .fields import fields, radial_kernels, temporal
from .tracks import block_weights, records, sample
from rtj.io.sweeps import ARCHIVES, download

PROTOCOL = HERE / 'results/collective/stage2/protocol.json'
PIN = '54c6820d4be0f7e0db1adb5d4ff404e4d7945ae0af7b326b00a882b1089ed4ec'
SPINS = ('cw', 'ccw')
FOLDS = {3: 'A', 2: 'B', 1: 'C'}


def ratio(num, den):
    a, b = np.broadcast_arrays(num, den)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def interval(draws):
    finite = draws[np.isfinite(draws)]
    lo, hi = np.quantile(finite, [.025, .975]) if finite.size else (np.nan, np.nan)
    return dict(lo=lo, hi=hi, n_boot=finite.size)


def wall_statistics(pos, valid, spin, links, weights, radius=17.565):
    """Match the original P7 exactly. Never classify missing neighbours as distant."""
    r = np.linalg.norm(pos, axis=2)
    velocity = np.zeros_like(pos)
    velocity[1:] = np.diff(pos, axis=0) / .2
    vphi = (pos[..., 0]*velocity[..., 1] - pos[..., 1]*velocity[..., 0]) / np.where(r > 0, r, 1)
    wall = links & (r > radius - .25 * 4.87)
    d2 = np.sum((pos[:, :, None] - pos[:, None, :]) ** 2, axis=-1)
    k = np.arange(len(spin))
    d2[:, k, k] = np.inf
    far = d2.min(axis=2) >= (1.5 * 4.87)**2
    isolated = far & np.roll(far, 1, axis=0)
    full = valid.all(axis=1)
    both = (full & np.roll(full, 1))[:, None]
    both[0] = False
    w = np.vstack((np.ones(len(pos)), weights))
    rows = []
    for sign, label in zip((-1, 1), SPINS):
        base = wall & (spin == sign)
        means = {}
        for group, mask in [('all', base), ('isolated', base & both & isolated),
                            ('near', base & both & ~isolated)]:
            means[group] = vals = ratio(w @ (vphi * mask).sum(1), w @ mask.sum(1))
            rows.append(dict(spin=label, group=group, value=vals[0], **interval(vals[1:]),
                             n_links=mask.sum(), n_frames=mask.any(1).sum(),
                             n_robots=mask.any(0).sum()))
        diff = means['near'] - means['isolated']
        rows.append(dict(spin=label, group='contrast', value=diff[0], **interval(diff[1:])))
    return rows


def diagnose(f, weights):
    """At fixed rho compare div(measured velocities) with smoothed count divergence."""
    even, _ = radial_kernels(f['edges'])
    src = temporal(f['tracking_source'], 'jr') @ even.T
    crossing = temporal(np.diff(f['face_flux'], axis=2)/f['area'], 'jr') @ even.T
    mismatch = f['div'] - crossing
    balance = f['residual'] - src - mismatch
    if np.max(np.abs(balance)) > 1e-10 or np.max(np.abs(f['balance_error'])) > 1e-10:
        raise ArithmeticError('Face crossing budget disagrees with counts')
    summary, rings = [], []
    w = weights / weights.sum(axis=1, keepdims=True)
    for i, sign in enumerate(SPINS):
        d, e = f['dt_rho'][i], f['residual'][i]
        var = d.var()
        area = f['area']/f['area'].sum()
        aw_var = ((d**2)@area).mean() - (d@area).mean()**2
        boot = ratio(w @ (e**2).mean(1), w @ (d**2).mean(1) - (w @ d.mean(1))**2)
        share = ratio((e**2).sum(0), (e**2).sum())
        k2 = f['k2'][i]
        summary.append(dict(
            spin=sign, k2=k2, **interval(boot), passes=int(np.isfinite(k2) and k2 <= .1),
            n_intervals=len(d), n_rings=d.shape[1], dt_variance=var,
            rms_residual=np.sqrt(np.mean(e**2)), var_k2=ratio(e.var(), var).item(),
            area_k2=ratio(((e**2)@area).mean(), aw_var).item(),
            interior_k2=ratio(np.mean(e[:, 1:-1]**2), d[:, 1:-1].var()).item(),
            centre_share=share[0], first_three_share=sum(share[:3]),
            source_k2=ratio(np.mean(src[i]**2), var).item(),
            mismatch_k2=ratio(np.mean(mismatch[i]**2), var).item(),
            cross_k2=ratio(2*np.mean(src[i]*mismatch[i]), var).item(),
            raw_max_error=np.max(np.abs(f['balance_error'][i])),
            smooth_max_error=np.max(np.abs(balance[i]))))
        means = {k: f[k][i].mean(0) for k in ('rho','jr','jphi')}
        ci = np.quantile(w @ f['jphi'][i], [.025, .975], axis=0)
        for j, r in enumerate(f['r']):
            rings.append(dict(spin=sign, r_cm=r, area_cm2=f['area'][j],
                              **{k: v[j] for k, v in means.items()},
                              jphi_lo=ci[0, j], jphi_hi=ci[1, j], energy_share=share[j]))
    return summary, rings


def gate(df, out):
    """A missing recording or sign is a data error, never a successful gate."""
    expected = {(s, n, z) for s in FOLDS for n in range(16, 31) for z in SPINS}
    if set(zip(df.series, df.N, df.spin)) != expected or len(df) != len(expected):
        raise ValueError('Expected exactly 45 paired records')
    if df.passes.all():
        raise RuntimeError('K2 passed unexpectedly. This release covers the failed gate only.')
    status = dict(status='blocked_by_K2', fitted=False,
                  reason='All 45 recordings must pass for both signs.',
                  passed_signs=int(df.passes.sum()), tested_signs=len(df),
                  passed_recordings=int(df.groupby('recording').passes.min().sum()),
                  tested_recordings=45, K3='not_evaluated', K4='not_evaluated',
                  external_evaluated=False, protocol_sha256=PIN)
    for name in ('candidates', 'equations'):
        (out/(name+'.json')).write_text(json.dumps({**status, name: []}, indent=2)+'\n')
    scores = []
    for series, fold in FOLDS.items():
        for flux in ('J_R', 'sign_J_phi'):
            for method in ('EPDE', 'baseline'):
                scores.append(dict(fold=fold, held_series=series, flux=flux, model=method,
                                   rmse=np.nan, status=status['status']))
    save(pd.DataFrame(scores), out/'scores.csv')
    return status


def compute(data, out):
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != PIN:
        raise ValueError('Stage 2 protocol mismatch')
    download(data)
    files = out/'fields'
    files.mkdir(parents=True, exist_ok=True)
    wall, checks, profiles, manifest = [], [], [], []
    for s in (1, 2, 3):
        for rec in records(data, s):
            pos, valid, spin, links, _ = sample(*rec)
            n = len(spin)
            sid = 100*s+n
            label = f'S{s}_N{n}'
            meta = dict(recording=label, series=s, N=n)
            w = block_weights(len(pos), 20261221+sid)
            wall.extend({**meta, **row} for row in wall_statistics(pos, valid, spin, links, w))
            if n < 16:
                continue
            f = fields(pos, valid, spin, links, rec[-1])
            rows, rings = diagnose(f, block_weights(len(pos)-1, 20262000+sid))
            for i, row in enumerate(rows):
                mask = valid & (spin == f['signs'][i])
                row.update(n_outside=int((mask & (np.linalg.norm(pos, axis=2) > rec[-1])).sum()),
                           n_valid=int(mask.sum()))
            checks.extend({**meta, **row} for row in rows)
            profiles.extend({**meta, **row} for row in rings)
            path = files/(label+'.npz')
            np.savez_compressed(path, **f)
            manifest.append(dict(**meta, path='fields/'+path.name,
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    df = pd.DataFrame(checks)
    p7 = pd.DataFrame(wall)
    # Use v1 as a regression check only. No v1 values enter the field computation.
    v1 = pd.read_csv(HERE/'results/collective/stage1/order_params.csv')
    ref = v1[v1.param == 'P7'].rename(columns={'subgroup':'spin'})
    keys = ['recording','spin']
    common = ['value','lo','hi']
    left = p7[p7.group=='all'].set_index(keys)[common].sort_index()
    right = ref.set_index(keys)[common].sort_index()
    if not left.index.equals(right.index) or not np.allclose(left, right, rtol=0, atol=1e-9, equal_nan=True):
        raise ValueError('P7 does not reproduce stage 1')
    for name, table in [('continuity', df), ('rings', pd.DataFrame(profiles)),
                        ('wall', p7), ('fields_manifest', pd.DataFrame(manifest))]:
        save(table, out/(name+'.csv'))
    return gate(df, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'runs/collective/stage2')
    parser.add_argument('--data', type=Path, default=ARCHIVES)
    args = parser.parse_args()
    print(json.dumps(compute(args.data, args.out), indent=2))
    from .field_plots import plot_all
    plot_all(args.out)


if __name__ == '__main__':
    main()
