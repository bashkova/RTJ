"""Reproduce the internal particle balance, P7 contrast and gated closure search."""
import argparse
import hashlib
from pathlib import Path

from .stage1 import HERE, save  # thread limits before scientific imports
import numpy as np
import pandas as pd
from rtj.io.sweeps import ARCHIVES, download
from .particle_fields import particles, quotient
from .stage2 import SPINS, ratio, interval
from .tracks import records, sample, block_weights

PROTOCOL = HERE/'results/collective/stage2_v2/protocol.json'
PIN = '25493f7d7baa7a6f6760146a19290c7f2eec5c73f7930995b8cc6eb988b52b1f'


def check_protocol():
    if hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != PIN:
        raise ValueError('Check the registered particle protocol')


def summarize(f, w):
    rows = []
    for suffix, smooth in (('_raw', 'raw'), ('', '1s')):
        cert, all_dt, src = [f[k+suffix] for k in ('dt_cert', 'dt_all', 'source')]
        for key, method in [('div', 'gauss2'), ('div_mid', 'midpoint')]:
            div = f[key+suffix]
            err = cert + div
            raw_err = all_dt + div
            var_all = all_dt.var((1,2))
            q = quotient(cert, err)
            q_all = quotient(all_dt, raw_err)
            q_src = quotient(all_dt, src)
            q_num = quotient(all_dt, err)
            cross = ratio(2*(err*src).mean((1,2)), var_all)
            if not np.allclose(q_src+q_num+cross, q_all, rtol=0, atol=1e-10, equal_nan=True):
                raise ArithmeticError('Unbalanced tracking budget')
            for i, spin in enumerate(SPINS):
                d = cert[i]
                boot = ratio(w @ (err[i]**2).mean(1), w @ (d**2).mean(1) - (w @ d.mean(1))**2)
                rows.append(dict(spin=spin, method=method, smooth=smooth, Q_cert=q[i],
                                 **interval(boot), Q_all=q_all[i], share_src=q_src[i],
                                 share_num=q_num[i], cross=cross[i], n_intervals=len(d),
                                 var_cert=d.var(), var_all=var_all[i],
                                 n_source_links=np.count_nonzero(np.any(f['source_raw'][i] != 0, axis=-1)),
                                 rms=np.sqrt((err[i]**2).mean()),
                                 passes=int(np.isfinite(q[i]) and q[i] <= .1)))
    return rows


def gate(df):
    need = {(s,n,spin) for s in (1,2,3) for n in range(16,31) for spin in SPINS}
    if set(zip(df.series, df.N, df.spin)) != need or len(df) != len(need):
        raise ValueError('Missing or duplicated sign/record')
    return bool((np.isfinite(df.Q_cert) & (df.Q_cert <= .1) & (df.Q_cert >= 0)).all())


def build(data, out):
    check_protocol()
    download(data)
    folder = out/'fields'
    folder.mkdir(exist_ok=True, parents=True)
    diagnostics, profiles, manifest = [], [], []
    for s in (1,2,3):
        for rec in records(data, s):
            n = len(rec[0])
            if n < 16:
                continue
            name = f'S{s}_N{n}'
            meta = dict(recording=name, series=s, N=n)
            f = particles(*sample(*rec)[:4])
            path = folder/(name+'.npz')
            np.savez_compressed(path, **f)
            manifest.append(dict(**meta, path='fields/'+path.name,
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            t = f['dt_cert'].shape[1]
            w = block_weights(t, 20262000+100*s+n)/t
            diagnostics.extend({**meta, **row} for row in summarize(f,w))
            for i,spin in enumerate(SPINS):
                for key in ('n_link','phi','jphi'):
                    values = f[key][i]
                    ci = np.quantile(w @ values, [.025,.975], axis=0)
                    for j,r in enumerate(f['r']):
                        profiles.append(dict(**meta, spin=spin, field=key, r_cm=r,
                                             value=values[:,j].mean(), lo=ci[0,j], hi=ci[1,j]))
            print(name, f['k2'], flush=True)
    full = pd.DataFrame(diagnostics)
    primary = full[(full.method=='gauss2') & (full.smooth=='1s')].copy()
    save(primary, out/'continuity.csv')
    save(full, out/'quadrature.csv')
    save(pd.DataFrame(manifest), out/'fields_manifest.csv')
    save(pd.DataFrame(profiles), out/'profiles.csv')
    return gate(primary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'runs/collective/stage2_v2')
    parser.add_argument('--data', type=Path, default=ARCHIVES)
    args = parser.parse_args()
    passed = build(args.data, args.out)
    from .wall_comparison import run as compare_wall
    compare_wall(args.data, args.out)
    if not passed:
        raise RuntimeError('K2 failed. No search authorized.')
    from .closures import run
    from .particle_plots import plot_all
    run(args.out)
    from .flux_regions import regions
    regions(args.out)
    plot_all(args.out)


if __name__ == '__main__':
    main()
