"""Fit stage 3 on small groups and freeze it before cross-size prediction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.io.sweeps import ARCHIVES, download
from .agent_data import BASE, load_stages
from .agent_law import calibrate
from .agent_metrics import gate_metrics
from .agent_motion import draw, fit_pool, prepare_pool
from .agent_physics import rollout

REGISTERED = BASE/'stage3'
PROTOCOL = 'd4495b0c5073d5ad7e6a8f1e10e89437d85de9864ac05ef250c4da18c06675d2'
FOLDS = {'A': 3, 'B': 2, 'C': 1}
REPS = 50


def seed(offset, held, series, n, j):
    return offset + 100000*held + 10000*series + 100*n + j


def save(table, path):
    pd.DataFrame(table).to_csv(path, index=False, float_format='%.12g', lineterminator='\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(pool):
    """Residual sequences are regenerated from small training stages only."""
    result = []
    for src in pool:
        small = {k: v for k,v in src.items() if k not in ('residuals', 'block_starts')}
        starts = np.asarray(src['block_starts'], dtype='<i8')
        residuals = np.rint(np.asarray(src['residuals'])*1e8).astype('<i8')
        small['blocks'] = len(starts)
        small['innovation_sha256_1e8'] = hashlib.sha256(starts.tobytes()+residuals.tobytes()).hexdigest()
        result.append(small)
    return result


def eligible(laws):
    return all(any(all(direction*d[key]['lo'] > 0 and direction*d[key]['hi'] > 0
                       and np.isfinite([d[key]['lo'], d[key]['hi']]).all() for d in laws)
                   for direction in [-1, 1]) for key in ('same', 'diff'))


def gate(st, pool, noise):
    rows = []
    for j in range(REPS):
        rnd = seed(1000000, st.series, st.series, st.n, j)
        params, phase, eps, _ = draw(pool, st, rnd, noise)
        pos, _ = rollout(st.pos[0], st.spin, st.radius, params, phase, eps, 0, 0, 0, gate=True)
        rows.append(gate_metrics(st, pos))
    sim = pd.DataFrame(rows)
    for metric, obs in gate_metrics(st, st.pos).items():
        lo, med, hi = sim[metric].quantile([.05, .5, .95])
        count = sim[metric].count()
        yield dict(series=st.series, n=st.n, metric=metric, noise=noise, obs=obs,
                   lo=lo, median=med, hi=hi, n_finite=count,
                   covered=int(count >= 25 and lo <= obs <= hi),
                   rel_error=abs(med-obs)/max(abs(obs), 1e-6))


def choose(table):
    scores = table.groupby('noise').agg(hits=('covered', 'sum'), total=('covered','size'),
                                        error=('rel_error', 'mean')).reset_index()
    return scores.sort_values(['hits','error','noise'], ascending=[False,True,False])


def freeze(out, data=ARCHIVES):
    if digest(REGISTERED/'protocol.json') != PROTOCOL:
        raise ValueError('Registration mismatch')
    out.mkdir(parents=True, exist_ok=True)
    download(data)
    stages = load_stages(data, max_n=10)
    gates, grid, folds = [], [], {}
    for fold, held in FOLDS.items():
        train = {k: v for k,v in stages.items() if k[0] != held}
        sources = fit_pool(train, held)
        law, losses = calibrate(train, held, sources)
        folds[fold] = dict(held=held, law=law, profiles=describe(sources))
        grid.extend(dict(fold=fold, **r) for r in losses)
        pool = prepare_pool(sources)
        for noise in ('gaussian', 'block'):
            for n in (1, 2):
                gates.extend(dict(fold=fold, **r) for r in gate(stages[held,n], pool, noise))
    scores = choose(pd.DataFrame(gates))
    best = scores.iloc[0]
    model = dict(protocol_sha256=PROTOCOL, folds=folds, noise=str(best.noise),
                 K5=bool(best.hits == best.total == 36),
                 M2=bool(eligible([f['law'] for f in folds.values()])),
                 replicates=REPS, seed_offsets=dict(gate=1000000, main=2000000,
                                                   diagnostic=3000000, mask_increment=4000000))
    save(grid, out/'calibration.csv')
    save(gates, out/'gate.csv')
    save(scores, out/'noise.csv')
    path = out/'model.json'
    path.write_text(json.dumps(model, sort_keys=True, indent=2, allow_nan=False)+'\n')
    (out/'model.sha256.txt').write_text(digest(path)+'  model.json\n')
    print(scores.to_string(index=False), '\nK5',model['K5'],'M2 eligible',model['M2'],digest(path))
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    freeze(parser.parse_args().out)
