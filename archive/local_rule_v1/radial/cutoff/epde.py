"""Generate radial EPDE supports in two series and refit without a free intercept.

Usage: PYTHONHASHSEED=0 python -m cutoff.epde
The input is the shifted, isolated, off-wall small-group table. No test sizes
are opened. The forward encoding is for the measured 0.20 s average velocity,
delayed one frame from the predictors. It does not integrate a trajectory.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rtj.rule import config
from rtj.rule.epde_response import forward_front

KEYS = ['series', 'n', 'robot']
RADII = {f'h{k}': k/100 for k in range(115, 151, 5)}


def design(data):
    """Multiply X and y by 1/sqrt(event size) before discovery and refit."""
    ids, idx, count = np.unique(data.cluster.to_numpy(), return_inverse=True, return_counts=True)
    wt = count[idx] ** (-.5)
    r, c = data.r.to_numpy(), data.closing.to_numpy()
    x = {name: wt * c * np.maximum(0., radius - r) for name, radius in RADII.items()}
    x['contact'] = wt * (r < config.CONTACT)
    return x, wt * data.res_radial.to_numpy(), len(ids)


def matrix(x, terms):
    if not terms:
        return np.empty((len(x['contact']), 0))
    return np.column_stack([x[k] for k in terms])


def score(train, valid, fronts):
    # Keep raw supports in fronts.json. EPDE may include its internal constant.
    # Refit the physical terms alone; never use that constant in prediction.
    proposed = {}
    for seed, front in fronts.items():
        for raw in front:
            terms = tuple(k for k in raw if k != 'const')
            record = proposed.setdefault(terms, (set(), set()))
            record[0].add(seed)
            if 'const' not in raw:
                record[1].add(seed)
    x, y, nt = train
    xv, yv, nv = valid
    for terms, (seeds, exact) in sorted(proposed.items()):
        a, b = matrix(x, terms), matrix(xv, terms)
        coef, _, rank, _ = np.linalg.lstsq(a, y, rcond=1e-10)
        if rank != len(terms):
            raise ValueError(f'Unidentifiable design for {terms}')
        yield dict(terms=' '.join(terms) or 'zero', seeds=' '.join(map(str, sorted(seeds))),
                   seed_count=len(seeds), exact_seed_count=len(exact),
                   n_hinges=sum(k in RADII for k in terms), contact='contact' in terms,
                   coef=json.dumps(coef.tolist()), rows_train=len(y), events_train=nt,
                   rows_valid=len(yv), events_valid=nv, rmse_train=np.linalg.norm(y-a@coef)/np.sqrt(nt),
                   rmse_valid=np.linalg.norm(yv-b@coef)/np.sqrt(nv), rmse_zero=np.linalg.norm(yv)/np.sqrt(nv))


def run(file, out):
    out.mkdir(exist_ok=True, parents=True)
    data = pd.read_csv(file).sort_values(KEYS + ['frame']).reset_index(drop=True)
    if set(data.series) != {1, 2, 3} or set(data.n) != set(config.TRAIN):
        raise ValueError('Only the small-group table is permitted')
    if (data.r >= config.CUTOFF).any() or (data.closing < 0.).any() or data.duplicated(KEYS + ['frame']).any():
        raise ValueError('Expected exactly one eligible neighbour per observation')
    if not np.isfinite(data[['cluster', 'r', 'closing', 'res_radial']]).all().all():
        raise ValueError('Non-finite feature or missing event')
    if data.groupby('cluster').series.nunique().max() > 1:
        raise ValueError('Event IDs must be disjoint across series')
    payload = dict(input_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                   radii_D=RADII, contact_D=config.CONTACT, gap_frames=1, horizon_s=config.H,
                   population=config.EPDE_POP, epochs=config.EPDE_EPOCHS,
                   max_terms=config.EPDE_RULE_TERMS, weights='1/rows_per_event',
                   seeds=config.SEEDS, folds={})
    scores = []
    for fold, (train, held) in config.FOLDS.items():
        frame = data.loc[data.series.isin(train)].reset_index(drop=True)
        groups = list(frame.groupby(KEYS, sort=True).indices.values())
        tr = design(frame)
        fronts = {}
        for seed in config.SEEDS:
            fronts[seed] = forward_front(groups, tr[1], tr[0], seed)
            print(f'{fold} seed {seed}: {len(fronts[seed])} proposals', flush=True)
        payload['folds'][fold] = dict(train=train, held=held, fronts=fronts)
        valid = design(data.loc[data.series == held])
        scores.extend(dict(fold=fold, held_series=held, **row) for row in score(tr, valid, fronts))
    (out / 'fronts.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    results = pd.DataFrame(scores).sort_values(['fold', 'rmse_valid', 'terms'])
    results.to_csv(out / 'supports.csv', index=False)
    common = []
    for terms, frame in results.groupby('terms'):
        if set(frame.fold) != set(config.FOLDS):
            continue
        def pooled(key):
            return np.sqrt(np.average(frame[key] ** 2, weights=frame.events_valid))
        common.append(dict(terms=terms, seed_count=frame.seed_count.sum(),
                           min_seeds=frame.seed_count.min(), exact_seed_count=frame.exact_seed_count.sum(),
                           events=frame.events_valid.sum(), rmse_oof=pooled('rmse_valid'),
                           rmse_zero=pooled('rmse_zero')))
    pd.DataFrame(sorted(common, key=lambda x: x['rmse_oof']),
                 columns=['terms', 'seed_count', 'min_seeds', 'exact_seed_count', 'events',
                          'rmse_oof', 'rmse_zero']).to_csv(out / 'common.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('cutoff/out/small.csv'))
    parser.add_argument('--out', type=Path, default=Path('cutoff/out/epde'))
    opt = parser.parse_args()
    run(opt.input, opt.out)
