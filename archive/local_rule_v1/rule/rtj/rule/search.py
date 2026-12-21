"""Stage 4. Discover chiral neighbour responses and refit on the training stages."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.rule import config
from rtj.rule.epde_response import forward_front

COMPONENTS = ('radial', 'tangential', 'spin')
PREFIX = {1: 'same_', -1: 'opposite_'}
PREDICTORS = ('r', 'closing', 'beta', 'chi', 'omega')
GROUP_KEYS = ('series', 'n', 'robot')


def design(r, closing, beta, chi, omega):
    """Formula basis in the mirrored frame. Pair type gates the two EPDE copies."""
    r, closing, beta, chi, omega = np.broadcast_arrays(r, closing, beta, chi, omega)
    gap = np.maximum(0., config.CUTOFF - r)
    return dict(const=np.ones_like(gap), gap=gap, gap2=gap**2, closing=closing,
                closing_gap=closing*gap, cos_beta=np.cos(beta), sin_beta=np.sin(beta),
                abs_omega=np.abs(omega))


def matrix(fields, terms):
    if not terms:
        return np.empty((np.size(fields['const']), 0))
    return np.column_stack([np.ravel(fields[k]) for k in terms])


def apply_rule(rule, r, closing, beta, chi, omega):
    """Return mirrored radial, tangential and spin contributions, with no global inputs."""
    inputs = np.broadcast_arrays(r, closing, beta, chi, omega)
    shape = inputs[0].shape
    r, closing, beta, chi, omega = [x.ravel() for x in inputs]
    out = np.zeros((3, r.size), dtype=float)
    for pair in PREFIX:
        use = (chi == pair) & (r < config.CUTOFF)
        if not use.any():
            continue
        x = design(r[use], closing[use], beta[use], chi[use], omega[use])
        for k, component in enumerate(COMPONENTS):
            f = rule['groups'][str(pair)][component]
            out[k, use] = matrix(x, f['terms']) @ f['coef']
    return tuple(v.reshape(shape) for v in out)


def clusters(frame):
    """An encounter includes both robots. Non-contact rows share a 1.5D visit ID."""
    return np.where(frame.encounter_id >= 0, frame.encounter_id, -2 - frame.visit)


def fit_interval(x, y, clusters, seed=42):
    """OLS with a percentile interval from resampling whole encounters.

    Per-cluster Gram matrices keep the memory cost independent of the number
    of bootstrap draws. The point estimate itself uses the original design.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or len(clusters) != len(y):
        raise ValueError('Mismatched design matrix, target or clusters')
    if x.shape[1] == 0:
        return np.empty(0), np.empty((0, 2))
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)
    if rank != x.shape[1]:
        raise ValueError('Rank-deficient design')
    ids, inv = np.unique(clusters, return_inverse=True)
    count = len(ids)
    if count < config.MIN_CLUSTERS:
        raise ValueError('Insufficient independent encounters')
    width = x.shape[1]
    gram = np.zeros((count, width, width))
    rhs = np.zeros((count, width, 1))
    np.add.at(gram, inv, x[:, :, None] * x[:, None, :])
    np.add.at(rhs, inv, x[:, :, None] * y[:, None, None])
    draws = []
    rng = np.random.default_rng(seed)
    for start in range(0, config.BOOT, 64):
        weights = rng.multinomial(count, np.full(count, 1/count), min(64, config.BOOT-start))
        lhs = (weights @ gram.reshape(count, -1)).reshape(-1, width, width)
        b = (weights @ rhs.reshape(count, -1)).reshape(-1, width, 1)
        full = np.linalg.matrix_rank(lhs) == width
        if full.any():
            draws.append(np.linalg.solve(lhs[full], b[full])[:, :, 0])
    if not draws or sum(map(len, draws)) < config.BOOT / 2:
        raise ValueError('Too many rank-deficient bootstrap samples')
    tail = (1 - config.CI) / 2
    return coef, np.quantile(np.vstack(draws), [tail, 1-tail], axis=0).T


def _fields(frame):
    return design(*(frame[k].to_numpy() for k in PREDICTORS))


def _event_mse(squared, cluster):
    _, idx = np.unique(cluster, return_inverse=True)
    return np.bincount(idx, weights=squared) / np.bincount(idx)


def _validation(x, y, cluster, stages):
    """Leave a complete stage out. Average squared errors within encounters first."""
    held = {}
    error = np.empty_like(y)
    for (series, n), test in stages.items():
        fit = np.ones(len(y), dtype=bool)
        fit[test] = False
        coef, _, rank, _ = np.linalg.lstsq(x[fit], y[fit], rcond=1e-10)
        if rank != x.shape[1]:
            return None
        error[test] = (y[test] - x[test] @ coef)**2
        held[f's{series}_n{n}'] = float(np.sqrt(_event_mse(error[test], cluster[test]).mean()))
    mse = _event_mse(error, cluster)
    rmse = float(np.sqrt(mse.mean()))
    # Delta method for the standard error of sqrt(mean per-encounter MSE).
    se = float(mse.std(ddof=1) / (2 * rmse * np.sqrt(len(mse)))) if rmse > 0 else 0.
    return dict(rmse=rmse, se=se, stages=held)


def _supports(fronts, pair):
    """Project the front of the joint equation onto this pair type."""
    prefix = PREFIX[pair]
    seen = {}
    for seed, front in fronts.items():
        for terms in front:
            local = tuple(sorted(k.removeprefix(prefix) for k in terms
                                 if k == 'const' or k.startswith(prefix)))
            seen.setdefault(local, set()).add(int(seed))
    return seen


def select(frame, component, pair, fronts):
    """Score only EPDE supports in the outer training split. Refit the shortest within 1 SE."""
    frame = frame.loc[frame.chi == pair]
    stages = frame.groupby(['series', 'n'], sort=True).indices
    event = clusters(frame)
    if len(stages) < 2 or len(np.unique(event)) < config.MIN_CLUSTERS:
        raise ValueError(f'Too few training stages or encounters for pair {pair}')
    y = frame['res_' + component].to_numpy(dtype=float)
    fields = _fields(frame)
    candidates = []
    for terms, seeds in sorted(_supports(fronts, pair).items()):
        result = _validation(matrix(fields, terms), y, event, stages)
        scores = result if result is not None else dict(rmse=None, reason='singular training design')
        candidates.append(dict(terms=list(terms), seeds=sorted(seeds), **scores))
    usable = [c for c in candidates if c['rmse'] is not None]
    if not usable:
        raise ValueError(f'No identifiable EPDE support for chi={pair}, {component}')
    best = min(usable, key=lambda a: a['rmse'])
    near = [a for a in usable if a['rmse'] <= best['rmse'] + best['se'] + 1e-12]
    choice = min(near, key=lambda a: (len(a['terms']), a['rmse'], a['terms']))
    coef, ci = fit_interval(matrix(fields, choice['terms']), y, event, config.SEEDS[0])
    fit = dict(terms=choice['terms'], coef=coef.tolist(), ci=ci.tolist(), seeds=choice['seeds'],
               stable=len(choice['seeds']) >= 2, rows=len(y), clusters=len(np.unique(event)),
               encounters=int(frame.loc[frame.encounter_id >= 0, 'encounter_id'].nunique()),
               unit='rad/s' if component == 'spin' else 'cm/s', merged=False)
    return fit, candidates


def _merge(groups, frame, component):
    """Share coefficients if the two supports match and all marginal intervals overlap."""
    plus, minus = [groups[str(pair)][component] for pair in PREFIX]
    if plus['terms'] != minus['terms']:
        return
    if not all(max(a, c) <= min(b, d) for (a, b), (c, d) in zip(plus['ci'], minus['ci'])):
        return
    coef, ci = fit_interval(matrix(_fields(frame), plus['terms']),
                            frame['res_' + component], clusters(frame), config.SEEDS[0])
    for fit in (plus, minus):
        fit['separate'] = dict(coef=fit['coef'], ci=fit['ci'])
        fit.update(merged=True, coef=coef.tolist(), ci=ci.tolist())


def training_rows(frame, fold, sizes=config.TRAIN):
    train, test = config.FOLDS[fold]
    if not set(sizes) <= set(config.TRAIN + config.RESERVE) or test in train:
        raise ValueError('Forbidden training split')
    use = (frame.series.isin(train) & frame.n.isin(sizes) &
           (frame.r < config.CUTOFF) & (frame.at_wall == 0) & (frame.isolated == 1))
    data = frame.loc[use].sort_values([*GROUP_KEYS, 'frame']).reset_index(drop=True)
    if data.duplicated([*GROUP_KEYS, 'frame']).any():
        raise ValueError('Multiple neighbours in clean training rows')
    return data


def _predictors(frame):
    base = _fields(frame)
    chi = frame.chi.to_numpy()
    return {prefix + k: (chi == pair) * a for pair, prefix in PREFIX.items()
            for k, a in base.items() if k != 'const'}


def _discover(job):
    """Keep first fronts as small restartable files, including their input fingerprint."""
    folder, fold, component, seed, frame = job
    records = list(frame.groupby(list(GROUP_KEYS), sort=True).indices.values())
    if not records:
        raise ValueError('No eligible observations for EPDE')
    target = frame['res_' + component].to_numpy(dtype=float)
    predictors = _predictors(frame)
    settings = [config.H, seed, config.EPDE_POP, config.EPDE_EPOCHS,
                config.EPDE_RULE_TERMS, sorted(predictors), list(map(len, records))]
    digest = hashlib.sha256(json.dumps(settings).encode())
    for module in (Path(__file__), Path(__file__).with_name('epde_response.py')):
        digest.update(module.read_bytes())
    for array in [target, *predictors.values()]:
        digest.update(array.tobytes())
    path = folder / 'fronts' / f'{fold}_{component}_{seed}_{digest.hexdigest()}.json'
    if path.exists():
        front = json.loads(path.read_text(encoding='utf-8'))
    else:
        front = forward_front(records, target, predictors, seed)
        path.write_text(json.dumps(front, allow_nan=False) + '\n', encoding='utf-8')
    return fold, component, seed, front


def _assemble(folder, fold, frame, fronts, sizes):
    directory = folder / fold
    directory.mkdir(exist_ok=True)
    groups = {str(pair): {} for pair in PREFIX}
    candidates = dict(fronts=fronts, groups={str(pair): {} for pair in PREFIX})
    for component in COMPONENTS:
        for pair in PREFIX:
            fit, scores = select(frame, component, pair, fronts[component])
            groups[str(pair)][component] = fit
            candidates['groups'][str(pair)][component] = scores
        _merge(groups, frame, component)
    series, held = config.FOLDS[fold]
    rule = dict(fold=fold, train_series=series, train_sizes=sizes, held_out=held,
                status='candidate', horizon_s=config.H, cutoff_diameters=config.CUTOFF,
                units=dict(r='diameters', closing='cm/s', beta='rad', omega='rad/s'),
                features=dict(gap='max(0, cutoff_diameters - r)', gap2='gap^2',
                              closing_gap='closing * gap', cos_beta='cos(beta)',
                              sin_beta='sin(beta)', abs_omega='abs(omega)', const='1'),
                groups=groups)
    for name, result in [('candidates', candidates), ('rule', rule)]:
        path = directory / f'{name}.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return rule


def run(run, train_sizes=config.TRAIN):
    """Candidates are diagnostic until the separate controls have been checked."""
    from rtj.rule.encounters import read_stages

    folder = Path(run)
    (folder / 'fronts').mkdir(exist_ok=True)
    data = read_stages(folder, train_sizes)
    train = {fold: training_rows(data, fold, train_sizes) for fold in config.FOLDS}
    fronts = {fold: {component: {} for component in COMPONENTS} for fold in config.FOLDS}
    jobs = [(folder, fold, component, seed, frame)
            for fold, frame in train.items() for component in COMPONENTS for seed in config.SEEDS]
    workers = int(os.environ.get('RTJ_RULE_WORKERS', config.RULE_WORKERS))
    if workers < 1:
        raise ValueError('RTJ_RULE_WORKERS must be positive')
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for fold, component, seed, front in pool.map(_discover, jobs):
            fronts[fold][component][seed] = front
            print(f'EPDE {fold} {component}, seed {seed}: {len(front)} supports', flush=True)
    return {fold: _assemble(folder, fold, train[fold], fronts[fold], train_sizes) for fold in train}


if __name__ == '__main__':
    run(config.run_path())
