"""Small-group diagnostics for a fixed radial term and a new radial EPDE search.

Run after phantom.calibration. All outputs live under <out>/radial. No large
group, tangential response or spin response enters fitting or scoring.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.rule import checks, config, encounters, search
from phantom import calibration

PAIRS = (1, -1)
POOLED = 'pooled'
FIXED = ('closing_gap',)


def clean(run, out):
    """Exclude fallback robots as focal observations only, never as neighbours."""
    rows, counts = [], []
    for series in (1, 2, 3):
        for n in config.TRAIN:
            track = config.load_track(run, series, n)
            ids = track['robot_ids']
            own = calibration.params(out, series, n, ids)
            direct = set(calibration.eligible(out, series, n))
            if not direct <= set(ids):
                raise ValueError(f'Unexpected robot in calibration at s{series} n{n}')
            df = encounters.table(track, own)
            df = df.loc[(df.isolated == 1) & (df.at_wall == 0) & (df.r < config.CUTOFF)].copy()
            df['direct'] = df.robot.isin(direct)
            if not np.isfinite(df[['res_radial', *search.PREDICTORS]]).all().all():
                raise ValueError(f'Incomplete radial data at s{series} n{n}')
            counts.append(dict(series=series, n=n, calibrated=len(direct), fallback=len(ids)-len(direct),
                               all_rows=len(df), direct_rows=int(df.direct.sum()),
                               direct_with_fallback_neighbour=int((df.direct & ~df.neighbour.isin(direct)).sum())))
            rows.append(df)
    destination = out / 'radial'
    pd.DataFrame(counts).to_csv(destination / 'sample.csv', index=False)
    all_rows = pd.concat(rows, ignore_index=True)
    return {'all': all_rows, 'direct': all_rows.loc[all_rows.direct].reset_index(drop=True)}


def counts(df):
    return dict(rows=len(df), clusters=len(np.unique(search.clusters(df))),
                contacts=df.loc[df.encounter_id >= 0, 'encounter_id'].nunique(),
                visits=df.visit.nunique())


def subset(df, chi):
    return df if chi == POOLED else df.loc[df.chi == chi]


def features(df, terms):
    return search.matrix(search.design(*(df[k].to_numpy() for k in search.PREDICTORS)), terms)


def fixed(train, equal_events=False):
    fits = {}
    for pair in (*PAIRS, POOLED):
        part = subset(train, pair)
        x = features(part, FIXED)
        y = part.res_radial.to_numpy()
        cluster = search.clusters(part)
        if equal_events:
            _, index, n = np.unique(cluster, return_inverse=True, return_counts=True)
            scale = np.sqrt(n[index])
            x, y = x / scale[:, None], y / scale
        coef, ci = search.fit_interval(x, y, cluster, config.SEEDS[0])
        fits[pair] = dict(terms=list(FIXED), coef=coef.tolist(), ci=ci.tolist(), **counts(part))
    return fits


def predict(test, fits, pooled=False):
    pred = np.zeros(len(test))
    for pair in ([POOLED] if pooled else PAIRS):
        loc = np.ones(len(test), bool) if pooled else test.chi.to_numpy() == pair
        pred[loc] = features(test.loc[loc], fits[pair]['terms']) @ fits[pair]['coef']
    return pred


def metrics(data, name):
    """Equal weight per encounter, paired cluster bootstrap for RMSE differences.

    The reported slope is the observed-on-predicted slope through zero.
    Resampling on the held-out series is conditional on the fitted formula.
    """
    cluster = search.clusters(data)
    y = data.res_radial.to_numpy()
    p = data[name].to_numpy()
    k = counts(data)
    if not len(data):
        return k
    fixed_pred = data['fixed_pooled'].to_numpy()
    loss = np.column_stack((y**2, (y-p)**2, (y-fixed_pred)**2))
    units = checks._cluster_means(cluster, loss)
    rng = np.random.default_rng(config.SEEDS[0])
    draws = np.sqrt(checks._draws(units, rng))
    baseline, rmse, ref = np.sqrt(units.mean(axis=0))
    diffs = np.column_stack((draws[:, 1] - draws[:, 0], draws[:, 1] - draws[:, 2]))
    lower, upper = checks._bounds(diffs)
    slope, lo, hi, _ = checks.slope(p, y, cluster, np.random.default_rng(config.SEEDS[0]))
    return dict(**k, slope=slope, slope_lo=lo, slope_hi=hi, rmse=rmse, rmse_zero=baseline,
                delta_zero=rmse-baseline, delta_zero_lo=lower[0], delta_zero_hi=upper[0],
                improvement_pct=100*(1-rmse/baseline) if baseline else np.nan,
                delta_fixed_pooled=rmse-ref, delta_fixed_pooled_lo=lower[1],
                delta_fixed_pooled_hi=upper[1], row_rmse=np.sqrt(loss[:, 1].mean()),
                row_rmse_zero=np.sqrt(loss[:, 0].mean()), row_slope=(p@y)/(p@p) if p.any() else np.nan)


def sensitivity(folder, training, holdouts):
    """Diagnostic only. Match fitting weights to the cluster-weighted error."""
    coefficients, scores = [], []
    for (sample, fold), train in training.items():
        test = holdouts[sample][fold]
        fits = fixed(train, equal_events=True)
        fit = fits[POOLED]
        lo, hi = fit['ci'][0]
        coefficients.append(dict(sample=sample, fold=fold, held_series=config.FOLDS[fold][1],
                                 a=fit['coef'][0], a_lo=lo, a_hi=hi, **counts(train)))
        test['fixed_equal_events'] = predict(test, fits, pooled=True)
    for sample, folds in holdouts.items():
        pooled = pd.concat(list(folds.values()), ignore_index=True)
        for fold, data in [*folds.items(), ('OOF', pooled)]:
            scores.append(dict(sample=sample, fold=fold, model='fixed_equal_events',
                               **metrics(data, 'fixed_equal_events')))
    for name, result in [('equal_event_fits', coefficients), ('equal_event_scores', scores)]:
        pd.DataFrame(result).to_csv(folder / (name + '.csv'), float_format='%.10g', index=False)


def evaluate(folder, holdouts, models):
    by_fold, by_size = [], []
    for sample, folds in holdouts.items():
        all_folds = pd.concat(list(folds.values()), ignore_index=True)
        for fold, data in [*folds.items(), ('OOF', all_folds)]:
            held = config.FOLDS[fold][1] if fold != 'OOF' else '1-3'
            for pair in (*PAIRS, POOLED):
                group = subset(data, pair)
                for model in models:
                    key = dict(sample=sample, fold=fold, held_series=held, chi=pair, model=model)
                    by_fold.append(dict(**key, **metrics(group, model)))
                    for n in config.TRAIN:
                        part = group.loc[group.n == n]
                        by_size.append(dict(**key, n=n, **metrics(part, model)))
    for title, values in [('scores', by_fold), ('scores_by_n', by_size)]:
        pd.DataFrame(values).to_csv(folder / (title + '.csv'), float_format='%.10g', index=False)


def radial_fronts(folder, training):
    jobs = []
    fronts = {}
    for (sample, fold), train in training.items():
        destination = folder / sample
        (destination / 'fronts').mkdir(exist_ok=True, parents=True)
        jobs.extend((destination, fold, 'radial', seed, train) for seed in config.SEEDS)
        fronts[sample, fold] = {}
    workers = int(os.environ.get('RTJ_RULE_WORKERS', config.RULE_WORKERS))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for job, (fold, _, seed, support) in zip(jobs, pool.map(search._discover, jobs)):
            sample = job[0].name
            fronts[sample, fold][seed] = support
            print(f'{sample} {fold} EPDE radial {seed}, {len(support)} supports', flush=True)
    return fronts


def run(run, out, fixed_only=False):
    folder = out / 'radial'
    folder.mkdir(exist_ok=True, parents=True)
    training, holdouts, coefficients = {}, {}, []
    for sample, data in clean(run, out).items():
        holdouts[sample] = {}
        for fold, (series, held) in config.FOLDS.items():
            train = search.training_rows(data, fold)
            test = data.loc[data.series == held].copy()
            if held in set(train.series) or set(train.series) != set(series):
                raise ValueError('Bad train/test split')
            training[sample, fold] = train
            fits = fixed(train)
            for pair, fit in fits.items():
                lo, hi = fit['ci'][0]
                coefficients.append(dict(sample=sample, fold=fold, held_series=held, chi=pair,
                                         a=fit['coef'][0], a_lo=lo, a_hi=hi, **counts(subset(train, pair))))
            test['fixed_pooled'] = predict(test, fits, pooled=True)
            test['fixed_by_chi'] = predict(test, fits)
            holdouts[sample][fold] = test
    pd.DataFrame(coefficients).to_csv(folder / 'fixed.csv', index=False, float_format='%.10g')
    models = ['fixed_pooled', 'fixed_by_chi']
    evaluate(folder, holdouts, models)
    sensitivity(folder, training, holdouts)
    print('Fixed diagnostics saved', flush=True)
    if fixed_only:
        return
    fronts = radial_fronts(folder, training)
    epde = []
    for (sample, fold), train in training.items():
        groups, candidates = {}, {}
        for pair in PAIRS:
            law, scores = search.select(train, 'radial', pair, fronts[sample, fold])
            groups[str(pair)] = {'radial': law}
            candidates[str(pair)] = scores
        search._merge(groups, train, 'radial')
        fits = {pair: groups[str(pair)]['radial'] for pair in PAIRS}
        for pair, fit in fits.items():
            epde.append(dict(sample=sample, fold=fold, held_series=config.FOLDS[fold][1], chi=pair,
                             terms=' '.join(fit['terms']) or 'zero', coef=json.dumps(fit['coef']),
                             ci=json.dumps(fit['ci']), seeds=' '.join(map(str, fit['seeds'])),
                             stable=fit['stable'], merged=fit['merged'], same_term=tuple(fit['terms']) == FIXED))
        result = dict(sample=sample, fold=fold, train_series=config.FOLDS[fold][0],
                      held_out=config.FOLDS[fold][1], sizes=config.TRAIN, groups=groups,
                      fronts=fronts[sample, fold], candidates=candidates, status='diagnostic')
        (folder / sample / (fold + '.json')).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        test = holdouts[sample][fold]
        test['epde'] = predict(test, fits)
    pd.DataFrame(epde).to_csv(folder / 'epde.csv', index=False)
    evaluate(folder, holdouts, [*models, 'epde'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixed-only', action='store_true')
    opt = parser.parse_args()
    run(opt.run, opt.out, opt.fixed_only)
