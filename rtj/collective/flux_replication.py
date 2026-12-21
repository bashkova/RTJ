"""Descriptive reconstruction of the fixed models proposed after stage 2 v2.

The three review tables are optional private comparison inputs. The calculation
uses only the 45 internal field files and never uses external scores or data.
Each observed (sign, time link, radius) receives equal weight here; the v2
registered search uses equal stage weights. M1 and M2 are local table labels.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def slope(x, y):
    """Least squares through the origin."""
    return np.sum(x * y) / np.sum(x * x)


def summaries(g, signed, radial, interior):
    """Time is axis 0. Only the two azimuthal slopes omit the wall strip."""
    gm, tm = g.mean(0), signed.mean(0)
    dg = g - gm
    return dict(mean_share=np.mean(tm**2) / np.mean(signed**2),
                k_mean=slope(gm[interior], tm[interior]),
                k_fluct=slope(dg[:, interior], (signed-tm)[:, interior]),
                D_fluct=slope(dg, radial.mean(0)-radial))


def stage(f):
    """Return unnormalised cross products, sample count and sign diagnostics."""
    signs, g, n, phi = f['signs'], f['dn'], f['n_link'], f['phi']
    if not np.array_equal(signs, [-1, 1]):
        raise ValueError('Expected v2 spin order cw, ccw')
    t = signs[:, None, None] * f['jphi']
    wall = (17.565 - f['r']) < .25 * 4.87
    matrix = np.column_stack((g.ravel(), (n * wall).ravel(), t.ravel()))
    stats = [dict(spin=spin, **summaries(g[i], t[i], phi[i], ~wall))
             for i, spin in enumerate(('cw', 'ccw'))]
    return matrix.T @ matrix, len(matrix), stats


def fit(gram, terms):
    """OLS for g alone or (g, nW). May operate on resampled Gram matrices."""
    return np.linalg.solve(gram[..., :terms, :terms], gram[..., :terms, 2:3])[..., 0]


def coefficients(grams, series):
    """Record bootstrap within one series, conditioning on the model form."""
    rng = np.random.default_rng(20261230 + series)
    indices = rng.integers(len(grams), size=(1000, len(grams)))
    draws = grams[indices].sum(axis=1)
    for count in (1, 2):
        beta = fit(grams.sum(axis=0), count)
        low, high = np.quantile(fit(draws, count), [.025, .975], axis=0)
        for i, term in enumerate(('g', 'nW')[:count]):
            yield dict(model=f'M{count}', series=series, term=term,
                       coef=beta[i], lo=low[i], hi=high[i])


def validation(grams, points):
    """Fit on two series, compute the pooled test RMSE on the third."""
    for fold, held in zip('ABC', (3, 2, 1)):
        train = sum(g for s, g in grams.items() if s != held)
        test = grams[held]
        zero = np.sqrt(test[2, 2] / points[held])
        for count in (1, 2):
            residual = np.array([0., 0., -1.])
            residual[:count] = fit(train, count)
            rmse = np.sqrt(max(0., residual @ test @ residual) / points[held])
            yield dict(fold=fold, held=held, model=f'M{count}', rmse=rmse,
                       rmse_zero=zero, gain_pct=100*(1-rmse/zero))


def trends(full, separate):
    """A fluctuation slope by sign is not a two-term fit to the full field."""
    for s, sizes in full.groupby('series'):
        signs = separate[separate.series == s]
        for table, measure in ((sizes, 'kappa'), (sizes, 'w'),
                               (signs, 'k_fluct'), (sizes, 'k_fluct_mean')):
            yield dict(series=s, measure=measure, n_rows=len(table),
                       rho_spearman=spearmanr(table.N, table[measure]).statistic)


def run(fields: Path, out: Path):
    """Create five public tables from internal fields alone."""
    out.mkdir(parents=True, exist_ok=True)
    stats, by_size, fixed = [], [], []
    grams, points = {}, {}
    for series in (1, 2, 3):
        records = []
        points[series] = 0
        for n in range(16, 31):
            with np.load(fields / f'S{series}_N{n}.npz', allow_pickle=False) as f:
                gram, count, rows = stage(f)
            records.append(gram)
            points[series] += count
            stats.extend(dict(series=series, N=n, **r) for r in rows)
            kappa, w = fit(gram, 2)
            by_size.append(dict(series=series, N=n, kappa=kappa, w=w,
                                k_fluct_mean=np.mean([r['k_fluct'] for r in rows])))
        grams[series] = np.sum(records, axis=0)
        fixed.extend(coefficients(np.array(records), series))
    full = pd.DataFrame(by_size)
    separate = pd.DataFrame(stats)
    tables = dict(fixed_models=pd.DataFrame(fixed),
                  fixed_models_cv=pd.DataFrame(validation(grams, points)),
                  mean_vs_fluct=separate, fixed_by_size=full,
                  fixed_trends=pd.DataFrame(trends(full, separate)))
    for name, table in tables.items():
        table.to_csv(out / f'{name}.csv', index=False, float_format='%.17g', lineterminator='\n')


def compare(review_dir: Path, out: Path, private_out: Path):
    """Join independently calculated values to the three supplied review CSVs."""
    private_out.mkdir(parents=True, exist_ok=True)
    keys = dict(fixed_models=['model','series','term'],
                fixed_models_cv=['fold','held','model'],
                mean_vs_fluct=['series','N','spin'])
    for name, ids in keys.items():
        source = pd.read_csv(review_dir / f'stage2v2_review_{name}.csv', float_precision='round_trip')
        calc = pd.read_csv(out / f'{name}.csv', float_precision='round_trip')
        if 'model' in ids:
            source['model'] = source.model.str.split(':').str[0]
        both = calc.merge(source, on=ids, suffixes=('', '_review'), how='outer',
                          validate='one_to_one', indicator=True)
        if not (both.pop('_merge') == 'both').all():
            raise ValueError(f'Unmatched keys in {name}')
        for col in calc.columns:
            if col not in ids:
                both[col+'_diff'] = both[col] - both[col+'_review']
        both.to_csv(private_out / f'{name}_comparison.csv', index=False, lineterminator='\n')
