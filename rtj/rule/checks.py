"""Checks of a frozen local law. Sampling units are visits, not individual frames."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.rule.encounters import read_stages
from rtj.rule.config import (BINS, BOOT, CI, CONTACT, CUTOFF, FOLDS, MATCH_MIN, MIN_CLUSTERS,
                             OBSERVE, PRIMARY, SEEDS, SLOPE_MAX, SLOPE_MIN,
                             TEST, TRAIN, run_path)

COMPONENTS = ('radial', 'tangential', 'spin')
GROUPS = (-1, 1)
COLUMNS = ('fold', 'chi', 'check', 'component', 'n', 'value', 'lo', 'hi', 'passed', 'detail')
RESPONSES = ['res_' + c for c in COMPONENTS]
BASE = ['series', 'n', 'chi', 'r', 'encounter_id', 'at_wall', 'isolated', *RESPONSES]
FEATURES = ['r', 'closing', 'beta', 'chi', 'omega']
EXTRA = ['visit', 'robot', 'frame', 'sign', 'n_near', 'closing', 'beta', 'omega',
         'ux', 'uy', 'dx', 'dy']


def _write(path, records, columns=None):
    pd.DataFrame(records, columns=columns).to_csv(path, index=False, float_format='%.10g')


def _row(fold, chi, check, component, n, value, lo, hi, passed, detail):
    return dict(zip(COLUMNS, (fold, chi, check, component, n, value, lo, hi,
                              'insufficient' if passed is None else 'pass' if passed else 'fail',
                              detail)))


def _small(folder, shifted):
    """Read only rows used for the prespecified diagnostics in stages 2–5."""
    frame = read_stages(folder, TRAIN, shifted=shifted, columns=BASE + ['block'])
    return frame.loc[(frame.at_wall == 0) & (frame.isolated == 1)]


def _cluster_means(groups, values):
    """Each encounter contributes a single row, including both focal directions."""
    _, ix = np.unique(groups, return_inverse=True)
    count = np.bincount(ix)
    return np.column_stack([np.bincount(ix, weights=v) / count for v in values.T])


def _draws(values, rng):
    """Draw means with replacement, batching to bound the largest scratch array."""
    size = len(values)
    result = np.full((BOOT, values.shape[1]), np.nan)
    if size >= MIN_CLUSTERS:
        batch = max(1, min(BOOT, 150000 // size))
        for start in range(0, BOOT, batch):
            stop = min(start + batch, BOOT)
            indices = rng.integers(size, size=(stop - start, size))
            result[start:stop] = values[indices].mean(axis=1)
    return result


def _bounds(draws):
    tail = (1 - CI) / 2
    if not np.isfinite(draws).all():
        return np.full((2,) + draws.shape[1:], np.nan)
    return np.quantile(draws, (tail, 1 - tail), axis=0)


def _mean(frame, key, rng):
    x = _cluster_means(frame[key].to_numpy(), frame[RESPONSES].to_numpy(float))
    value = x.mean(axis=0) if len(x) else np.full(len(RESPONSES), np.nan)
    return value, _draws(x, rng), len(x)


def _zero(lo, hi):
    return bool(lo <= 0 <= hi) if np.isfinite([lo, hi]).all() else None


def _curves(frame, fold, chi, source, rng):
    for a, b in zip(BINS, BINS[1:]):
        cut = frame.loc[(frame.r >= a) & (frame.r < b)]
        key = 'encounter_id' if b <= CONTACT else 'block'
        value, samples, count = _mean(cut, key, rng)
        lo, hi = _bounds(samples)
        for i, component in enumerate(COMPONENTS):
            yield dict(fold=fold, chi=chi, component=component, source=source,
                       r_lo=a, r_hi=b, r=cut.r.mean(), value=value[i], lo=lo[i], hi=hi[i],
                       clusters=count, rows=len(cut))


def _diagnostics(real, shifted, fold, chi, rng):
    """Locality and 10 s placebo. Report both real signal and placebo, even on failure."""
    far, near, controls, rows = {}, {}, [], []
    for source, frame in [('real', real), ('shifted', shifted)]:
        far[source] = _mean(frame.loc[(frame.r >= CUTOFF) & (frame.r < OBSERVE)], 'block', rng)
        close = frame.loc[(frame.r < CONTACT) & (frame.encounter_id >= 0)]
        near[source] = close
    # Matched cuts diagnose shifted, physically impossible overlaps. They never
    # replace the two main results or change the search guard.
    for source in ('real', 'shifted'):
        part = near[source]
        near[source + '_matched'] = part.loc[part.r >= MATCH_MIN]
    delta = far['real'][0] - far['shifted'][0]
    lower, upper = _bounds(far['real'][1] - far['shifted'][1])
    for i, component in enumerate(COMPONENTS):
        rows.append(_row(fold, chi, 1, component, '2-5', delta[i], lower[i], upper[i],
                         _zero(lower[i], upper[i]),
                         f"far visits real={far['real'][2]}, shifted={far['shifted'][2]}"))
    tests = {}
    estimates = {}
    for source, part in near.items():
        value, draws, count = _mean(part, 'encounter_id', rng)
        estimates[source] = (value, draws, count)
        lo, hi = _bounds(draws)
        tests[source] = []
        for i, component in enumerate(COMPONENTS):
            zero = _zero(lo[i], hi[i])
            tests[source].append(zero)
            controls.append(dict(fold=fold, chi=chi, component=component, source=source,
                                 value=value[i], lo=lo[i], hi=hi[i], encounters=count,
                                 includes_zero=zero, rows=len(part)))
    lo, hi = _bounds(estimates['shifted'][1])
    for i, component in enumerate(COMPONENTS):
        real_zero, shifted_zero = tests['real'][i], tests['shifted'][i]
        if shifted_zero is False:
            ok, reason = False, 'nonzero shifted control'
        elif real_zero is None or shifted_zero is None:
            ok, reason = None, 'too few encounters'
        elif real_zero:
            ok, reason = False, 'real response not distinguished from zero'
        else:
            ok, reason = True, 'real response detected, shifted control compatible with zero'
        detail = (f"{reason}, real={estimates['real'][0][i]:.6g}, "
                  f"encounters real={estimates['real'][2]}, shifted={estimates['shifted'][2]}")
        rows.append(_row(fold, chi, 5, component, '2-5', estimates['shifted'][0][i],
                         lo[i], hi[i], ok, detail))
    return rows, controls


def preliminary(run, training=False):
    """Write 1 and 5 without fitting anything. Never use held-out rows for model selection.

    The near radial residual is the primary pre-search guard. All component-level
    outcomes remain visible for the final joint evaluation, including null responses.
    """
    folder = Path(run)
    raw = {'real': _small(folder, False), 'shifted': _small(folder, True)}
    rows, controls, curves = [], [], []
    for index, (fold, (train, test)) in enumerate(FOLDS.items()):
        for chi in GROUPS:
            rng = np.random.default_rng([SEEDS[0], index, chi + 1, int(training)])
            selected = {name: df.loc[df.series.isin(train if training else (test,)) & (df.chi == chi)]
                        for name, df in raw.items()}
            tests, diagnostics = _diagnostics(**selected, fold=fold, chi=chi, rng=rng)
            rows.extend(tests)
            controls.extend(diagnostics)
            for name, frame in selected.items():
                curves.extend(_curves(frame, fold, chi, name, rng))
    prefix = 'train_' if training else ''
    _write(folder / (prefix + 'response.csv'), curves)
    _write(folder / (prefix + 'control.csv'), controls)
    _write(folder / (prefix + 'preliminary.csv'), rows, COLUMNS)
    if not training:
        _write(folder / 'checks.csv', rows, COLUMNS)
    return all(r['passed'] == 'pass' for r in rows
               if r['check'] == 5 and r['component'] == PRIMARY)


def slope(predicted, observed, clusters, rng):
    """Calibration slope through zero. A vector contributes one dot product.

    Average cross-products within each encounter before pooling encounters.
    Resample entire encounters and leave an unidentifiable slope unscored.
    """
    x, y = (np.asarray(z, dtype=float) for z in (predicted, observed))
    if x.shape != y.shape or len(x) != len(clusters) or x.ndim not in (1, 2):
        raise ValueError('Mismatched calibration data')
    if x.ndim == 1:
        x, y = x[:, None], y[:, None]
    units = _cluster_means(clusters, np.column_stack(((x*y).sum(1), (x*x).sum(1))))
    numerator, denominator = units.sum(axis=0)
    if denominator <= 0 or not np.isfinite([numerator, denominator]).all():
        return np.nan, np.nan, np.nan, len(units)
    draws = _draws(units, rng)
    ratio = np.divide(draws[:, 0], draws[:, 1], out=np.full(BOOT, np.nan), where=draws[:, 1] > 0)
    lo, hi = _bounds(ratio)
    return numerator / denominator, lo, hi, len(units)


def _score_input(path):
    """Keep the seven held-out sizes, never the two reserve stages."""
    parts = []
    for part in pd.read_csv(path, usecols=BASE + EXTRA, chunksize=50000):
        mask = (part.n.isin(TRAIN + TEST) & (part.at_wall == 0) & (part.r < CUTOFF)
                & ((part.isolated == 1) | (part.n_near >= 2)))
        parts.append(part.loc[mask].copy())
    return pd.concat(parts, ignore_index=True)


def _features(frame):
    return [frame[k].to_numpy() for k in FEATURES]


def _single(fold, chi, test_rows, rule, rng):
    from rtj.rule.search import apply_rule, clusters

    for n in TRAIN + TEST:
        group = test_rows.loc[(test_rows.n == n) & (test_rows.chi == chi)]
        if len(group):
            pred = apply_rule(rule, *_features(group))
            cluster = clusters(group)
        else:
            pred, cluster = (np.array([]),) * 3, np.array([], dtype=int)
        for k, component in enumerate(COMPONENTS):
            target = group[RESPONSES[k]].to_numpy()
            value, lo, hi, count = slope(pred[k], target, cluster, rng)
            passed = bool(lo <= 1 <= hi) if np.isfinite([lo, hi]).all() else None
            yield _row(fold, chi, 2, component, n, value, lo, hi, passed,
                       f'isolated clusters={count}, rows={len(group)}')


def _common(intervals):
    """Test joint intersection over fits for each coefficient, without ordering effects."""
    arr = np.asarray(intervals, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or not np.isfinite(arr).all():
        return None
    return bool(arr[:, 0].max() <= arr[:, 1].min())


def _replicate(fold, chi, component, rules):
    fits = [r['groups'][str(chi)][component] for r in rules.values()]
    sets = [set(m['terms']) for m in fits]
    terms = sorted(set.union(*sets))
    if not terms:
        return _row(fold, chi, 3, component, '', None, None, None, None, 'no active terms')
    common = set.intersection(*sets)
    tests = [_common([m['ci'][m['terms'].index(t)] for m in fits]) for t in common]
    stable = all(m['stable'] for m in fits)
    if len(common) != len(terms) or not stable or False in tests:
        passed = False
    elif None in tests:
        passed = None
    else:
        passed = True
    detail = (f'same support={len(common) == len(terms)}, stable seeds={stable}, '
              f'common intervals={tests.count(True)}/{len(terms)}')
    return _row(fold, chi, 3, component, '', tests.count(True)/len(terms), None, None, passed, detail)


def _multi_predictions(frame, response):
    """Sum every neighbour in the support before comparing against one target per robot."""
    radial, lateral, spin = response
    q = frame[['series', 'n', 'robot', 'frame', 'dx', 'dy', 'res_spin']].copy()
    q['pred_x'] = radial * frame.ux - lateral * frame.sign * frame.uy
    q['pred_y'] = radial * frame.uy + lateral * frame.sign * frame.ux
    q['pred_spin'] = spin
    q['same'] = (frame.chi == 1) & (frame.r < CONTACT)
    q['different'] = (frame.chi == -1) & (frame.r < CONTACT)
    keys = ['series', 'n', 'robot', 'frame']
    out = q.groupby(keys, as_index=False, sort=True).agg(
        dx=('dx', 'first'), dy=('dy', 'first'), res_spin=('res_spin', 'first'),
        pred_x=('pred_x', 'sum'), pred_y=('pred_y', 'sum'), pred_spin=('pred_spin', 'sum'),
        same=('same', 'sum'), different=('different', 'sum'))
    # Exclude incomplete observations if a neighbouring track was invalid at this time.
    out = out.loc[out.same + out.different >= 2].copy()
    split = out[['series', 'n', 'robot']].diff().ne(0).any(axis=1) | out.frame.diff().ne(1)
    out['episode'] = split.cumsum()
    return out


def _multi(fold, frame, rule, rng):
    from rtj.rule.search import apply_rule

    summed = _multi_predictions(frame, apply_rule(rule, *_features(frame))) if len(frame) else frame
    for chi in GROUPS:
        for component, cols, ref in [('velocity', ['pred_x', 'pred_y'], ['dx', 'dy']),
                                     ('spin', ['pred_spin'], ['res_spin'])]:
            value = lo = hi = np.nan
            counts = 0
            if len(summed):
                selected = summed.loc[summed['same' if chi == 1 else 'different'] > 0]
                value, lo, hi, counts = slope(selected[cols], selected[ref], selected.episode, rng)
            passed = (bool(SLOPE_MIN <= value <= SLOPE_MAX)
                      if counts >= MIN_CLUSTERS and np.isfinite(value) else None)
            yield _row(fold, chi, 4, component, '10,20,30', value, lo, hi, passed,
                       f'at least one such close neighbour, mixed episodes shared, episodes={counts}')


def _mirror(fold, chi, component, train, rule, records):
    """Refit the chosen support by focal chirality on the two training series only."""
    from rtj.rule.search import clusters, design, fit_interval, matrix

    terms = rule['groups'][str(chi)][component]['terms']
    fits = []
    for sign in (-1, 1):
        frame = train.loc[(train.chi == chi) & (train.sign == sign)]
        if not terms or not len(frame) or len(np.unique(clusters(frame))) < MIN_CLUSTERS:
            break
        x = matrix(design(*_features(frame)), terms)
        y = frame['res_' + component].to_numpy()
        if np.linalg.matrix_rank(x) < x.shape[1]:
            break
        try:
            coef, ci = fit_interval(x, y, clusters(frame), seed=SEEDS[0])
        except ValueError:
            # A sign subset may not generate enough full-rank bootstrap replicates.
            break
        fits.append(ci)
        for term, value, (lo, hi) in zip(terms, coef, ci):
            records.append(dict(fold=fold, chi=chi, component=component, sign=sign,
                                term=term, value=value, lo=lo, hi=hi))
    passed, value = None, None
    detail = 'missing support, too few visits or unidentified coefficients'
    if len(fits) == 2:
        tests = [_common(pair) for pair in zip(*fits)]
        value = tests.count(True) / len(tests)
        passed = False if False in tests else None if None in tests else True
        detail = f'CW/CCW overlap={tests.count(True)}/{len(terms)} coefficients'
    return _row(fold, chi, 6, component, '2-5', value, None, None, passed, detail)


def run(run):
    folder = Path(run)
    preliminary(folder)
    rows = pd.read_csv(folder / 'preliminary.csv').to_dict('records')
    rules = {fold: json.loads((folder / fold / 'rule.json').read_text(encoding='utf-8'))
             for fold in FOLDS}
    data = _score_input(folder / 'encounters.csv')
    single = data.loc[data.isolated == 1]
    mirror = []
    for index, (fold, (train, test)) in enumerate(FOLDS.items()):
        rng = np.random.default_rng([SEEDS[0], index])
        fit = single.loc[single.series.isin(train) & single.n.isin(TRAIN)]
        held = single.loc[single.series == test]
        for chi in GROUPS:
            rows.extend(_single(fold, chi, held, rules[fold], rng))
            for component in COMPONENTS:
                rows.append(_replicate(fold, chi, component, rules))
                rows.append(_mirror(fold, chi, component, fit, rules[fold], mirror))
        multi = data.loc[(data.series == test) & data.n.isin(TEST) & (data.n_near >= 2)]
        rows.extend(_multi(fold, multi, rules[fold], rng))
    rows.sort(key=lambda r: (r['fold'], r['chi'], r['check']))
    _write(folder / 'checks.csv', rows, COLUMNS)
    _write(folder / 'mirror.csv', mirror, ['fold', 'chi', 'component', 'sign', 'term', 'value', 'lo', 'hi'])
    return all(r['passed'] == 'pass' for r in rows)


if __name__ == '__main__':
    run(run_path())
