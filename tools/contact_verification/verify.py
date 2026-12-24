#!/usr/bin/env python3
"""Independent audit of frozen PWM 10 evaluation tables. Only the Python stdlib.

Usage: python verify.py OUT ROTATION_CSV
The script does not read trajectories, fit models, or import RTJ code.
"""
import argparse
from collections import defaultdict
import csv
import gzip
from math import floor, fsum, isclose, isfinite, isnan, nan
from pathlib import Path
from statistics import median

SPLITS = ('A', 'B', 'C')
MODELS = ('M0', 'M3', 'M4', 'M4w')
LABELS = ('N30_PWM10_D41', 'N40_PWM10_D40', 'N40_PWM10_D41')
PRIMARY = ('U_cw', 'U_ccw', 'q', 'C')
METRICS = PRIMARY + ('p4', 'm')
RUNS, REQUIRED = 50, 25
ABS_TOL, REL_TOL = 1e-8, 1e-8


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as source:
        for i, row in enumerate(csv.DictReader(source, strict=True), 2):
            if None in row or None in row.values():
                raise ValueError(f'{path} line {i} has a different number of fields')
            yield row


def number(text):
    return float(text) if text.strip().lower() not in ('', 'na', 'nan', '<na>', 'none', 'null') else nan


def near(x, y):
    return (isnan(x) and isnan(y)) or isclose(x, y, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def unique_add(d, key, value):
    if key in d:
        raise ValueError(f'Duplicate {key}')
    d[key] = value


def measures(row):
    x = {name: number(row[name]) for name in METRICS[:-1]}
    x['m'] = (x['U_cw'] + x['U_ccw']) / 2
    if 'm' in row and not near(number(row['m']), x['m']):
        raise ValueError(f"Incorrect paired m in {row['label']}")
    return x


def load(folder, rotation_csv):
    obs, sim, rot = {}, defaultdict(dict), {}
    for row in read(folder / 'observed.csv'):
        if row['label'] in LABELS:
            unique_add(obs, row['label'], measures(row))
    for row in read(folder / 'simulations.csv.gz'):
        label, name, fold = row['label'], row['model'], row['split']
        if label not in LABELS or name not in MODELS:
            continue
        i = number(row['k'])
        if fold not in SPLITS or i not in range(RUNS):
            raise ValueError(f'Unexpected fold {fold} or realization {i}')
        unique_add(sim[fold, name, label], int(i), measures(row))
    for row in read(rotation_csv):
        key = row['split'], row['model'], row['front']
        if key[0] not in SPLITS or key[1] not in MODELS:
            continue
        if key[2] not in ('same', 'other'):
            raise ValueError(f'Unexpected neighbour type in {key}')
        valid, ratio = number(row['valid']), number(row['median'])
        if valid not in range(REQUIRED, RUNS + 1) or not isfinite(ratio):
            state = 'unknown'
        else:
            state = 'pass' if .9 <= ratio <= 1.1 else 'fail'
            expected = 'inside' if state == 'pass' else 'outside'
            if row['status'] != expected:
                state = 'unknown'
        unique_add(rot, key, state)
    return obs, sim, rot


def quantile(sorted_values, percent):
    # Interpolate order statistics using integer ranks, not NumPy.
    if not sorted_values:
        return nan
    i, frac = divmod((len(sorted_values)-1) * percent, 100)
    if not frac:
        return sorted_values[i]
    return (100-frac)/100 * sorted_values[i] + frac/100 * sorted_values[i+1]


def band(observed, draw, target):
    samples = sorted(d[target] for d in draw.values() if isfinite(d[target]))
    estimate = observed.get(target, nan)
    a, b = [quantile(samples, p) for p in (5, 95)]
    width = b-a
    supported = isfinite(estimate) and len(draw) == RUNS and len(samples) >= REQUIRED
    cost = width + 20*(max(a-estimate, 0) + max(estimate-b, 0)) if supported else nan
    return dict(observed=estimate, runs=len(draw), finite=len(samples), enough=supported,
                lo=a, median=quantile(samples, 50), hi=b, width=width, score=cost,
                covered=a <= estimate <= b if supported else None)


def bands(obs, sim):
    result = {}
    for fold in SPLITS:
        for t in METRICS:
            for name in MODELS:
                for rec in LABELS:
                    result[fold, name, rec, t] = band(obs.get(rec, {}), sim[fold, name, rec], t)
            m0 = [result[fold, 'M0', rec, t] for rec in LABELS]
            scale = nan
            if t in PRIMARY and all(r['enough'] for r in m0):
                width = median(row['width'] for row in m0)
                if width > 0:
                    scale = width
            for name in MODELS:
                for rec in LABELS:
                    row = result[fold, name, rec, t]
                    row.update(m0_scale=scale, scaled=row['score']/scale)
    return result


def decide(success, known=True):
    return ('pass' if success else 'fail') if known else 'unknown'


def combine(votes, rotation=False):
    votes = set(votes)
    if rotation and 'fail' in votes:
        return 'fail'
    if 'unknown' in votes:
        return 'unknown'
    return decide('fail' not in votes)


def average(values):
    seq = list(values)
    return fsum(seq)/len(seq)


def score_tables(b, rot):
    rows, decisions = {}, {}
    for fold in SPLITS:
        for name in MODELS:
            error = {t: average(b[fold, name, rec, t]['scaled'] for rec in LABELS) for t in PRIMARY}
            loss = average(error.values())
            p4 = average(b[fold, name, rec, 'p4']['score'] for rec in LABELS)
            if name == 'M0':
                base, p4_base = loss, p4
            ratio = p4 / p4_base if p4_base > 0 else nan
            paired = [b[fold, name, rec, 'm']['covered'] for rec in LABELS[1:]]
            wins = decide(loss < base, isfinite(loss) and isfinite(base))
            rows[fold, name] = dict(**error, loss=loss, loss_m0=base, p4_score=p4,
                p4_m0=p4_base, p4_ratio=ratio, win='baseline' if name == 'M0' else wins,
                wall_40=decide(all(paired), None not in paired),
                p4_control=decide(ratio <= 1.1, isfinite(ratio)),
                rotation=combine([rot.get((fold,name,which),'unknown')
                                  for which in ('same','other')], rotation=True))
    for name in MODELS:
        subset = [rows[fold, name] for fold in SPLITS]
        checks = {rule: combine([r[rule] for r in subset], rotation=(rule=='rotation'))
                  for rule in ('win','wall_40','p4_control','rotation')}
        if name == 'M0':
            checks['win'] = state = 'baseline'
        else:
            state = combine(checks.values())
        decisions[(name,)] = dict(**checks, status=state, total_loss=fsum(r['loss'] for r in subset))
    return rows, decisions


def ranking(decisions):
    contenders = [key[0] for key, d in decisions.items() if d['status'] == 'pass']
    missing = [key[0] for key, d in decisions.items() if d['status'] == 'unknown']
    total = lambda name: decisions[name,]['total_loss']
    contenders.sort(key=total)
    best = total(contenders[0]) if contenders else nan
    tied = [name for name in contenders if total(name)==best or total(name)-best < .05 * best]
    outcome = 'tie' if len(tied)>1 else 'winner' if tied else 'unknown' if missing else 'none'
    return {(): dict(status=outcome, models='|'.join(tied), best_loss=best,
                     unresolved='|'.join(missing))}


def check(path, fields, calculated):
    given = {}
    for row in read(path):
        unique_add(given, tuple(row[c] for c in fields), row)
    if given.keys() != calculated.keys():
        raise ValueError(f'Different row keys for {path.name}: {given.keys() ^ calculated.keys()}')
    diff = 0.
    for key, row in calculated.items():
        for col, expected in row.items():
            raw = given[key][col]
            if isinstance(expected, str):
                ok = raw == expected
            elif expected is None:
                ok = raw.strip().lower() in ('','none','nan','null')
            elif isinstance(expected,bool):
                ok = raw.lower() == str(expected).lower()
            else:
                value = number(raw)
                ok = near(value, expected)
                if isfinite(value):
                    diff = max(diff, abs(value-expected))
            if not ok:
                raise ValueError(f'{path.name} {key} {col} expected {expected!r}, found {raw!r}')
    print(f'{path.name}  rows={len(given)}  max_abs_difference={diff:.3g}')


def verify(folder, rotation_csv):
    obs, sim, rot = load(folder, rotation_csv)
    b = bands(obs, sim)
    scores, decisions = score_tables(b, rot)
    check(folder/'bands.csv', ('split','model','label','target'), b)
    check(folder/'scores.csv', ('split','model'), scores)
    check(folder/'decisions.csv', ('model',), decisions)
    check(folder/'ranking.csv', (), ranking(decisions))
    print('Independent audit passed', ranking(decisions)[()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('rotation_csv', type=Path)
    cmd = parser.parse_args()
    verify(cmd.folder, cmd.rotation_csv)
