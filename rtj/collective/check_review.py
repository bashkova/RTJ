"""Audit the fixed closures by direct least squares on stacked particle arrays.

Use --internal-only before the locked external run. The default checks saved
outputs, including both external field files, without reading any raw tracks.
Only point estimates and the application of the frozen limits are checked.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FOLDS = {'A': 3, 'B': 2, 'C': 1}
SIZES = range(16, 31)
L = 17.565


def _read(file, length=L):
    with np.load(file, allow_pickle=False) as a:
        if not np.array_equal(a['signs'], [-1, 1]):
            raise ValueError(f'Unexpected spin order in {file}')
        n, g, h = a['n_link'], a['dn'], a['ddn']
        r = a['r']
        wall = (length-r < 4.87/4).astype(float)
        dt = np.diff(a['n'], axis=1)/.2 - a['source']
        q = np.mean((dt+a['div'])**2, axis=(1, 2))/np.var(dt, axis=(1, 2))
        if not np.allclose(q, a['k2'], rtol=0, atol=1e-10):
            raise ValueError(f'Inconsistent K2 in {file}')
        return dict(n=n, dn=g, ddn=h, n_other=n[::-1], dn_other=g[::-1],
                    ddn_other=h[::-1], R=r, wall=wall, gap=length-r,
                    z=n*wall, T=a['jphi']*np.array([-1., 1.])[:, None, None],
                    phi=a['phi'], k2=q)


def _coefficients(records, varying):
    # Scaling the rows by 1/sqrt(grid size) gives equal weight per recording.
    stack = []
    for size, data in records:
        g, z, t = data['dn'], data['z'], data['T']
        cols = [g, g*(23-size)/size, z, t] if varying else [g, z, t]
        stack.append(np.column_stack([x.ravel() for x in cols])/np.sqrt(t.size))
    a = np.vstack(stack)
    beta, _, rank, _ = np.linalg.lstsq(a[:, :-1], a[:, -1], rcond=None)
    if rank != len(beta):
        raise ValueError('Rank-deficient regression')
    return beta


def _profile(train, size, gap):
    # Interpolate for equal wall distance in the two geometries.
    predictions = []
    for n, data in train:
        if n == min(size, 30):
            predictions.append([np.interp(gap, data['gap'][::-1], spin.mean(axis=0)[::-1])
                                for spin in data['T']])
    if len(predictions) != 2:
        raise ValueError('Missing training series')
    return np.mean(predictions, axis=0)[:, None, :]


def _predict(eq, data):
    # Evaluate the saved term names instead of looking up feature indices.
    ans = 0.
    for factor, term in zip(eq['coefficients'], eq['terms'], strict=True):
        for name in term.split('*'):
            factor = factor*data[name]
        ans = ans+factor
    return ans


def _mse(train, n, data, varying, constant, equation):
    g, z, t = data['dn'], data['z'], data['T']
    profile = _profile(train, n, data['gap'])
    k, b, w = varying
    preds = dict(zero=0., mean=profile, constant=constant[0]*g+constant[1]*z,
                 inverse=(k+b*(23-n)/n)*g+w*z, epde=_predict(equation['Jphi'], data))
    if n == 40:
        preds['scaled'] = profile*40/30
    return {name: np.mean((t-value)**2) for name, value in preds.items()}


def _index(file, *cols):
    rows = {}
    with file.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[c] for c in cols)
            if key in rows:
                raise ValueError(f'Duplicate {key} in {file}')
            rows[key] = row
    return rows


def _check(errors, label, actual, expected):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.allclose(a, b, atol=1e-6, rtol=0):
        raise ValueError(f'{label} mismatch: reported {a}, recalculated {b}')
    errors[label] = max(errors.get(label, 0.), float(np.abs(a-b).max()))


def _scores(errors, scores, fold, label, mse):
    for model, value in mse.items():
        row = scores.pop((fold, label, model))
        _check(errors, 'rmse', row['rmse'], np.sqrt(value))
        for base in ('zero', 'mean'):
            _check(errors, 'gain_'+base, row['gain_'+base], 100*(1-np.sqrt(value/mse[base])))


def _external(errors, criteria, original, fold, label, data, frozen, limit, mse, eq):
    row = criteria.pop((fold, label))
    k, w = _coefficients([(40, data)], False)
    _check(errors, 'observed', [row['k40_obs'], row['w_obs']], [k, w])
    _check(errors, 'external_rmse', row['rmse'], np.sqrt(mse['inverse']))
    kl, kh = frozen['limits']['k40']
    wl, wh = frozen['limits']['w']
    passed = dict(k_ok=kl <= k <= kh, w_ok=wl <= w <= wh,
                  error_ok=np.sqrt(mse['inverse']) <= limit,
                  k2_ok=np.all((data['k2'] >= 0) & (data['k2'] <= .1)))
    passed['passes'] = all(passed.values())
    for key, result in passed.items():
        if row[key].lower() not in (str(bool(result)).lower(), str(int(result))):
            raise ValueError(f'{fold}/{label} inconsistent {key}')

    radial = _predict(eq['Phi'], data)
    baseline = eq['D_area']*(data['n']/data['R']-data['dn'])
    r = np.array([np.mean((data['phi']-x)**2) for x in (radial, baseline)])
    t = np.array([mse['epde'], mse['zero']])
    for key, pair in [('Phi', r), ('Jphi', t), ('joint', (r+t)/2)]:
        row = original.pop((fold, label, key))
        a, b = np.sqrt(pair)
        _check(errors, 'original_rmse', [row['rmse_epde'], row['rmse_area']], [a, b])
        _check(errors, 'original_gain', row['gain_pct'], 100*(1-a/b))


def audit(out, fields, internal_only=False):
    base = ROOT/'results/collective'
    protocol_bytes = (base/'stage2_review/protocol.json').read_bytes()
    protocol = json.loads(protocol_bytes)
    source = (base/'stage2_v2/equations.json').read_bytes()
    if sha256(source).hexdigest() != protocol['inputs']['equations_sha256']:
        raise ValueError('EPDE equations differ from preregistration')
    epde = json.loads(source)['folds']
    registered = json.loads((out/'frozen.json').read_text())
    if registered['protocol_sha256'] != sha256(protocol_bytes).hexdigest():
        raise ValueError('Mismatch between the frozen fits and protocol')
    frozen = registered['folds']
    scores = _index(out/'held.csv', 'fold', 'recording', 'model')
    records = {(s, n): _read(fields/f'S{s}_N{n}.npz') for s in (1, 2, 3) for n in SIZES}
    external, criteria, original, errors = {}, {}, {}, {}
    if not internal_only:
        folder = out/'external'
        scores.update(_index(folder/'scores.csv', 'fold', 'recording', 'model'))
        criteria = _index(folder/'criteria.csv', 'fold', 'recording')
        original = _index(folder/'original.csv', 'fold', 'recording', 'flux')
        for d in (40, 41):
            external[f'D{d}'] = _read(folder/f'fields/D{d}.npz', (d-4.87)/2)
    for fold, held in FOLDS.items():
        fit, eq = frozen[fold], epde[fold]
        labels = sorted(f'S{s}_N{n}' for s, n in records if s != held)
        if sorted(fit['train']) != labels or fit['held_series'] != held:
            raise ValueError(f'Incorrect training split for {fold}')
        train = [(n, a) for (s, n), a in records.items() if s != held]
        varying = _coefficients(train, True)
        constant = _coefficients(train, False)
        _check(errors, 'inverse', [fit[x] for x in ('k23', 'b', 'w')], varying)
        _check(errors, 'k40', fit['k40'], varying[0]-.425*varying[1])
        _check(errors, 'constant', fit['constant'], constant)
        stages = []
        for n in SIZES:
            _check(errors, 'radius', fit['radius'], records[held, n]['R'])
            profile = _profile(train, n, records[held, n]['gap'])[:, 0]
            _check(errors, 'training_profile', fit['profiles'][str(n)], profile)
            mse = _mse(train, n, records[held, n], varying, constant, eq)
            _scores(errors, scores, fold, f'S{held}_N{n}', mse)
            stages.append(mse)
        pooled = {k: np.mean([s[k] for s in stages]) for k in stages[0]}
        _scores(errors, scores, fold, '16-30', pooled)
        limit = np.sqrt(pooled['inverse'])
        _check(errors, 'rmse_limit', fit['rmse_limit'], limit)
        train_error = np.sqrt(np.mean([_mse(train, n, a, varying, constant, eq)['inverse']
                                       for n, a in train]))
        print(f'{fold} inverse RMSE: train {train_error:.8f}, held S{held} {limit:.8f}')
        for label, data in external.items():
            mse = _mse(train, 40, data, varying, constant, eq)
            _scores(errors, scores, fold, label, mse)
            _external(errors, criteria, original, fold, label, data, fit, limit, mse, eq)
    if scores or criteria or original:
        raise ValueError('Unchecked score or decision rows')
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/collective/stage2_review'))
    parser.add_argument('--fields', type=Path, default=Path('runs/collective/stage2_v2/fields'))
    parser.add_argument('--internal-only', action='store_true')
    args = parser.parse_args()
    for key, error in audit(args.out, args.fields, args.internal_only).items():
        print(f'{key}: {error:.3e}')
