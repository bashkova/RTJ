"""Pack measured and simulated motion from stage 6 in an offline comparison."""
import base64
import csv
import json
from pathlib import Path

import numpy as np

from rtj.rule.config import (CONTACT, CUTOFF, D, FOLDS, FPS, H, LAG, RADIUS,
                             REPEATS, SHIFT, TEST, TRAIN, run_path)

MODELS = ('observed', 'rule', 'control')
TEMPLATE = Path(__file__).with_suffix('.html')


def _read(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _encode(array):
    return base64.b64encode(array.tobytes()).decode('ascii')


def _tracks(archive, fold, size):
    prefix = f'{fold}_n{size}_'
    ids = archive[prefix + 'ids']
    sign = archive[prefix + 'sign']
    valid = archive[prefix + 'valid']
    frames = archive[prefix + 'frames']
    if (ids.shape != (size,) or len(set(ids)) != size or sign.shape != (size,)
            or not np.isin(sign, (-1, 1)).all() or frames.ndim != 1
            or len(frames) < 2 or not (np.diff(frames) == LAG).all()
            or valid.shape != (len(frames), size)):
        raise ValueError(f'Check sampling, IDs and rotation signs for {prefix}')
    traces = {}
    initial = None
    for model in MODELS:
        p = archive[prefix + model + '_pos']
        angle = archive[prefix + model + '_angle']
        if (p.shape != valid.shape + (2,) or angle.shape != valid.shape
                or not np.isfinite(p).all() or not np.isfinite(angle).all()):
            raise ValueError(f'Invalid trajectory {prefix}{model}')
        states = np.dstack((p, angle))
        if initial is None:
            initial = states[0]
        elif not np.allclose(initial, states[0]):
            raise ValueError(f'Unmatched initial state in {prefix}{model}')
        traces[model] = _encode(states.astype('<f4'))
    return dict(ids=ids.astype(int).tolist(), signs=sign.astype(int).tolist(),
                count=len(frames), first=int(frames[0]), traces=traces,
                valid=_encode(valid.astype(np.uint8)), events=[])


def _mean(values):
    if not values or any(x == '' for x in values):
        return None
    return float(np.mean([float(x) for x in values]))


def _metrics(rows, curves, checks, fold, size):
    def subset(table):
        return [r for r in table if r['fold'] == fold and int(r['n']) == size]

    means, curves = subset(rows), subset(curves)
    table = []
    for check in subset(checks):
        metric, chi = check['component'], int(check['chi'])
        values = []
        for model in MODELS:
            selected = [r for r in means if r['metric'] == metric and int(r['chi']) == chi
                        and r['model'] == model]
            if len(selected) != (1 if model == 'observed' else REPEATS):
                raise ValueError(f'Incomplete summary for {fold}, N={size}, {model}, {metric}')
            if metric == 'msd':
                # Show one point on the curve, but retain the full-curve error for check 7.
                values.append(_mean([r['y'] for r in curves if r['metric'] == metric
                                     and r['model'] == model and float(r['x']) == 10.]))
            else:
                values.append(_mean([r['mean'] for r in selected]))
        errors = [_mean([check[k]]) for k in ('value', 'control', 'spread')]
        table.append(dict(metric=metric, chi=chi, values=values, errors=errors,
                          status=check['passed']))
    if not table:
        raise ValueError(f'Missing check 7 for {fold}, N={size}')
    return table


def _events(csv_path, runs):
    """Attach the closest displayed sample of each clean directed encounter."""
    import pandas as pd

    columns = ('series', 'n', 'frame', 'robot', 'neighbour', 'encounter_id', 'at_wall',
               'isolated', 'chi', 'r', 'res_radial', 'res_tangential', 'res_spin', 'dx', 'dy')
    keep = {}
    with pd.read_csv(csv_path, usecols=list(columns), chunksize=50000) as reader:
        for chunk in reader:
            selected = chunk.loc[chunk.n.isin(TEST) & (chunk.at_wall == 0)
                                 & (chunk.isolated == 1) & (chunk.encounter_id > 0)]
            for row in selected.itertuples(index=False):
                key = (int(row.series), int(row.n))
                data = runs[key]
                frame, remainder = divmod(int(row.frame) - data['first'], LAG)
                if remainder or not 0 <= frame < data['count'] - 1:
                    continue
                i = data['ids'].index(int(row.robot))
                j = data['ids'].index(int(row.neighbour))
                if data['signs'][i] * data['signs'][j] != row.chi:
                    raise ValueError('Encounter and trajectory signs disagree')
                event = (*key, int(row.encounter_id), i)
                if event not in keep or row.r < keep[event]['r']:
                    keep[event] = dict(frame=frame, i=i, j=j, r=float(row.r),
                                       vr=float(row.res_radial), vt=float(row.res_tangential),
                                       dw=float(row.res_spin), dx=float(row.dx), dy=float(row.dy))
    for (series, n, _, _), item in keep.items():
        runs[series, n]['events'].append(item)
    for data in runs.values():
        data['events'].sort(key=lambda e: (e['frame'], e['i'], e['j']))


def run(run: Path):
    run = Path(run)
    means = _read(run / 'simulation.csv')
    curves = _read(run / 'simulation_curves.csv')
    checks = _read(run / 'check7.csv')
    preliminary = run / 'train_preliminary.csv'
    controls = _read(preliminary) if preliminary.is_file() else []
    by_series, folds = {}, {}
    with np.load(run / 'simulation.npz', allow_pickle=False) as archive:
        for fold, (training, test) in FOLDS.items():
            tracks = {}
            for size in TEST:
                data = _tracks(archive, fold, size)
                data['table'] = _metrics(means, curves, checks, fold, size)
                tracks[size] = by_series[test, size] = data
            path = run / fold / 'rule.json'
            rule = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
            shifted = any(r['fold'] == fold and r['check'] == '5'
                          and r['component'] == 'radial' and r['passed'] == 'fail'
                          and r['detail'].startswith('nonzero shifted control')
                          for r in controls)
            folds[fold] = dict(training=training, test=test, tracks=tracks,
                               fitted=rule.get('train_sizes', TRAIN), shifted=shifted)
    if (run / 'encounters.csv').is_file():
        _events(run / 'encounters.csv', by_series)
    payload = dict(folds=folds, sizes=TEST, shift=SHIFT / FPS, diameter=D, radius=RADIUS,
                   contact=CONTACT, cutoff=CUTOFF, step=H, fps=FPS, repeats=REPEATS)
    text = json.dumps(payload, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    html = TEMPLATE.read_text(encoding='utf-8').replace('/*DATA*/null', text)
    target = run / 'RTJ_rule.html'
    target.write_text(html, encoding='utf-8')
    return target


if __name__ == '__main__':
    print(run(run_path()))
