"""Stage 2. Search each single track separately and calibrate the shared form on free windows."""
from collections import Counter
from contextlib import redirect_stdout
import csv
import json
import os
from pathlib import Path
import random

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from rtj.local.spin import trailing_slopes
from rtj.rule.config import (BOOT, CI, D, EPDE_EPOCHS, EPDE_POP, FPS, FREE, H, LAG,
                             OWN_BLOCK, OWN_MIN, RADIUS, SEEDS, SIZES, TRAIN, WALL,
                             WARMUP, load_track, run_path)

PARAMETERS = ('omega', 'kappa', 'rho', 'heading', 'lateral', 'sigma_v', 'sigma_spin')


def _free_samples(track):
    """Eligible windows at t. An unavailable neighbour at t can mask a close approach."""
    p, phi = track['positions'], track['angles']
    valid = track['valid'].astype(bool)
    if not np.allclose(np.diff(track['time']), 1 / FPS):
        raise ValueError('Expected uniformly sampled group data')
    t = np.arange(WARMUP + LAG, len(p) - LAG)
    clean = sliding_window_view(valid, 2 * LAG + 1, axis=0)[t - LAG].all(axis=-1)
    clean &= valid[t].all(axis=1, keepdims=True)
    for i, rid in enumerate(track['robot_ids']):
        q = p[t, i]
        gap = RADIUS - D/2 - np.linalg.norm(q, axis=-1)
        near = np.sum((p[t] - q[:, None])**2, axis=-1) < (FREE * D)**2
        k = t[clean[:, i] & (gap >= WALL * D) & (near.sum(axis=1) == 1)]
        v = (p[k, i] - p[k-LAG, i]) / H
        y = (p[k+LAG, i] - p[k, i]) / H
        # Mirror angular measurements before pooling different spin directions.
        s = int(track['sign'][i])
        w = trailing_slopes(phi[:, i], 1 / FPS, LAG) * s
        before, after = w[k-LAG+1], w[k+1]
        hx, hy = np.cos(phi[k, i]), np.sin(phi[k, i])
        yield int(rid), s, np.column_stack((k, v, y, before, after, hx, hy, -s*hy, s*hx))


def _calibrate(samples):
    """Shared scalar coefficients for both axes and spin relaxation towards the free rate."""
    w, future = samples[:, 5:7].T
    design = np.column_stack([samples[:, i:i+2].ravel() for i in (1, 7, 9)])
    target = samples[:, 3:5].ravel()
    values, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    dw = future - w
    centered = w - w.mean()
    if rank != 3 or centered @ centered <= 0:
        raise ValueError('Free-motion coefficients are unidentified on a constant track')
    rho, heading, lateral = map(float, values)
    kappa = float(-(centered @ dw) / (centered @ centered))
    if not (-1 < rho < 1 and 0 < kappa < 2):
        raise ValueError('An unconstrained fit would make the free-motion process unstable')
    omega = float(w.mean() + dw.mean() / kappa)
    if omega <= 0:
        raise ValueError('Estimated free spin contradicts the supplied sign')
    ex, ey = (target - design @ values).reshape(-1, 2).T
    residual = dw - kappa * (omega - w)
    sigma_v = float(np.sqrt((np.var(ex) + np.var(ey)) / 2))
    return dict(omega=omega, kappa=kappa, rho=rho, heading=heading, lateral=lateral, sigma_v=sigma_v,
                sigma_spin=float(np.std(residual)))


def _residuals(samples, estimate):
    w, future = samples[:, 5:7].T
    v = (estimate['rho'] * samples[:, 1:3] + estimate['heading'] * samples[:, 7:9]
         + estimate['lateral'] * samples[:, 9:11])
    return np.column_stack((samples[:, 0], samples[:, 3:5] - v,
                            future - w - estimate['kappa'] * (estimate['omega'] - w)))


def _pool(stage, n, rid, sparse):
    """Keep N=2..5 fits within their own recording even in leave-one-stage-out CV."""
    if len(stage[rid][1]) >= OWN_MIN:
        return 'individual', stage[rid][1]
    if n in TRAIN:
        source = 'stage_pool'
        samples = [v for _, v in stage.values()]
    else:
        source = 'small_same_id'
        samples = [group[rid][1] for group in sparse if rid in group]
        if sum(map(len, samples)) < OWN_MIN:
            source = 'small_series_pool'
            samples = [v for group in sparse for _, v in group.values()]
    if sum(map(len, samples)) < OWN_MIN:
        raise ValueError(f'No eligible calibration for ID {rid}, N={n}')
    return source, np.concatenate(samples)


def _residual_check(clusters):
    """Descriptive CI on pooled free-window means, resampling complete stages."""
    rng = np.random.default_rng(SEEDS[0])
    totals = np.array([group.sum(axis=0) for group in clusters])
    counts = np.array(list(map(len, clusters)))
    # Resample stages, keeping all robots and serially correlated frames together.
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=BOOT)
    draws = weights @ totals / (weights @ counts)[:, None]
    lower, upper = np.quantile(draws, [(1-CI)/2, (1+CI)/2], axis=0)
    mean = totals.sum(axis=0) / counts.sum()
    return {key: dict(mean=float(mean[i]), ci=[float(lower[i]), float(upper[i])],
                      includes_zero=bool(lower[i] <= 0 <= upper[i]))
            for i, key in enumerate(('vx', 'vy', 'mirrored_spin'))}


def calibrate(root):
    """Use only the free observations of a stage, with explicit sparse-stage fallbacks."""
    records, clusters = [], []
    for series in (1, 2, 3):
        sparse = []
        for n in SIZES:
            stage = {rid: (sign, samples) for rid, sign, samples
                     in _free_samples(load_track(root, series, n))}
            if n in TRAIN:
                sparse.append(stage)
            calibration = []
            for rid, (sign, free) in stage.items():
                source, observations = _pool(stage, n, rid, sparse)
                estimate = _calibrate(observations)
                residual = _residuals(free, estimate)[:, 1:]
                if len(free):
                    calibration.append(residual)
                means = residual.mean(axis=0) if len(free) else [None] * 3
                estimate['omega'] *= sign
                records.append(dict(series=series, n=n, robot=rid, sign=sign, **estimate,
                                    source=source, n_free=len(free), n_used=len(observations),
                                    residual_vx=means[0], residual_vy=means[1],
                                    residual_spin_mirrored=means[2]))
            if calibration:
                clusters.append(np.concatenate(calibration))
    with (root / 'own_params.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    return dict(sources={k: sum(row['source'] == k for row in records)
                         for k in sorted({row['source'] for row in records})},
                free_origins=sum(row['n_free'] for row in records),
                stages_with_free_windows=len(clusters), free_residuals=_residual_check(clusters))


def params(run, series, n, ids):
    """Read calibrated arrays in the supplied ID order."""
    with (Path(run) / 'own_params.csv').open(encoding='utf-8', newline='') as stream:
        rows = {int(row['robot']): row for row in csv.DictReader(stream)
                if int(row['series']) == series and int(row['n']) == n}
    if set(rows) != set(map(int, ids)) or len(rows) != len(ids):
        raise ValueError(f'Mismatched robot IDs in stage {series}, N={n}')
    return {key: np.array([float(rows[int(rid)][key]) for rid in ids]) for key in PARAMETERS}


def _traces(data):
    """Align the past 0.2 s velocity with the heading and past spin at its right edge."""
    p, phi, t = data['positions'], data['angles'], data['time']
    if 'valid' in data and not np.all(data['valid']):
        raise ValueError('The single track is not continuous after quality filtering')
    dt = np.diff(t).mean()
    lag = round(H / dt)
    if lag < 2 or not np.allclose(np.diff(t), dt) or not np.isclose(lag * dt, H):
        raise ValueError('The single track must resolve the forecast horizon')
    sign = np.sign(phi[-1] - phi[0])
    w = sign * trailing_slopes(phi, dt, lag)[1:]
    v = (p[lag:] - p[:-lag]) / H
    heading = np.column_stack((np.cos(phi[lag:]), np.sin(phi[lag:])))
    lateral = sign * heading[:, ::-1] * [-1, 1]
    turn = sign * v[:, ::-1] * [-1, 1]
    spin = [(w, dict(speed=np.linalg.norm(v, axis=1),
                     along=np.sum(v * heading, axis=1), side=np.sum(v * lateral, axis=1)))]
    # Include the 180 degree rotation so a laboratory-axis intercept cancels.
    # These are four projections of one track, never four independent replicates.
    motion = [(z * v[:, k], dict(heading=z*heading[:, k], lateral=z*lateral[:, k],
                                 turn=z*turn[:, k], rotation=z*turn[:, k]*w))
              for z in (1, -1) for k in (0, 1)]
    return t[lag:], lag, dict(omega=spin, velocity=motion)


def _front(time, traces, name, lag, seed):
    from epde import CacheStoredTokens, EpdeSearch

    random.seed(seed)
    np.random.seed(seed)
    search = EpdeSearch(
        evaluation_form='forward', forward_lag=lag, system_rps_mode='plain',
        instability_metric='chi2_centered', engine='nsga2', use_solver=False,
        default_preprocessor_type='FD', boundary_width='auto',
        population_size=EPDE_POP, neighbors_number=3, training_epochs=EPDE_EPOCHS,
        equation_terms_max_number=4, verbose_params={'show_iter_idx': False})
    _, domain = search.createDomain((time,), ID=0)
    family = CacheStoredTokens(
        token_type='own', token_labels=list(traces[0][1]), token_tensors=None,
        params_ranges={'power': (1, 1)}, params_equality_ranges=None, meaningful=True,
        available_at_origin=True)
    records = []
    for i, (state, tokens) in enumerate(traces):
        _, rec = search.createTrajectory(
            {name: state.copy()}, domain, cache_id=i, cached_token_tensors={family: tokens})
        records.append(rec)
    search.fit(data=records, additional_tokens=[family], max_deriv_order=(1,),
               data_fun_pow=1, equation_factors_max_number={'factors_num': [1], 'probas': [1.]})
    if getattr(search.optimizer.pareto_levels, '_init_collapsed', False):
        raise RuntimeError(f'No EPDE population for {name}, seed {seed}')
    for i in range(len(records)):
        info = search.measurement_summary[i, name]
        if (info['form'] != 'forward' or info['rows'] != len(time) - lag
                or info['forward_lag'] != lag or not np.allclose(info['elapsed_time_range'], H)):
            raise ValueError(f'Incorrect EPDE horizon: {info}')
    results = []
    for solution in search.equations(only_print=False, num=1)[0]:
        eq = next(iter(solution.vals))
        target = eq.structure[eq.target_idx].structure
        if len(target) != 1 or target[0].label != f'd{name}/dx0':
            raise ValueError(f'Unexpected derivative in {eq.text_form}')
        coefficients = {}
        for i, term in enumerate(eq.structure):
            if i == eq.target_idx:
                continue
            weight = float(eq.weights_final[eq.weight_index(i)])
            if weight:
                if len(term.structure) != 1 or not np.array_equal(term.structure[0].params, [1]):
                    raise ValueError('Expected first-power factors')
                coefficients[str(term.structure[0].label)] = weight
        if abs(eq.weights_final[-1]) > 1e-10:
            coefficients['const'] = float(eq.weights_final[-1])
        results.append(dict(epde=coefficients, terms=sorted(coefficients),
                            objectives=np.asarray(solution.obj_fun).tolist()))
    if not results:
        raise ValueError(f'EPDE returned an empty front for {name}, seed {seed}')
    return results


def _evaluate(candidate, traces, name, lag, block):
    """Refit the derivative and reduce loss to one value per time origin."""
    terms = candidate['terms']
    designs, targets = [], []
    for state, fields in traces:
        fields = dict(fields, const=np.ones_like(state), **{name: state})
        designs.append(np.column_stack([fields[key][:-lag] for key in terms]))
        targets.append((state[lag:] - state[:-lag]) / H)
    x, y = np.concatenate(designs), np.concatenate(targets)
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError(f'Unidentified coefficients for {terms}')
    loss = ((x @ coef - y)**2).reshape(len(traces), -1).mean(axis=0)
    chunks = [loss[i:i+block].mean() for i in range(0, len(loss), block)]
    candidate.update(ols=dict(zip(terms, coef.tolist())), mse=float(loss.mean()),
                     se=float(np.std(chunks, ddof=1) / np.sqrt(len(chunks))))


def identify(data):
    time, lag, systems = _traces(data)
    block = round(OWN_BLOCK / FPS * lag / H)
    summary = dict(pwm=int(data['pwm']), unit=str(data['unit']), lag=lag,
                   series=int(data['series']), robot=int(data['robot']),
                   frames=len(data['time']), origins=len(time)-lag,
                   sign=int(np.sign(data['angles'][-1] - data['angles'][0])))
    for name, traces in systems.items():
        fronts, choices = {}, []
        for seed in SEEDS:
            with open(os.devnull, 'w') as stream, redirect_stdout(stream):
                front = _front(time, traces, name, lag, seed)
            for candidate in front:
                _evaluate(candidate, traces, name, lag, block)
            best = min(front, key=lambda row: row['mse'])
            eligible = [r for r in front if r['mse'] <= best['mse'] + best['se']]
            choice = min(eligible, key=lambda r: (len(r['terms']), r['mse'], r['terms']))
            choices.append(choice['terms'])
            fronts[str(seed)] = dict(selected=choice['terms'], front=front)
        summary[name] = dict(stable=all(t == choices[0] for t in choices), by_seed=fronts)
    return summary


def _consensus(singles, name):
    """Only recordings giving the same selected structure on all seeds cast a vote."""
    selections = [tuple(row[name]['by_seed'][str(SEEDS[0])]['selected'])
                  for row in singles if row[name]['stable']]
    counts = Counter(selections)
    if not counts or counts.most_common(1)[0][1] <= len(singles) // 2:
        return None
    return list(counts.most_common(1)[0][0])


def run(run):
    root = Path(run)
    singles = []
    for series in (1, 2, 3):
        with np.load(root / f'single_s{series}.npz', allow_pickle=False) as data:
            singles.append(identify(data))
        print(f'EPDE on single robot, series {series} complete', flush=True)
    forms = {name: _consensus(singles, name) for name in ('omega', 'velocity')}
    result = dict(
        step_s=H, seeds=SEEDS, population=EPDE_POP, epochs=EPDE_EPOCHS,
        frame_block_s=OWN_BLOCK / FPS, terms=forms, singles=singles,
        selection='Shortest support within one block SE of best full-track derivative MSE. '
                  'Require seed agreement in a majority of single recordings.',
        targets='Forward derivatives of signed-normalized spin and each component of velocity. '
                'Motion uses axes x,y and their negatives. MSE is averaged per time origin.',
        units=dict(velocity='cm/s', omega='rad/s', kappa='1', rho='1', heading='cm/s',
                   lateral='cm/s', sigma_v='cm/s', sigma_spin='rad/s'),
        calibration='Group data only. At least %d free origins per robot, else pool the '
                    'same stage for small groups. For larger stages first reuse the same '
                    'ID at N=2..5, otherwise pool small groups in the same series.' % OWN_MIN,
        residual_ci='Percentile bootstrap over stages with free windows, all IDs together. '
                    'Descriptive only. Windows overlap and stages can share IDs.')
    path = root / 'own_form.json'
    if forms != dict(omega=['const', 'omega'], velocity=['heading', 'lateral', 'velocity']):
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        raise ValueError('EPDE did not select the implemented free-motion structure; inspect own_form.json')
    result.update(velocity='v_next = rho*v + heading*h + lateral*s*J(h)',
                  spin='omega_next - omega_past = kappa*(omega - omega_past)',
                  **calibrate(root))
    result['residual_check'] = all(r['includes_zero'] for r in result['free_residuals'].values())
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    run(run_path())
