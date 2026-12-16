"""Stage 6. Paired autonomous runs and check 7 on the held-out series.

Only the initial state, fixed per-robot parameters, pair law and innovations enter
the simulator. Observations after launch are used for scoring on the 0.2 s grid.
"""
import csv
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance

from rtj.rule.config import (CONTACT, CUTOFF, D, FOLDS, FPS, H, LAG, MSD_LAGS,
                             RADIUS, REPEATS, RESERVE, SIM_SEED, TEST, TRAIN, WARMUP, load_track,
                             run_path)
from rtj.simulation.closed import D as DISK_DIAMETER, constrain


UNIT = {'pair_distance': 'cm', 'duration': 's', 'radius': 'cm',
        'msd': 'cm^2', 'omega': 'rad/s'}
QUANTILES = np.arange(1, 100) / 100


@dataclass(frozen=True)
class State:
    pos: np.ndarray
    angle: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    sign: np.ndarray


def initialise(track):
    """First complete, reliable history after the warm-up. Never cross a track gap."""
    if not np.allclose(np.diff(track['time']), 1 / FPS):
        raise ValueError("Unexpected stage sampling rate")
    valid = track['valid']
    for start in range(WARMUP + LAG, len(valid) - LAG):
        if valid[start - LAG:start + 1].all():
            break
    else:
        raise ValueError("No complete initial history for all robots")
    p, theta = track['positions'], track['angles']
    past = (p[start] - p[start - LAG]) / H
    time = (np.arange(LAG) - (LAG - 1) / 2) / FPS
    omega = (time @ theta[start - LAG + 1:start + 1]) / (time @ time)
    state = State(p[start].copy(), theta[start].copy(), past, omega, track['sign'].copy())
    return start, state


def interactions(state, rule, evaluator):
    """Evaluate every active directed pair and undo the mirror convention."""
    pos, vel, s = state.pos, state.velocity, state.sign
    dv, dw = np.zeros_like(vel), np.zeros_like(state.omega)
    distances = pdist(pos)
    near = distances < CUTOFF * D
    if not near.any():
        return dv, dw
    i, j = np.triu_indices(len(pos), 1)
    a, b = i[near], j[near]
    i, j = np.r_[a, b], np.r_[b, a]
    lengths = np.tile(distances[near], 2)
    if np.any(lengths == 0):
        raise ValueError("Coincident robot centres")
    u = (pos[i] - pos[j]) / lengths[:, None]
    t = s[i, None] * u[:, ::-1] * [-1., 1.]
    approach = np.maximum(0., -np.sum((vel[i] - vel[j]) * u, axis=1))
    bearing = np.arctan2(-u[:, 1], -u[:, 0]) - state.angle[i]
    beta = (s[i] * bearing + np.pi) % (2 * np.pi) - np.pi
    radial, lateral, spin = evaluator(rule, lengths / D, approach, beta,
                                      s[i] * s[j], state.omega[i])
    np.add.at(dv, i, radial[:, None] * u + lateral[:, None] * t)
    np.add.at(dw, i, s[i] * spin)
    return dv, dw


def simulate(initial, own, noise, rule=None, evaluator=None):
    """Simultaneous updates with shared geometry and identical noise for both arms."""
    if D != DISK_DIAMETER:
        raise ValueError("Simulation and disk constraint diameters must agree")
    if rule is not None and evaluator is None:
        from rtj.rule.search import apply_rule
        evaluator = apply_rule
    n = len(initial.pos)
    if noise.shape[1:] != (n, 3) or noise.ndim != 3:
        raise ValueError("Expected standard normal innovations of shape (steps, N, 3)")
    pos = np.empty((len(noise) + 1, n, 2))
    angle = np.empty(pos.shape[:2])
    pos[0], angle[0] = initial.pos, initial.angle
    state = initial
    for k, perturbation in enumerate(noise):
        heading = np.column_stack((np.cos(state.angle), np.sin(state.angle)))
        lateral = state.sign[:, None] * heading[:, ::-1] * [-1., 1.]
        velocity = (own['rho'][:, None] * state.velocity
                    + own['heading'][:, None] * heading
                    + own['lateral'][:, None] * lateral
                    + own['sigma_v'][:, None] * perturbation[:, :2])
        omega = (state.omega + own['kappa'] * (own['omega'] - state.omega)
                 + own['sigma_spin'] * perturbation[:, 2])
        if rule is not None:
            dv, dw = interactions(state, rule, evaluator)
            velocity += dv
            omega += dw
        pos[k+1] = constrain(state.pos + H * velocity, RADIUS)
        angle[k+1] = state.angle + H * omega
        if not np.isfinite(angle[k+1]).all():
            raise ValueError("Non-finite orientation in autonomous simulation")
        v = (pos[k+1] - state.pos) / H
        state = State(pos[k+1], angle[k+1], v, omega, initial.sign)
    return pos, angle


def durations(distance, valid):
    """Complete episodes only. Omit both sides of any uncertain observation."""
    contact = ((distance < CONTACT * D) & valid).T
    edges = np.diff(np.pad(contact.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    pair, start = np.nonzero(edges == 1)
    stop = np.nonzero(edges == -1)[1]
    bounded = (start > 0) & (stop < len(valid))
    pair, start, stop = pair[bounded], start[bounded], stop[bounded]
    complete = valid[start - 1, pair] & valid[stop, pair]
    return (stop - start)[complete] * H


def statistics(pos, angle, sign, valid):
    """Compare tracks at equal resolution and with the same missing-sample mask."""
    i, j = np.triu_indices(len(sign), 1)
    d = np.linalg.norm(pos[:, i] - pos[:, j], axis=-1)
    pair_valid = valid[:, i] & valid[:, j]
    omega = np.diff(angle, axis=0)[valid[1:] & valid[:-1]] / H
    result = {
        ('pair_distance', 0): d[pair_valid],
        ('radius', 0): np.linalg.norm(pos[valid], axis=-1),
        ('omega', 0): omega,
    }
    for chi in (-1, 1):
        split = sign[i] * sign[j] == chi
        distances, available = d[:, split], pair_valid[:, split]
        result['pair_distance', chi] = distances[available]
        result['duration', chi] = durations(distances, available)
    curve = []
    for seconds in MSD_LAGS:
        lag = round(seconds / H)
        mask = valid[lag:] & valid[:-lag]
        delta = (pos[lag:] - pos[:-lag])[mask]
        curve.append(np.mean(np.sum(delta**2, axis=-1)) if len(delta) else np.nan)
    result['msd', 0] = np.asarray(curve)
    return result


def discrepancy(metric, a, b):
    """Distances in native units. Missing samples cannot yield a passing check."""
    if not len(a) or not len(b) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan
    if metric == 'msd':
        return float(np.mean(np.abs(a - b)))
    if metric == 'omega':
        return float(abs(a.mean() - b.mean()))
    return float(wasserstein_distance(a, b))


def compare(rule_errors, control_errors, series_errors):
    """Require both strict improvement and agreement within inter-series variation."""
    if not all(len(x) and np.isfinite(x).all()
               for x in (rule_errors, control_errors, series_errors)):
        return 'insufficient'
    return ('pass' if np.mean(rule_errors) < np.mean(control_errors)
            and np.mean(rule_errors) <= np.mean(series_errors) else 'fail')


def _number(value):
    return float(value) if np.isfinite(value) else None


def _curve(metric, n, samples):
    if not all(len(x) and np.isfinite(x).all() for x in samples):
        return []
    if metric == 'omega':
        return [(n, np.mean([x.mean() for x in samples]))]
    if metric == 'msd':
        return zip(MSD_LAGS, np.mean(samples, axis=0))
    return zip(QUANTILES, np.mean([np.quantile(x, QUANTILES) for x in samples], axis=0))


def _reference(track):
    start, state = initialise(track)
    frames = np.arange(start, len(track['time']), LAG)
    valid = track['valid'][frames].copy()
    # Do not let a single invalid frame disappear during downsampling.
    valid[1:] = track['valid'][start+1:frames[-1]+1].reshape(
        len(frames)-1, LAG, -1).all(axis=1)
    pos, angle = track['positions'][frames], track['angles'][frames]
    return state, frames, valid, pos, angle, statistics(pos, angle, state.sign, valid)


def _write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load_rule(run, fold):
    """Reject stale parameters or a law trained on the next test stages."""
    rule = json.loads((run / fold / 'rule.json').read_text(encoding='utf-8'))
    train, test = FOLDS[fold]
    if (rule['fold'] != fold or tuple(rule['train_series']) != train
            or rule['held_out'] != test or not rule['train_sizes']
            or not set(rule['train_sizes']) <= set(TRAIN + RESERVE)
            or rule['horizon_s'] != H or rule['cutoff_diameters'] != CUTOFF):
        raise ValueError(f'Inconsistent split or time and distance scales in fold {fold}')
    return rule


def run(run: Path):
    """Paired rule/control simulations of every held-out N=10,20,30 stage."""
    from rtj.rule.own import params

    rows, curves, checks, traces = [], [], [], {}
    rules = {fold: load_rule(run, fold) for fold in FOLDS}

    for n in TEST:
        tracks = {s: load_track(run, s, n) for _, s in FOLDS.values()}
        references = {s: _reference(track) for s, track in tracks.items()}
        spreads = {}
        for key in next(iter(references.values()))[-1]:
            spreads[key] = [discrepancy(key[0], x[-1][key], y[-1][key])
                            for x, y in combinations(references.values(), 2)]
        for fold, (_, series) in FOLDS.items():
            state, frames, valid, pos, angle, observed = references[series]
            ids = tracks[series]['robot_ids']
            own = params(run, series, n, ids)
            prefix = f'{fold}_n{n}_'
            traces.update({prefix + 'observed_pos': pos, prefix + 'observed_angle': angle,
                           prefix + 'sign': state.sign, prefix + 'ids': ids,
                           prefix + 'valid': valid, prefix + 'frames': frames})
            samples = {'observed': [(-1, None, observed)], 'rule': [], 'control': []}
            for repeat in range(REPEATS):
                seed = int(np.random.SeedSequence([SIM_SEED, series, n, repeat]).generate_state(1)[0])
                noise = np.random.default_rng(seed).standard_normal((len(frames)-1, n, 3))
                for model, law in [('rule', rules[fold]), ('control', None)]:
                    p, a = simulate(state, own, noise, law)
                    values = statistics(p, a, state.sign, valid)
                    samples[model].append((repeat, seed, values))
                    if repeat == 0:
                        traces[prefix + model + '_pos'] = p
                        traces[prefix + model + '_angle'] = a

            for key, target in observed.items():
                metric, chi = key
                index = dict(fold=fold, series=series, n=n, chi=chi, metric=metric)
                errors = {}
                for model, group in samples.items():
                    errors[model] = []
                    for repeat, seed, stats in group:
                        values = stats[key]
                        err = discrepancy(metric, target, values) if model != 'observed' else 0.
                        errors[model].append(err)
                        rows.append(dict(**index, model=model, repeat=repeat, seed=seed,
                                         unit=UNIT[metric], count=len(values),
                                         mean=_number(values.mean()) if len(values) else None,
                                         error=_number(err) if len(values) else None,
                                         start_s=frames[0] / FPS, duration_s=(frames[-1] - frames[0]) / FPS))
                    for x, y in _curve(metric, n, [item[2][key] for item in group]):
                        curves.append(dict(**index, model=model, x=x, y=y))
                passed = compare(errors['rule'], errors['control'], spreads[key])
                checks.append(dict(fold=fold, chi=chi, check=7, component=metric, n=n,
                                   value=_number(np.mean(errors['rule'])), lo=None, hi=None,
                                   passed=passed, detail=UNIT[metric],
                                   control=_number(np.mean(errors['control'])),
                                   spread=_number(np.mean(spreads[key]))))
            print(f'Completed {fold}, series {series}, N={n}', flush=True)
    _write(run / 'simulation.csv', rows)
    _write(run / 'simulation_curves.csv', curves)
    _write(run / 'check7.csv', checks)
    np.savez_compressed(run / 'simulation.npz', **traces)


if __name__ == '__main__':
    run(run_path())
