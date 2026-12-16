"""Compare the original and directional wall rules fitted on pairs and trios."""
import argparse
import json
from pathlib import Path

import numpy as np

from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.local import drift_transfer as drift
from rtj.local.run_spin import load_recording
from rtj.local.spin_transfer import write_csv
from rtj.simulation.closed import D, H, HISTORY, TOL, initialise, simulate
from rtj.simulation.collective import _contacts, statistics
from rtj.simulation.run_closed import WINDOW
from rtj.simulation.transfer import TRAIN_SIZES, fit_size, pooled
from rtj.simulation.wall import attenuate, estimate_gain

DIAMETERS = (40, 41)
WINDOWS = 5


def predict(fields, move):
    """Evaluate the same translation law as propose() on measured histories."""
    v = sum(value * fields[k] for k, value in move.items() if k != 'outward_gain')
    if 'outward_gain' in move:
        v = attenuate(v, fields['wall'], move['outward_gain'])
    return v


def directional(fields, target, move):
    """Retain the original shared coefficients, substituting a one-sided wall rule."""
    linear = dict(move, wall=0., wall_closing=0.)
    velocity = predict(fields, linear)
    gain = estimate_gain(velocity, target, fields['wall'])
    count = int((np.sum(velocity * fields['wall'], axis=-1) < 0.).sum())
    return dict(linear, outward_gain=gain), count


def train(folder):
    models, counts = {}, []
    for n in TRAIN_SIZES:
        original, _, _ = fit_size(folder, n)
        records = [load_stage(i, n, folder) for i in (1, 2, 3)]
        data = [drift.rows(rec) for rec in records]
        fields, target = pooled(data, drift.BASE + drift.PAIR)
        for label, key in [('wall', 'local'), ('control', 'base')]:
            move, count = directional(fields, target, original[key])
            models[f'{label}{n}'] = dict(local=move, spin=original['spin'], n_outward=count)
        models[f'old{n}'] = dict(local=original['local'], spin=original['spin'])
        for rec, (x, y, masks) in zip(records, data):
            wall = np.any(x['wall'] != 0, axis=-1)
            starts = int(wall[0].sum() + (wall[1:] & ~wall[:-1]).sum())
            counts.append(dict(recording=rec.name, train_n=n, observations=int(wall.size),
                               wall=int(wall.sum()), episodes=starts,
                               wall_pair=int(masks['both'].sum())))
    return models, counts


def neighbourhood(p, velocity):
    """Nearest-neighbour terms and degree on measured positions."""
    degree = np.empty(p.shape[:2], dtype=int)
    outward = np.zeros_like(p)
    closing = np.zeros_like(p)
    time = np.arange(len(p))
    for i in range(p.shape[1]):
        d = p[:, i:i+1] - p
        r = np.linalg.norm(d, axis=-1)
        r[:, i] = np.inf
        degree[:, i] = (r < drift.ALPHA * D).sum(axis=1)
        j = r.argmin(axis=1)
        unit = d[time, j] / r[time, j, None] * (degree[:, i, None] > 0)
        outward[:, i] = unit
        closing[:, i] = drift.closing(velocity[:, i] - velocity[time, j], unit)
    return degree, outward, closing


def regimes(wall, degree):
    """First four masks partition all observations. The others are marginal checks."""
    near = degree > 0
    return dict(free=~wall & ~near, pair_only=~wall & near, wall_alone=wall & ~near,
                wall_pair=wall & near, wall=wall, away=~wall, all=np.ones_like(wall),
                one=degree == 1, multi=degree >= 2, wall_multi=wall & (degree >= 2))


def score(rec, models):
    """One-step velocity errors before the simulation's disk projection."""
    fields, y, _ = drift.rows(rec, 0.)
    h = round(H / (rec.time[1] - rec.time[0]))
    p = rec.positions[h:-h] - rec.center
    r = np.linalg.norm(p, axis=-1)
    normal = np.divide(p, r[..., None], out=np.zeros_like(p), where=r[..., None] > 0)
    degree, nearest, closing = neighbourhood(p, fields['velocity'])
    masks = regimes(np.any(fields['wall'] != 0, axis=-1), degree)
    limit = rec.radius - D/2
    masks['wall_inside'] = masks['wall'] & (r <= limit)
    variants = {name: (fields, m['local']) for name, m in models.items()}
    for n in TRAIN_SIZES:
        move = models[f'wall{n}']['local']
        variants[f'nearest{n}'] = (dict(fields, outward=nearest, closing=closing), move)
        variants[f'no_wall{n}'] = (fields, dict(move, outward_gain=1.))
    variants['zero'] = (fields, dict(velocity=0.))
    variants['previous'] = (fields, dict(velocity=1.))
    for key, (x, move) in variants.items():
        v = predict(x, move)
        delta = v - y
        squared = np.sum(delta**2, axis=-1)
        radial = np.sum(delta * normal, axis=-1)
        tangent = delta[..., 0] * normal[..., 1] - delta[..., 1] * normal[..., 0]
        # Separate sensitivity check. Apply the same circle projection to every forecast.
        proposed = p + H * v
        length = np.linalg.norm(proposed, axis=-1, keepdims=True)
        bounded = proposed * (limit / np.maximum(length, limit))
        projected = np.sum(((bounded - p) / H - y)**2, axis=-1)
        for label, mask in masks.items():
            if not mask.any():
                continue
            yield dict(diameter=round(2*rec.radius), regime=label, model=key,
                       observations=int(mask.sum()), rmse=np.sqrt(squared[mask].mean()),
                       radial_rmse=np.sqrt(np.mean(radial[mask]**2)),
                       tangent_rmse=np.sqrt(np.mean(tangent[mask]**2)),
                       radial_bias=radial[mask].mean(),
                       projected_rmse=np.sqrt(projected[mask].mean()))


def autonomous(rec, models, window):
    """Match the initial conditions for all models, and compare only completed steps."""
    from rtj.simulation.braid import metrics

    h = round(H / (rec.time[1] - rec.time[0]))
    start = (HISTORY + WINDOW * window) * h
    stop = start + WINDOW * h
    if window < 0 or stop >= len(rec.time):
        raise ValueError("A full 50 s window with 2 s of history is required")
    state = initialise(rec, start)
    span = slice(start, stop + 1, h)
    d = round(rec.radius * 2)
    prefix = f'd{d}_w{window}_'
    traces = {prefix + 'spin': (state.angles[-1] - state.angles[0]) / (HISTORY * H)}
    rows = []
    for name in ['observed', *models]:
        if name == 'observed':
            p, a = rec.positions[span] - rec.center, rec.angles[span].copy()
            correction = None
        else:
            sim = simulate(state, WINDOW, models[name])
            p, a = sim.pos, sim.angle
            correction = float(np.mean(sim.correction > TOL))
        traces[prefix + name + '_pos'] = p
        traces[prefix + name + '_angle'] = a
        stats = statistics(p, a, H, D, rec.radius)
        topology = metrics(p, H)
        if abs(topology['largest_fraction'] - stats['largest_component_fraction']) > 1e-10:
            raise RuntimeError("Graph calculations disagree")
        # Change only the diagnostic graph threshold, holding the trajectory fixed.
        topology['largest_105'] = _contacts(p[1:], 1.05 * D)[2]
        topology['largest_115'] = _contacts(p[1:], 1.15 * D)[2]
        swarm_speed = len(state.pos) * stats['speed_cm_s']
        topology['crossings_per_cm'] = topology['crossings_s'] / swarm_speed if swarm_speed else None
        names = ('speed_cm_s', 'abs_spin_rad_s', 'wall_fraction', 'contact_fraction',
                 'mean_degree', 'msd_10s_cm2', 'circulation_cm_s')
        rows.append(dict(diameter=d, window=window, start_s=float(rec.time[start]), model=name,
                         **{k: stats[k] for k in names}, **topology, corrected_fraction=correction))
    return rows, traces


def run(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    models, counts = train(folder)
    settings = dict(revision=REVISION, train_sizes=TRAIN_SIZES, step_s=H, history_s=H*HISTORY,
                    duration_s=H*WINDOW, windows=WINDOWS, diameter_cm=D,
                    wall_width_cm=D*drift.WALL_BAND, proximity_cm=D*drift.ALPHA,
                    support=counts, models=models)
    (out / 'fit.json').write_text(json.dumps(settings, indent=2, allow_nan=False) + '\n',
                                  encoding='utf-8')
    scores, collective, traces = [], [], {}
    for d in DIAMETERS:
        rec, _ = load_recording(f'N40_PWM20_D{d}', test=True)
        scores.extend(score(rec, models))
        for window in range(WINDOWS):
            rows, paths = autonomous(rec, models, window)
            collective.extend(rows)
            traces.update(paths)
            print(f'{d} cm, window {window + 1}/{WINDOWS} complete', flush=True)
    write_csv(out / 'scores.csv', scores)
    write_csv(out / 'collective.csv', collective)
    np.savez_compressed(out / 'traces.npz', **traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ARCHIVES)
    parser.add_argument('--out', type=Path, default=Path('runs/wall'))
    options = parser.parse_args()
    run(options.folder, options.out)


if __name__ == '__main__':
    main()
