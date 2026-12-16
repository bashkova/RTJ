"""Fit separately on pairs and trios, then test larger groups without added noise."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.local import drift_transfer as drift, shared_spin as spin
from rtj.local.spin_transfer import write_csv
from rtj.simulation.closed import D, H, HISTORY, TOL, initialise, simulate
from rtj.simulation.collective import statistics
from rtj.simulation.run_closed import WINDOW, inputs

TRAIN_SIZES = (2, 3)
SIZES = (4, *drift.SIZES, 40)


def pooled(observations, terms):
    """Build the design within each recording first. Never difference across a splice."""
    features = {key: np.concatenate([x[key] for x, _, _ in observations]) for key in terms}
    return features, np.concatenate([y for _, y, _ in observations])


def neighbour_counts(rec, warmup, n_origins):
    """Count neighbours at the same measured frames used by drift.rows."""
    dt = rec.time[1] - rec.time[0]
    start = round(warmup / dt) + round(H / dt)
    points = rec.positions[start:start + n_origins]
    i, j = np.triu_indices(len(rec.robot_ids), k=1)
    degree = np.zeros(points.shape[:2], dtype=int)
    for k in range(0, len(points), 128):
        p = points[k:k + 128]
        near = np.linalg.norm(p[:, i] - p[:, j], axis=-1) < drift.ALPHA * D
        times, edges = np.nonzero(near)
        np.add.at(degree, (k + times, i[edges]), 1)
        np.add.at(degree, (k + times, j[edges]), 1)
    return degree


def spin_margins(x):
    """Weights on current and mean spin and their remaining margin, away from and at the wall."""
    a, b, c, d, _ = x
    return np.array([1 + a, b, -a - b, 1 + a + c, b + d, -a - b - c - d])


def fit_spin(fields, target):
    """Constrain the homogeneous spin update. The heading term remains a separate input."""
    free = spin.fit((fields, target, None), spin.BASE)
    x0 = np.array([free[k] for k in spin.BASE])
    if spin_margins(x0).min() >= 0:
        return free, free
    X = np.column_stack([fields[k].ravel() for k in spin.BASE])
    # Excess mean squared error above the unrestricted least squares minimum.
    gram = X.T @ X / len(X)
    result = minimize(lambda x: (x - x0) @ gram @ (x - x0), np.zeros_like(x0),
                      jac=lambda x: 2 * gram @ (x - x0), method="SLSQP",
                      constraints={"type": "ineq", "fun": spin_margins}, options={"ftol": 1e-14})
    if not result.success or spin_margins(result.x).min() < -1e-9:
        raise RuntimeError(f"Spin fit failed: {result.message}")
    return dict(zip(spin.BASE, result.x.tolist())), free


def fit_size(folder, n):
    if n not in TRAIN_SIZES:
        raise ValueError("Choose pairs or trios for fitting")
    records = [load_stage(series, n, folder) for series in (1, 2, 3)]
    motion = [drift.rows(rec) for rec in records]
    fields, target = pooled(motion, drift.BASE + drift.PAIR)
    angular, change = pooled([spin.observations(rec) for rec in records], spin.BASE)
    turn, free_turn = fit_spin(angular, change)
    laws = dict(local=drift.fit(fields, target, drift.BASE + drift.PAIR),
                base=drift.fit(fields, target, drift.BASE),
                spin=turn)
    support = []
    for rec, (_, y, mask) in zip(records, motion):
        degree = neighbour_counts(rec, 2., len(y))
        if not np.array_equal(degree > 0, mask["any_pair"]):
            raise ValueError(f"Proximity masks disagree for {rec.name}")
        close = degree.max(axis=1) > 0
        episodes = int(close[0]) + int((close[1:] & ~close[:-1]).sum())
        both = degree == 2
        starts = both[0].sum() + (both[1:] & ~both[:-1]).sum()
        support.append(dict(recording=rec.name, train_n=n, frames=len(y), origins=degree.size,
                            nearby_frames=int(close.sum()), proximity_episodes=episodes,
                            one_neighbour=int((degree == 1).sum()), two_neighbours=int(both.sum()),
                            two_neighbour_episodes=int(starts)))
    return laws, support, free_turn


def velocity_errors(rec, models, warmup):
    """Every origin uses measured history. No geometry projection or simulation here."""
    fields, target, masks = drift.rows(rec, warmup)
    pred = {name: sum(value * fields[k] for k, value in models[name].items())
            for name in ("local", "base")}
    pred.update(zero=0., previous=fields["velocity"])
    squared = {k: np.sum((v - target)**2, axis=-1) for k, v in pred.items()}
    degree = neighbour_counts(rec, warmup, len(target))
    masks.update(one=degree == 1, two=degree == 2, three_or_more=degree >= 3)
    for regime in ("all", "any_pair", "no_pair", "one", "two", "three_or_more"):
        mask = masks[regime]
        if mask.any():
            errors = {name: float(np.sqrt(err[mask].mean())) for name, err in squared.items()}
            yield dict(recording=rec.name, regime=regime, origins=int(mask.sum()), **errors)


def pack_run(n, folder, laws):
    rec, start, stride = inputs(n, folder)
    state = initialise(rec, start)
    steps = (len(rec.time) - 1 - start) // stride if n == 40 else WINDOW
    if steps < WINDOW or start + steps * stride >= len(rec.time):
        raise ValueError(f"{rec.name} has less than 50 s of test data")
    interval = slice(start, start + steps * stride + 1, stride)
    pos = rec.positions[interval] - rec.center
    angle = rec.angles[interval]
    prefix = f"n{n}_"
    traces = {prefix + "ids": rec.robot_ids,
              prefix + "spin": (state.angles[-1] - state.angles[0]) / (HISTORY * H)}
    scores, runs = [], []
    for size, model in laws.items():
        scores.extend(dict(train_n=size, test_n=n, **r) for r in
                      velocity_errors(rec, model, 0. if n == 40 else 2.))
    for name in ("observed", "local", "base", "reference_local", "reference_base"):
        fit = TRAIN_SIZES[1] if name.startswith("reference_") else TRAIN_SIZES[0]
        if name == "observed":
            p, a, correction = pos, angle, None
        else:
            path = simulate(state, steps, laws[fit], neighbours=name.endswith("local"))
            p, a = path.pos, path.angle
            correction = float((path.correction[:WINDOW] > TOL).mean())
        traces[prefix + name + "_pos"] = p
        traces[prefix + name + "_angle"] = a
        stats = statistics(p[:WINDOW + 1], a[:WINDOW + 1], H, D, rec.radius)
        runs.append(dict(recording=rec.name, train_n=None if name == "observed" else fit,
                         test_n=n, model=name.removeprefix("reference_"), seconds=WINDOW * H,
                         speed_cm_s=stats["speed_cm_s"], abs_spin_rad_s=stats["abs_spin_rad_s"],
                         nearby_fraction=stats["contact_fraction"], msd_10s_cm2=stats["msd_10s_cm2"],
                         corrected_fraction=correction))
    return traces, scores, runs


def run(folder, out, sizes=SIZES):
    laws, support, unrestricted = {}, [], {}
    for n in TRAIN_SIZES:
        laws[n], records, unrestricted[n] = fit_size(folder, n)
        support.extend(records)
    settings = dict(revision=REVISION, train=[r["recording"] for r in support],
                    training_sizes=TRAIN_SIZES, step_s=H, history_s=H * HISTORY,
                    diameter_cm=D, proximity_cm=drift.ALPHA * D, support=support, laws=laws,
                    unrestricted_spin=unrestricted)
    out.mkdir(exist_ok=True, parents=True)
    (out / "fit.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n",
                                  encoding="utf-8")
    traces, errors, stats = dict(train_n=TRAIN_SIZES[0], reference_n=TRAIN_SIZES[1]), [], []
    for n in sorted(set(sizes)):
        data, rows, results = pack_run(n, folder, laws)
        traces.update(data)
        errors.extend(rows)
        stats.extend(results)
        print(f"N={n} complete", flush=True)
    write_csv(out / "velocity.csv", errors)
    write_csv(out / "simulation.csv", stats)
    np.savez_compressed(out / "traces.npz", **traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    parser.add_argument("--out", type=Path, default=Path("runs/transfer"))
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    options = parser.parse_args()
    run(options.folder, options.out, options.sizes)


if __name__ == "__main__":
    main()
