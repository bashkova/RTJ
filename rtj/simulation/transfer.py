"""Fit on three recordings of three robots, then test larger groups without added noise."""
import argparse
import json
from pathlib import Path

import numpy as np

from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.local import drift_transfer as drift, shared_spin as spin
from rtj.local.spin_transfer import write_csv
from rtj.simulation.closed import D, H, HISTORY, TOL, coefficients, initialise, simulate
from rtj.simulation.collective import statistics
from rtj.simulation.run_closed import WINDOW, inputs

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


def triplet_fit(folder):
    records = [load_stage(series, 3, folder) for series in (1, 2, 3)]
    motion = [drift.rows(rec) for rec in records]
    fields, target = pooled(motion, drift.BASE + drift.PAIR)
    angular, change = pooled([spin.observations(rec) for rec in records], spin.BASE)
    laws = dict(local=drift.fit(fields, target, drift.BASE + drift.PAIR),
                base=drift.fit(fields, target, drift.BASE),
                spin=spin.fit((angular, change, None), spin.BASE))
    support = []
    for rec, (_, y, mask) in zip(records, motion):
        degree = neighbour_counts(rec, 2., len(y))
        if not np.array_equal(degree > 0, mask["any_pair"]):
            raise ValueError(f"Proximity masks disagree for {rec.name}")
        both = degree == 2
        starts = both[0].sum() + (both[1:] & ~both[:-1]).sum()
        support.append(dict(recording=rec.name, frames=len(y), origins=degree.size,
                            one_neighbour=int((degree == 1).sum()), two_neighbours=int(both.sum()),
                            two_neighbour_episodes=int(starts)))
    return laws, support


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


def pack_run(n, folder, laws, train_n):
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
        fit = 16 if name.startswith("reference_") else train_n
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
    fit, support = triplet_fit(folder)
    laws = {3: fit, 16: coefficients()}
    settings = dict(revision=REVISION, train=[r["recording"] for r in support],
                    reference="exp1_N16", step_s=H, history_s=H * HISTORY,
                    diameter_cm=D, proximity_cm=drift.ALPHA * D, support=support, laws=laws)
    out.mkdir(exist_ok=True, parents=True)
    (out / "fit.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n",
                                  encoding="utf-8")
    traces, errors, stats = dict(train_n=3, reference_n=16), [], []
    for n in sorted(set(sizes)):
        data, rows, results = pack_run(n, folder, laws, 3)
        traces.update(data)
        errors.extend(rows)
        stats.extend(results)
        print(f"N={n} complete", flush=True)
    write_csv(out / "velocity.csv", errors)
    write_csv(out / "simulation.csv", stats)
    np.savez_compressed(out / "traces.npz", **traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    parser.add_argument("--out", type=Path, default=Path("runs/transfer"))
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    options = parser.parse_args()
    run(options.folder, options.out, options.sizes)
