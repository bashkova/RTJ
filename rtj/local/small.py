"""Reproduce the N=2 and N=4 angular response tests with a fixed 0.20 s horizon."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from functools import partial
import json
import multiprocessing
from pathlib import Path

import numpy as np

from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.local.spin import PAIR, WALL, _fit, evaluate, fit_laws, make_rows, regimes

WINDOW = 10


def segment(rec, start, stop):
    """Slice the original signal before building slopes, features or contact masks."""
    part = slice(start, stop)
    return replace(rec, name=f"{rec.name}[{start}:{stop}]", time=rec.time[part],
                   positions=rec.positions[part], angles=rec.angles[part])


def cases(data):
    """One equation per source robot. Keep the three validation questions separate."""
    for (experiment, n), rec in sorted(data.items()):
        stop = 4 * len(rec.time) // 5
        for rid in rec.robot_ids.tolist():
            yield f"time_N{n}", rid, segment(rec, 0, stop), segment(rec, stop, len(rec.time))
    for experiment in (1, 2, 3):
        pair, four = data[experiment, 2], data[experiment, 4]
        for rid in np.intersect1d(pair.robot_ids, four.robot_ids).tolist():
            yield "N2_to_N4", rid, pair, four
    for n in (2, 4):
        for a, b in ((1, 2), (1, 3), (2, 3)):
            train, test = data[a, n], data[b, n]
            for rid in np.intersect1d(train.robot_ids, test.robot_ids).tolist():
                yield f"repeat_N{n}", rid, train, test


def coverage(rows, split, window):
    masks = regimes(rows)
    parts = {"fit": rows.index + window < split,
             "validation": rows.index - window + 1 >= split}
    return {period: {name: int((mask & part).sum())
                     for name, mask in masks.items() if name in ("all", "any_pair", "any_wall")}
            for period, part in parts.items()}


def without_group(rows, law, groups):
    """Refit a nested model on the same source, removing products involving these features."""
    excluded = {key for group in groups for key in group}
    terms = [term for term in law["terms"] if excluded.isdisjoint(term.split("*"))]
    coefficients = _fit(rows, slice(None), terms)
    if coefficients is None:
        raise ValueError("Rank-deficient reduced equation")
    return dict(terms=terms, coefficients=coefficients, step=rows.step)


def run_case(protocol, rid, train, test, alpha=1.1, discover=None):
    if (rid not in train.robot_ids or rid not in test.robot_ids or train.name == test.name or
            (np.array_equal(train.positions, test.positions) and
             np.array_equal(train.angles, test.angles))):
        raise ValueError("Expected distinct segments and a common physical robot")
    opts = dict(window=WINDOW, alpha=alpha)
    split = 3 * len(train.time) // 4
    train_rows = make_rows(train, rid, **opts)
    support = coverage(train_rows, split, WINDOW)
    laws = fit_laws(train, rid, **opts)
    if discover is not None:
        laws["epde"] = discover(train, rid, **opts)
        laws["epde_no_pair"] = without_group(train_rows, laws["epde"], PAIR)
        laws["epde_no_wall"] = without_group(train_rows, laws["epde"], WALL)
    # Construct the test rows after the support and coefficients have been frozen.
    rows = make_rows(test, rid, **opts)
    scores = evaluate(rows, laws)
    return dict(protocol=protocol, robot=rid, train=train.name, test=test.name, support=support,
                train_pair_runs=len(train_rows.pair_lengths), test_pair_runs=len(rows.pair_lengths),
                laws=laws, scores=scores)


def gain(run, reference, model, mask="all"):
    """Percent reduction in RMSE. Missing exposure is not evidence of no effect."""
    scores = run["scores"]
    ref = scores[reference][mask]["rmse"]
    if ref is None or ref <= 1e-12:
        return None
    return 100 * (1 - scores[model][mask]["rmse"] / ref)


def summarize(runs):
    out = {}
    for key in dict.fromkeys(r["protocol"] for r in runs):
        group = [r for r in runs if r["protocol"] == key]
        comparisons = [("joint", "self", "full", "all"),
                       ("pair", "wall", "full", "any_pair"),
                       ("wall", "pair", "full", "any_wall")]
        if "epde" in group[0]["laws"]:
            comparisons += [("epde_vs_full", "full", "epde", "all"),
                            ("epde_vs_self", "self", "epde", "all"),
                            ("epde_vs_full_pair", "full", "epde", "any_pair"),
                            ("epde_pair", "epde_no_pair", "epde", "any_pair"),
                            ("epde_wall", "epde_no_wall", "epde", "any_wall")]
        out[key] = {"cases": len(group)}
        for label, base, name, mask in comparisons:
            valid = [r for r in group if r["support"]["fit"][mask] > 0]
            gains = [gain(r, base, name, mask) for r in valid]
            d = np.asarray([v for v in gains if v is not None])
            out[key][label] = dict(n=len(d), improved=int((d > 1e-9).sum()),
                                   tied=int((np.abs(d) <= 1e-9).sum()), worse=int((d < -1e-9).sum()),
                                   median_gain_pct=float(np.median(d)) if len(d) else None,
                                   with_validation_exposure=sum(
                                       r["support"]["validation"][mask] > 0 and
                                       gain(r, base, name, mask) is not None for r in valid))
    return out


def table_row(run):
    result = {k: run[k] for k in ("protocol", "train", "test", "robot", "train_pair_runs", "test_pair_runs")}
    for mask in ("any_pair", "any_wall"):
        for period in ("fit", "validation"):
            result[f"{period}_{mask}"] = run["support"][period][mask]
        result[f"test_{mask}"] = run["scores"]["full"][mask]["n"]
    for mask in ("all", "any_pair", "any_wall"):
        for name, scores in run["scores"].items():
            val = scores[mask]["rmse"]
            result[f"{name}_{mask}"] = "" if val is None else f"{val:.9g}"
    if "epde" in run["laws"]:
        result["epde_seeds_for_selected_terms"] = " ".join(map(str, run["laws"]["epde"]["seeds"]))
    for name in ("full", "epde"):
        if name in run["laws"]:
            coeffs = run["laws"][name]["coefficients"]
            result[name + "_equation"] = "delta_omega = " + " ".join(
                f"{v:+.9g}*{k}" for k, v in coeffs.items())
    return result


def _run(case, alpha, epde):
    if epde:
        from rtj.epde.local_spin import fit_forward
        return run_case(*case, alpha=alpha, discover=fit_forward)
    return run_case(*case, alpha=alpha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    parser.add_argument("--alpha", type=float, default=1.1)
    parser.add_argument("--out", type=Path, default=Path("runs/small"))
    parser.add_argument("--epde", action="store_true", help="Also search with the pinned EPDE version")
    parser.add_argument("--workers", type=int, default=1, help="Independent worker processes")
    opts = parser.parse_args()
    if opts.workers < 1:
        parser.error("--workers must be positive")
    recordings = {(e, n): load_stage(e, n, opts.folder) for e in (1, 2, 3) for n in (2, 4)}
    jobs = list(cases(recordings))
    run = partial(_run, alpha=opts.alpha, epde=opts.epde)
    runs = []
    with ProcessPoolExecutor(max_workers=opts.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, record in enumerate(pool.map(run, jobs), 1):
            runs.append(record)
            print(f"{i}/{len(jobs)} {record['protocol']} ID {record['robot']}", flush=True)
    result = dict(source_commit=REVISION, window=WINDOW, alpha=opts.alpha,
                  summary=summarize(runs), runs=runs)
    if opts.epde:
        from rtj.epde.local_spin import EPOCHS, INSTABILITY, POPULATION, SEEDS
        result["search"] = dict(seeds=SEEDS, population=POPULATION, epochs=EPOCHS,
                                instability_metric=INSTABILITY, epde_revision=REVISION)
    opts.out.mkdir(exist_ok=True, parents=True)
    for filename, payload in (("summary", {k: v for k, v in result.items() if k != "runs"}),
                              ("scores", result)):
        (opts.out / f"{filename}.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    table = [table_row(run) for run in runs]
    with (opts.out / "scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
