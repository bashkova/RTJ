"""Fit angular response laws in experiment 2 and evaluate frozen coefficients in other sweeps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
import multiprocessing
from pathlib import Path

import numpy as np

from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.local.small import WINDOW, coverage, gain, segment, table_row, without_group
from rtj.local.spin import PAIR, WALL, evaluate, fit_laws, make_rows

SIZES = (6, 8, 10, 12, 16, 20, 24, 30)
WARMUP = 100  # omit the first 2 s before computing any slopes
COMPARISONS = {
    "baseline_pair": ("wall", "full", "any_pair"),
    "baseline_pair_only": ("wall", "full", "pair_only"),
    "baseline_wall": ("pair", "full", "any_wall"),
    "epde_pair": ("epde_no_pair", "epde", "any_pair"),
    "epde_pair_only": ("epde_no_pair", "epde", "pair_only"),
    "epde_wall": ("epde_no_wall", "epde", "any_wall"),
    "epde_vs_full": ("full", "epde", "all"),
}


def stage(experiment, n, folder):
    rec = load_stage(experiment, n, folder)
    return segment(rec, WARMUP, len(rec.time))


def fit_robot(rid, train, epde=False, alpha=1.1):
    """Fit once per source robot, even when testing more than one target recording."""
    args = dict(window=WINDOW, alpha=alpha)
    rows = make_rows(train, rid, **args)
    laws = fit_laws(train, rid, **args)
    if epde:
        from rtj.epde.local_spin import fit_forward
        law = fit_forward(train, rid, **args)
        laws["epde"] = law
        laws["epde_no_pair"] = without_group(rows, law, PAIR)
        laws["epde_no_wall"] = without_group(rows, law, WALL)
    return dict(train=train.name, robot=rid, train_n=len(train.robot_ids), alpha=alpha,
                train_pair_runs=len(rows.pair_lengths),
                support=coverage(rows, 3 * len(train.time) // 4, WINDOW), laws=laws)


def score_robot(fit, test, protocol):
    if fit["train"] == test.name:
        raise ValueError("Select another recording")
    rows = make_rows(test, fit["robot"], window=WINDOW, alpha=fit["alpha"])
    scores = evaluate(rows, fit["laws"])
    run = dict(**fit, protocol=protocol, test=test.name, scores=scores,
               test_pair_runs=len(rows.pair_lengths))
    record = dict(train_n=fit["train_n"], test_n=len(test.robot_ids), **table_row(run))
    for label, (base, model, subset) in COMPARISONS.items():
        if model not in scores:
            continue
        required = "any_pair" if subset == "pair_only" else subset
        exposed = fit["support"]["fit"][required] > 0
        record[label + "_pct"] = gain(run, base, model, subset) if exposed else None
    record["test_pair_only"] = scores["full"]["pair_only"]["n"]
    return record


def summarize(records):
    """Count cases with observed training and test exposure once per robot and stage."""
    groups = {}
    for row in records:
        key = row["protocol"], row["train_n"], row["test_n"]
        groups.setdefault(key, []).append(row)
    for (protocol, source, target), rows in groups.items():
        for label in COMPARISONS:
            values = [r[label + "_pct"] for r in rows if r.get(label + "_pct") is not None]
            if not values:
                continue
            d = np.asarray(values)
            yield dict(protocol=protocol, train_n=source, test_n=target, comparison=label,
                       matched=len(rows), scored=len(d), improved=int((d > 1e-9).sum()),
                       tied=int((np.abs(d) <= 1e-9).sum()), worse=int((d < -1e-9).sum()),
                       median_gain_pct=float(np.median(d)))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    parser.add_argument("--out", type=Path, default=Path("runs/spin_transfer"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epde", action="store_true")
    parser.add_argument("--alpha", type=float, default=1.1)
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    records, fits = [], []
    target30 = stage(3, 30, args.folder)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for n in sorted(set(args.sizes)):
            source = stage(2, n, args.folder)
            fit = partial(fit_robot, train=source, epde=args.epde, alpha=args.alpha)
            models = list(pool.map(fit, source.robot_ids.tolist()))
            fits.extend(models)
            targets = ([("repeat", stage(3, n, args.folder)), ("growth", target30)] if n < 30
                       else [("repeat", target30), ("replication", stage(1, 30, args.folder))])
            for protocol, test in targets:
                common = [f for f in models if f["robot"] in test.robot_ids]
                records.extend(score_robot(f, test, protocol) for f in common)
                print(f"N={n} {protocol}, matched {len(common)} of {n}", flush=True)

    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "scores.csv", records)
    write_csv(args.out / "summary.csv", list(summarize(records)))
    for fit in fits:
        if "epde" in fit["laws"]:
            law = fit["laws"]["epde"]
            law["candidate_count"] = len(law.pop("candidates"))
    export = dict(revision=REVISION, warmup=WARMUP, window=WINDOW, fits=fits)
    if args.epde:
        from rtj.epde.local_spin import EPOCHS, INSTABILITY, POPULATION, SEEDS
        export["search"] = dict(seeds=SEEDS, population=POPULATION, epochs=EPOCHS,
                                instability_metric=INSTABILITY)
    (args.out / "laws.json").write_text(json.dumps(export, allow_nan=False, indent=2) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
