"""Fit on one RTJ recording and score the same robot IDs on a different run."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np

from rtj.local.spin import Recording, make_rows, fit_laws, evaluate
from rtj.io.swarm import arena_envelope, load_swarm, swarm_files, swarm_meta


def load_recording(source, test=False, diameter=4.87):
    """RTJ tags use a position-only camera calibration. NPZ inputs are already in cm."""
    if Path(source).suffix == ".npz":
        with np.load(source, allow_pickle=False) as data:
            rec = Recording(data["time"], data["positions"], data["angles"], data["robot_ids"],
                            data["center"], float(data["radius"]), str(data["recording_id"].item()))
        return rec, {"source": str(source), "units": "cm", "radius_cm": rec.radius}

    paths = {swarm_meta(p)["tag"]: p for p in swarm_files()}
    if source not in paths:
        raise ValueError(f"Unknown tag {source}. Available RTJ recordings: {sorted(paths)}")
    path = paths[source]
    meta = swarm_meta(path)
    time, x, y, angle, ids = load_swarm(path)
    radius = meta["arena_cm"] / 2
    # Fit the envelope of robot centres, not the physical wall. Never use later frames.
    stop = int(np.searchsorted(time, 50.0))
    if stop >= len(time) * 0.75 or radius <= diameter / 2:
        raise ValueError("Check calibration duration and arena size")
    cx, cy, r_env = arena_envelope(x[:stop], y[:stop])
    scale = r_env / (radius - diameter / 2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot calibrate this recording")
    part = slice(stop if test else 0, None)
    pos = (np.stack((x[part], y[part]), axis=-1) - [cx, cy]) / scale
    rec = Recording(time[part], pos, angle[part], ids, (0., 0.), radius, source)
    info = dict(source=source, radius_cm=radius, px_per_cm=float(scale), pwm=meta["pwm"],
                center_px=[float(cx), float(cy)], calibration_frames=stop,
                first_used_s=float(rec.time[0]))
    return rec, info


def experiment(train, test, ids, **options):
    if (train.name == test.name or
            (np.array_equal(train.positions, test.positions) and
             np.array_equal(train.angles, test.angles))):
        raise ValueError("Use two different recordings")
    runs = {}
    for robot_id in ids:
        laws = fit_laws(train, robot_id, **options)
        rows = make_rows(test, robot_id, **options)
        scores = evaluate(rows, laws)
        missing = [k for k in ("pair", "wall") if not laws["full"]["train_" + k]]
        runs[str(robot_id)] = dict(laws=laws, test=scores, absent_in_fit_prefix=missing,
                                   pair_run_histogram=dict(Counter(rows.pair_lengths.tolist())))
    return runs


def contact_summary(runs):
    """Directed pair runs, as distinct from occupancy by *any* neighbour."""
    hist = Counter()
    total = pair = free = wall = both = 0
    for run in runs.values():
        hist.update({int(k): v for k, v in run["pair_run_histogram"].items()})
        metrics = run["test"]["full"]
        total += metrics["all"]["n"]
        pair += metrics["any_pair"]["n"]
        free += metrics["free"]["n"]
        wall += metrics["any_wall"]["n"]
        both += metrics["both"]["n"]
    lengths = list(hist.elements())
    return dict(pair_runs=len(lengths), median_frames=float(np.median(lengths)) if lengths else None,
                fraction_at_most_15=float(np.mean(np.asarray(lengths) <= 15)) if lengths else None,
                any_pair_fraction=pair / total, free_fraction=free / total,
                pair_given_wall=both / wall if wall else None)


def summary(runs):
    """One equally weighted comparison per ID. Skip unobserved, untestable effects."""
    out = {}
    for label, baseline, stratum, needed in [
            ("joint", "self", "all", None), ("pair", "wall", "any_pair", "pair"),
            ("wall", "pair", "any_wall", "wall")]:
        differences = []
        for run in runs.values():
            if needed in run["absent_in_fit_prefix"]:
                continue
            scores = run["test"]
            ref = scores[baseline][stratum]["rmse"]
            if ref is None or ref < 1e-12:
                continue
            differences.append(100 * (1 - scores["full"][stratum]["rmse"] / ref))
        d = np.asarray(differences)
        out[label] = dict(baseline=baseline, subset=stratum, n=len(d),
                          median_gain_pct=float(np.median(d)) if len(d) else None,
                          improved=int((d > 1e-9).sum()), worse=int((d < -1e-9).sum()),
                          tied=int((np.abs(d) <= 1e-9).sum()))
    return out


def table_row(robot_id, run):
    """Short audit table. The JSON report also includes coefficients of the controls."""
    law = run["laws"]["full"]
    scores = run["test"]
    row = dict(robot_id=robot_id, train_pair=law["train_pair"], train_wall=law["train_wall"])
    for regime in ("free", "pair_only", "wall_only", "both"):
        row["n_" + regime] = scores["full"][regime]["n"]
    for subset, baseline in [("all", "self"), ("any_pair", "wall"), ("any_wall", "pair")]:
        for model in (baseline, "full"):
            val = scores[model][subset]["rmse"]
            row[f"rmse_{subset}_{model}"] = "" if val is None else f"{val:.9g}"
    row["delta_omega"] = "domega = " + " ".join(f"{v:+.9g}*{k}" for k, v in law["coefficients"].items())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="RTJ tag or calibrated .npz")
    parser.add_argument("--test", required=True, help="Independent RTJ tag or .npz")
    parser.add_argument("--robot", required=True, help="Single robot ID or 'all' for separate fits")
    parser.add_argument("--window", type=int, default=5, help="Frames per slope")
    parser.add_argument("--diameter", type=float, default=4.87, help="Robot diameter in cm")
    parser.add_argument("--alpha", type=float, default=1.1)
    parser.add_argument("--wall-band", type=float, default=0.25, help="In robot diameters")
    parser.add_argument("--out", type=Path, help="Save full results, including the four fitted laws")
    parser.add_argument("--table", type=Path, help="Save a compact per-robot CSV")
    args = parser.parse_args()
    settings = dict(window=args.window, diameter=args.diameter, alpha=args.alpha,
                    wall_band=args.wall_band)
    train, train_info = load_recording(args.train, diameter=args.diameter)
    test, test_info = load_recording(args.test, test=True, diameter=args.diameter)
    common = np.intersect1d(train.robot_ids, test.robot_ids).tolist()
    ids = common if args.robot == "all" else [int(args.robot)]
    if not ids or not set(ids).issubset(common):
        parser.error(f"Choose an ID present in both recordings: {common}")
    runs = experiment(train, test, ids, **settings)
    result = dict(train=train_info, test=test_info, settings=settings, summary=summary(runs),
                  contacts=contact_summary(runs),
                  train_only_ids=np.setdiff1d(train.robot_ids, test.robot_ids).tolist(),
                  test_only_ids=np.setdiff1d(test.robot_ids, train.robot_ids).tolist(), robots=runs)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.table:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        with args.table.open("w", newline="", encoding="utf-8") as file:
            table = [table_row(key, run) for key, run in runs.items()]
            writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    print(f"{train.name} -> {test.name}, {len(runs)} individual fits")
    if len(runs) == 1:
        run = runs[str(ids[0])]
        law = run["laws"]["full"]
        print(f"ID {ids[0]}, step {law['step']:.4g} s, delta omega [rad/s] =",
              " ".join(f"{v:+.6g}*{k}" for k, v in law["coefficients"].items()))
        print("Absent in selection training block:", run["absent_in_fit_prefix"])
        for name, scores in run["test"].items():
            print(f"{name:6s} RMSE [rad/s]:", " ".join(
                f"{k}={v['rmse']:.5g} (n={v['n']})" for k, v in scores.items() if v["n"]))
    print(json.dumps(result["contacts"], indent=2, allow_nan=False))
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
