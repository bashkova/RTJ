"""Fit a common angular response at N=16 and select the neighbour terms on a second series."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.local.run_spin import load_recording
from rtj.local.spin import make_rows
from rtj.local.spin_transfer import SIZES, write_csv

BASE = ("omega", "mean_spin", "wall_omega", "wall_mean", "wall_sin")
PAIR = ("count_omega", "sum_spin", "proximity_omega", "bearing_sin", "align_sin")
DELAYS = (0, 40, 80, 200)  # ms, integer frame counts at both 25 and 50 Hz


def observations(rec, warmup=2.0):
    """Combine robot rows only after computing the history of each trajectory separately."""
    dt = rec.time[1] - rec.time[0]
    h, history, start = [round(s / dt) for s in (0.2, 2.0, warmup)]
    if not np.allclose([h * dt, history * dt, start * dt], [0.2, 2., warmup]):
        raise ValueError("The sampling interval must resolve all time windows")
    if start < 0 or start + history + h >= len(rec.time):
        raise ValueError("Insufficient frames for warmup, spin history and response")
    rows = [make_rows(rec, rid, window=h) for rid in rec.robot_ids]
    k = rows[0].index
    f = {name: np.column_stack([r.features[name] for r in rows]) for name in
         ("omega", "n", "wall", "wall_sin", "proximity", "bearing_sin", "align_sin")}
    origin = np.flatnonzero(k >= start + history)
    time = k[origin]
    angle = np.unwrap(rec.angles, axis=0)
    mean = (angle[time] - angle[time - history]) / (history * dt)
    omega = f["omega"]
    # One value per focal robot, with no self-edge. Use the same binary contact as make_rows.
    p = rec.positions[k]
    neighbour_spin = np.empty_like(omega)
    for i in range(len(rows)):
        d = np.linalg.norm(p - p[:, i:i + 1], axis=2)
        active = d < 1.1 * 4.87
        active[:, i] = False
        neighbour_spin[:, i] = np.sum(omega * active, axis=1)
    pair, wall = f["n"][origin] > 0, f["wall"][origin] > 0
    fields = dict(omega=omega[origin], mean_spin=mean, wall_omega=wall * omega[origin],
                  wall_mean=wall * mean, wall_sin=f["wall_sin"][origin])
    raw = dict(count_omega=f["n"] * omega, sum_spin=neighbour_spin,
               proximity_omega=f["proximity"] * omega, bearing_sin=f["bearing_sin"],
               align_sin=f["align_sin"])
    for ms in DELAYS:
        lag = round(ms / (1000 * dt))
        if not np.isclose(lag * dt * 1000, ms) or origin[0] - lag < start:
            raise ValueError("The recording cannot resolve the requested delay")
        for key in PAIR:
            fields[f"{key}_{ms}ms"] = raw[key][origin - lag]
    y = np.column_stack([r.target[origin] for r in rows])
    masks = dict(all=np.ones_like(pair), any_pair=pair, pair_only=pair & ~wall,
                 both=pair & wall, no_pair=~pair)
    return fields, y, masks


def fit(source, terms):
    fields, y, _ = source
    X = np.column_stack([fields[key].ravel() for key in terms])
    coef, _, rank, _ = np.linalg.lstsq(X, y.ravel(), rcond=1e-10)
    if rank != len(terms):
        raise ValueError("Rank-deficient shared fit")
    return dict(zip(terms, coef.tolist()))


def error(obs, model):
    fields, y, _ = obs
    return sum(value * fields[key] for key, value in model.items()) - y


def select(source, valid):
    """Use a single common delay per equation. The baseline can win this search."""
    candidates = [BASE]
    for ms in DELAYS:
        for size in (1, 2):
            for subset in combinations(PAIR, size):
                candidates.append(BASE + tuple(f"{name}_{ms}ms" for name in subset))
    ranking = []
    for terms in candidates:
        model = fit(source, terms)
        rmse = float(np.sqrt(np.mean(error(valid, model)**2)))
        ranking.append(dict(terms=list(terms), rmse=rmse))
    best = min(r["rmse"] for r in ranking)
    close = [r for r in ranking if r["rmse"] <= 1.001 * best + 1e-12]
    choice = min(close, key=lambda r: (len(r["terms"]), r["rmse"]))
    # Report the best equation constrained to contain a neighbour term even if the
    # simpler model wins. This distinguishes an observed small effect from a tie by construction.
    forced = min(ranking[1:], key=lambda r: r["rmse"])
    models = dict(base=fit(source, BASE), selected=fit(source, choice["terms"]),
                  forced_pair=fit(source, forced["terms"]))
    return models, ranking


def score_stage(rec, models, warmup=2.0):
    obs = observations(rec, warmup)
    squared = {k: error(obs, model)**2 for k, model in models.items()}
    for regime, mask in obs[2].items():
        n = int(mask.sum())
        rmse = {k: float(np.sqrt(np.mean(v[mask]))) if n else None for k, v in squared.items()}

        def gain(name):
            if n and rmse["base"] > 1e-12:
                return 100 * (1 - rmse[name] / rmse["base"])
            return None

        yield dict(recording=rec.name, robots=len(rec.robot_ids), regime=regime, origins=n,
                   rmse_base=rmse["base"], rmse_selected=rmse["selected"],
                   rmse_forced_pair=rmse["forced_pair"], selected_gain_pct=gain("selected"),
                   forced_pair_gain_pct=gain("forced_pair"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    parser.add_argument("--out", type=Path, default=Path("runs/shared_spin"))
    args = parser.parse_args()
    train, valid = [observations(load_stage(e, 16, args.folder)) for e in (1, 2)]
    models, ranking = select(train, valid)
    scores = []
    for n in SIZES:
        scores.extend(score_stage(load_stage(3, n, args.folder), models))
    other, _ = load_recording("N40_PWM20_D40", test=True)
    scores.extend(score_stage(other, models, warmup=0.0))
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(source_commit=REVISION, train="exp1_N16", validation="exp2_N16",
                  history_s=2, step_s=0.2, delays_ms=DELAYS, coefficients=models, candidates=ranking)
    (args.out / "models.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                          encoding="utf-8")
    write_csv(args.out / "scores.csv", scores)
    print(json.dumps(models, indent=2))


if __name__ == "__main__":
    main()
