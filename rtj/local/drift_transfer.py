"""Fit one local velocity rule at N=16 and apply it unchanged to other swarms."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.local.run_spin import load_recording

HORIZON = 0.2
DIAMETER = 4.87
ALPHA = 1.10
WALL_BAND = 0.25
SIZES = (6, 8, 10, 12, 16, 20, 24, 30)
BASE = ("velocity", "heading", "turn", "wall", "wall_closing")
PAIR = ("outward", "closing")


def closing(velocity, normal):
    """Project an approaching relative velocity onto the direction of separation."""
    speed = np.maximum(0, -np.sum(velocity * normal, axis=-1, keepdims=True))
    return speed * normal


def rows(rec, warmup=2.0, gap=0):
    """Each vector field has axes (origin, robot, component), in the camera frame."""
    dt = rec.time[1] - rec.time[0]
    h = round(HORIZON / dt)
    start = round(warmup / dt)
    if gap not in (0, 1):
        raise ValueError("Expected a gap of zero or one frame")
    if (h < 1 or not np.isclose(h * dt, HORIZON) or start < 0
            or start + 2 * h + gap >= len(rec.time)):
        raise ValueError("Need complete past and future 0.2 s windows after warmup")
    k = np.arange(start + h, len(rec.time) - h - gap)
    p = rec.positions[k]
    velocity = (p - rec.positions[k - h]) / HORIZON
    theta = rec.angles[k]
    heading = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    turn = np.sin(theta - rec.angles[k - h])[..., None] * heading[..., ::-1] * [-1, 1]

    inward = rec.center - p
    radius = np.linalg.norm(inward, axis=-1)
    wall = rec.radius - DIAMETER / 2 - radius < WALL_BAND * DIAMETER
    normal = np.divide(inward, radius[..., None], out=np.zeros_like(inward),
                       where=(wall & (radius > 0))[..., None])

    # Work one focal robot at a time to keep memory linear in swarm size.
    outward = np.zeros_like(p)
    approach = np.zeros_like(p)
    pair = np.zeros_like(wall)
    for i in range(len(rec.robot_ids)):
        offset = p[:, i:i + 1] - p
        r = np.linalg.norm(offset, axis=-1)
        r[:, i] = np.inf
        if np.any(r == 0):
            raise ValueError("Coincident robot centres")
        active = r < ALPHA * DIAMETER
        direction = offset * active[..., None] / r[..., None]
        pair[:, i] = active.any(axis=1)
        outward[:, i] = direction.sum(axis=1)
        approach[:, i] = closing(velocity[:, i:i + 1] - velocity, direction).sum(axis=1)

    fields = dict(velocity=velocity, heading=heading, turn=turn, wall=normal,
                  wall_closing=closing(velocity, normal), outward=outward, closing=approach)
    target = (rec.positions[k + gap + h] - rec.positions[k + gap]) / HORIZON
    masks = dict(all=np.ones_like(pair), any_pair=pair, pair_only=pair & ~wall,
                 both=pair & wall, no_pair=~pair)
    return fields, target, masks


def fit(fields, target, terms):
    """Use one scalar coefficient for both components of each vector field."""
    design = np.column_stack([fields[key].ravel() for key in terms])
    coeff, _, rank, _ = np.linalg.lstsq(design, target.ravel(), rcond=1e-10)
    if rank != len(terms):
        raise ValueError("Rank-deficient training design")
    return dict(zip(terms, coeff.tolist()))


def score(rec, models, warmup=2.0, gap=0):
    fields, target, masks = rows(rec, warmup, gap)
    squared = {}
    for name, coeff in models.items():
        prediction = sum(value * fields[key] for key, value in coeff.items())
        squared[name] = np.sum((prediction - target) ** 2, axis=-1)
    for regime, mask in masks.items():
        count = int(mask.sum())
        errors = {name: float(np.sqrt(np.mean(err[mask]))) if count else None
                  for name, err in squared.items()}
        gain = None
        if count and errors["base"] > 1e-12:
            gain = 100 * (1 - errors["local"] / errors["base"])
        yield dict(recording=rec.name, robots=len(rec.robot_ids), regime=regime,
                   origins=count, rmse_base=errors["base"], rmse_local=errors["local"],
                   gain_pct=gain)


def train(source, gap):
    fields, target, _ = rows(source, gap=gap)
    models = {name: fit(fields, target, terms)
              for name, terms in (("base", BASE), ("local", BASE + PAIR))}
    return dict(gap_frames=gap, training_origins=target.size // 2, coefficients=models)


def run(folder):
    source = load_stage(1, 16, folder)
    meta = dict(source=source.name, source_commit=REVISION, horizon_s=HORIZON,
                sweep_warmup_s=2, diameter_cm=DIAMETER, alpha=ALPHA, wall_band=WALL_BAND,
                **train(source, 0), sensitivity=train(source, 1))
    results = {"scores.csv": [], "scores_gap.csv": []}

    def evaluate(rec, warmup):
        for name, law in [("scores.csv", meta), ("scores_gap.csv", meta["sensitivity"])]:
            results[name].extend(score(rec, law["coefficients"], warmup, law["gap_frames"]))

    for n in SIZES:
        for experiment in (2, 3):
            evaluate(load_stage(experiment, n, folder), meta["sweep_warmup_s"])
    # This separate recording has already dropped 50 s for camera calibration.
    external, calibration = load_recording("N40_PWM20_D40", test=True)
    meta["external_calibration"] = calibration
    evaluate(external, 0)
    return meta, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    parser.add_argument("--out", type=Path, default=Path("runs/drift_transfer"))
    args = parser.parse_args()
    meta, results = run(args.folder)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "models.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    for name, table in results.items():
        with (args.out / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        print(f"Scored {len({s['recording'] for s in table})} recordings in {args.out / name}")


if __name__ == "__main__":
    main()
