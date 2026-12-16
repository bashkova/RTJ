"""Bundle the 40-robot wall experiments in one offline HTML file."""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

from rtj.local.drift_transfer import ALPHA, DIAMETER, HORIZON, WALL_BAND

TEMPLATE = Path(__file__).with_suffix(".html")
MODELS = ("observed", "old2", "wall2", "old3", "wall3")
ERROR_MODELS = ("zero", "old2", "wall2", "control2", "old3", "wall3", "control3")
REGIMES = ("all", "away", "free", "pair_only", "wall", "wall_alone", "wall_pair")
METRICS = ("speed_cm_s", "largest_fraction", "components", "crossings_s", "writhe_s", "msd_10s_cm2")
N = 40
FRAMES = 1 + round(50 / HORIZON)
WINDOWS = range(5)


def read_table(path, keys, values):
    """Select the specified numeric fields. Never insert arbitrary CSV text into a script."""
    table = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] not in (MODELS if "window" in keys else ERROR_MODELS):
                continue
            if "regime" in keys and row["regime"] not in REGIMES:
                continue
            key = (int(float(row["diameter"])), *(row[field] for field in keys))
            if key in table:
                raise ValueError(f"Duplicate row {key} in {path}")
            table[key] = {field: float(row[field]) for field in values}
    return table


def encode(block):
    return base64.b64encode(block.tobytes()).decode("ascii")


def pack_trace(archive, key):
    """Draw in millimetre fractions. Compute edges from unrounded coordinates."""
    pos, angle = archive[key + "_pos"], archive[key + "_angle"]
    if pos.shape != (FRAMES, N, 2) or angle.shape != (FRAMES, N):
        raise ValueError(f"Inconsistent robot or frame count for {key}")
    if not (np.isfinite(pos).all() and np.isfinite(angle).all()) or np.max(np.abs(pos)) > 32:
        raise ValueError(f"Check arena coordinates and headings for {key}")
    i, j = np.triu_indices(N, k=1)
    nearby = np.sum((pos[:, i] - pos[:, j])**2, axis=-1) < (ALPHA * DIAMETER)**2
    return dict(pos=encode(np.rint(pos * 1000).astype("<i2")),
                angle=encode(angle.astype("<f4")),
                graph=encode(np.packbits(nearby, axis=1, bitorder="little")))


def pack_arena(archive, diameter, stats, errors):
    scores = {regime: {model: errors[diameter, regime, model] for model in ERROR_MODELS}
              for regime in REGIMES}
    runs = []
    for window in WINDOWS:
        prefix = f"d{diameter}_w{window}_"
        spin = archive[prefix + "spin"]
        if spin.shape != (N,) or not np.isfinite(spin).all():
            raise ValueError(f"Expected {N} initial spin rates for {prefix}")
        traces = {key: pack_trace(archive, prefix + key) for key in MODELS}
        table = {key: stats[diameter, str(window), key] for key in MODELS}
        runs.append(dict(direction=np.sign(spin).astype(int).tolist(), traces=traces, table=table))
    mean = {model: {key: float(np.mean([r["table"][model][key] for r in runs]))
                    for key in METRICS} for model in MODELS}
    return dict(scores=scores, runs=runs, mean=mean)


def build(source, destination):
    stats = read_table(source / "collective.csv", ("window", "model"), METRICS)
    errors = read_table(source / "scores.csv", ("regime", "model"),
                        ("rmse", "radial_rmse", "tangent_rmse"))
    with np.load(source / "traces.npz", allow_pickle=False) as archive:
        arenas = {d: pack_arena(archive, d, stats, errors) for d in (40, 41)}
    payload = dict(disk=DIAMETER, wall=DIAMETER * WALL_BAND, threshold=ALPHA * DIAMETER,
                   robots=N, frames=FRAMES, step=HORIZON, arenas=arenas)
    template = TEMPLATE.read_text(encoding="utf-8")
    page = template.replace("/*DATA*/null", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/wall"))
    parser.add_argument("--out", type=Path, default=Path("runs/wall/RTJ_wall.html"))
    opts = parser.parse_args()
    build(opts.input, opts.out)
    print(f"Saved offline comparison in {opts.out}")
