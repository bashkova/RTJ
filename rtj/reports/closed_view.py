"""Bundle measured trajectories, two deterministic models and the velocity errors offline."""
import argparse
import base64
import csv
import json
from pathlib import Path
import re

import numpy as np

from rtj.local.drift_transfer import ALPHA, DIAMETER, HORIZON as STEP

TEMPLATE = Path(__file__).with_suffix(".html")
CONTACT = ALPHA * DIAMETER


def series(p, angle):
    """Measure proximity before rounding coordinates for the display."""
    speed = np.linalg.norm(np.diff(p, axis=0), axis=-1).mean(axis=1) / STEP
    spin = np.abs(np.diff(angle, axis=0)).mean(axis=1) / STEP
    n = p.shape[1]
    i, j = np.triu_indices(n, k=1)
    count = []
    for start in range(0, len(p), 128):
        part = p[start:start + 128]
        active = np.linalg.norm(part[:, i] - part[:, j], axis=-1) < CONTACT
        times, pairs = np.nonzero(active)
        near = np.zeros((len(part), n), dtype=bool)
        near[times, i[pairs]] = near[times, j[pairs]] = True
        count.extend((near.sum(axis=1) * 100. / n).tolist())
    return dict(speed=[None, *speed.round(7).tolist()], spin=[None, *spin.round(7).tolist()],
                nearby=count)


def pack(data, n):
    """Keep x, y (0.001 cm) and wrapped heading (0.0001 rad) together for each disk."""
    prefix = f"n{n}_"
    spin = data[prefix + "spin"]
    ids = data[prefix + "ids"].tolist() if prefix + "ids" in data else None
    if spin.shape != (n,) or not np.isfinite(spin).all():
        raise ValueError(f"Expected {n} initial spin rates")
    models = ["observed", "local", "base", "reference_local", "reference_base"]
    traces = {}
    frames = len(data[prefix + "observed_pos"])
    for model in models:
        key = prefix + model
        p, angle = data[key + "_pos"], data[key + "_angle"]
        if frames < 2 or p.shape != (frames, n, 2) or angle.shape != (frames, n):
            raise ValueError(f"Inconsistent frame or robot count for {key}")
        if not np.isfinite(p).all() or not np.isfinite(angle).all() or np.max(np.abs(p)) > 32:
            raise ValueError(f"Expect finite positions in cm in a centred 40 cm arena for {key}")
        if np.max(np.abs(np.diff(angle, axis=0))) >= np.pi - .0002:
            raise ValueError(f"Ambiguous direction of rotation between samples in {key}")
        samples = np.empty((frames, n, 3), dtype="<i2")
        samples[..., :2] = np.rint(p * 1000)
        samples[..., 2] = np.rint(((angle + np.pi) % (2 * np.pi) - np.pi) * 10000)
        traces[model] = dict(series(p, angle), encoded=base64.b64encode(samples.tobytes()).decode())
    return dict(n=n, ids=ids, frames=frames, direction=np.sign(spin).astype(int).tolist(),
                traces=traces)


def build(source, destination):
    with np.load(source, allow_pickle=False) as data:
        sizes = sorted({int(m[1]) for key in data.files
                        if (m := re.fullmatch(r"n(\d+)_observed_pos", key))})
        if not sizes:
            raise ValueError("No recorded positions in the input archive")
        if (int(data.get("train_n", 0)), int(data.get("reference_n", 0))) != (2, 3):
            raise ValueError("Rebuild the pair and trio runs with python -m rtj.simulation.transfer")
        fits = {2: "", 3: "reference_"}
        payload = dict(step=STEP, diameter=DIAMETER, contact=CONTACT, fits=fits,
                       runs=[pack(data, n) for n in sizes], scores={})
    table = source.with_name("velocity.csv")
    if table.exists():
        with table.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row["regime"] == "all" and int(row["train_n"]) in fits:
                    key = f"{row['train_n']}_{row['test_n']}"
                    payload["scores"][key] = [float(row[k]) for k in ("local", "base", "zero", "previous")]
    template = TEMPLATE.read_text(encoding="utf-8")
    page = template.replace("/*DATA*/null", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/transfer/traces.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfer/RTJ_swarm.html"))
    options = parser.parse_args()
    build(options.input, options.out)
    print(f"Saved offline comparison in {options.out}")
