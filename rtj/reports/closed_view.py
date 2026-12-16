"""Build an offline comparison of measured and autonomous swarm trajectories."""
import argparse
import base64
import json
from pathlib import Path
import re

import numpy as np


TEMPLATE = Path(__file__).with_suffix(".html")
STEP = 0.2
DIAMETER = 4.87
CONTACT = 1.10 * DIAMETER
MODELS = ("observed", "local", "base", "noisy", "arena_block", "anchored")


def series(p, angle):
    """Compute statistics before display quantisation, including contact at the initial frame."""
    speed = np.linalg.norm(np.diff(p, axis=0), axis=-1).mean(axis=1) / STEP
    spin = np.abs(np.diff(angle, axis=0)).mean(axis=1) / STEP
    count = []
    for start in range(0, len(p), 64):
        part = p[start:start + 64]
        distance = np.linalg.norm(part[:, :, None] - part[:, None, :], axis=3)
        idx = np.arange(p.shape[1])
        distance[:, idx, idx] = np.inf
        count.extend((distance < CONTACT).any(axis=2).sum(axis=1).tolist())
    return dict(speed=[None, *speed.round(4).tolist()], spin=[None, *spin.round(4).tolist()],
                contact=count)


def pack(data, n):
    """Store each frame as interleaved little-endian x, y and heading coordinates."""
    traces = {}
    frames = None
    for model in MODELS:
        prefix = f"n{n}_{model}_"
        if prefix + "pos" not in data and prefix + "angle" not in data:
            continue
        p, angle = data[prefix + "pos"], data[prefix + "angle"]
        if frames is None:
            frames = len(p)
        if frames < 2 or p.shape != (frames, n, 2) or angle.shape != (frames, n):
            raise ValueError(f"Inconsistent frame or robot count for {prefix}")
        if not np.isfinite(p).all() or not np.isfinite(angle).all() or np.max(np.abs(p)) > 32:
            raise ValueError(f"Expect finite positions in cm in a centred 40 cm arena for {prefix}")
        if model == "observed":
            rates = data[f"n{n}_spin"]
            if rates.shape != (n,) or not np.isfinite(rates).all():
                raise ValueError(f"Expected {n} initial spin rates")
            initial_spin = np.sign(rates).astype(int).tolist()
        samples = np.empty((frames, n, 3), dtype="<i2")
        samples[..., :2] = np.rint(p * 1000)
        samples[..., 2] = np.rint(((angle + np.pi) % (2 * np.pi) - np.pi) * 10000)
        traces[model] = dict(series(p, angle), encoded=base64.b64encode(samples.tobytes()).decode())
    if "observed" not in traces or len(traces) < 2:
        raise ValueError(f"N={n} needs measured trajectories and at least one simulation")
    return dict(n=n, frames=frames, direction=initial_spin, traces=traces)


def build(source, destination):
    with np.load(source, allow_pickle=False) as data:
        sizes = sorted({int(m[1]) for key in data.files
                        if (m := re.fullmatch(r"n(\d+)_observed_pos", key))})
        if not sizes:
            raise ValueError("No recorded positions in the input archive")
        payload = dict(step=STEP, diameter=DIAMETER, contact=CONTACT,
                       runs=[pack(data, n) for n in sizes])
    template = TEMPLATE.read_text(encoding="utf-8")
    page = template.replace("/*DATA*/null", json.dumps(payload, allow_nan=False, separators=(",", ":")))
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/closed/traces.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/closed/view.html"))
    options = parser.parse_args()
    build(options.input, options.out)
    print(f"Saved offline comparison in {options.out}")
