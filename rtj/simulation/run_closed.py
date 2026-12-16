"""Audit the shared rules without replaying measured headings, positions or contacts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from rtj.io.sweeps import ARCHIVES, REVISION, load_stage
from rtj.local.drift_transfer import SIZES
from rtj.local.run_spin import load_recording
from rtj.local.spin_transfer import write_csv
from rtj.simulation.closed import (D, H, HISTORY, TOL, Trajectory, coefficients, draw_blocks, initialise,
                                   simulate, training_residuals)
from rtj.simulation.collective import radial_tv, statistics

SEEDS = tuple(range(42, 50))
WINDOW = round(50 / H)
HORIZONS = (0.2, 1, 2, 5, 10, 20, 50)


def inputs(n, folder):
    if n == 40:
        rec, _ = load_recording("N40_PWM20_D40", test=True)
        warmup = 0  # load_recording has already excluded the 50 s calibration
    else:
        rec = load_stage(3, n, folder)
        warmup = 2
    dt = rec.time[1] - rec.time[0]
    h = round(H / dt)
    start = round(warmup / dt) + HISTORY * h
    return rec, start, h


def comparison(observed, path, start, stop, radius):
    segment = slice(start, stop + 1)
    actual = statistics(observed.pos[segment], observed.angle[segment], H, D, radius)
    if path is observed:
        values = actual.copy()
        correction = None
    else:
        values = statistics(path.pos[segment], path.angle[segment], H, D, radius)
        correction = path.correction[start:stop]
    values["radial_tv"] = radial_tv(actual, values)
    values["corrected_fraction"] = float(np.mean(correction > TOL)) if correction is not None else None
    values["mean_correction_cm"] = float(correction.mean()) if correction is not None else None
    values["max_correction_cm"] = float(correction.max()) if correction is not None else None
    hist = values.pop("radial_hist")
    values.update({f"radial_bin_{i}": v for i, v in enumerate(hist)})
    return values


def forecast_errors(observed, path):
    """No ID matching after launch. A stationary control leaves every centre where it started."""
    pred = path.pos if path is not None else observed.pos[:1]
    error = np.sqrt(np.mean(np.sum((pred[:WINDOW+1] - observed.pos[:WINDOW+1])**2, axis=-1), axis=-1))
    crossing = np.flatnonzero(error[:WINDOW+1] >= D)
    result = {"first_diameter_s": round(float(crossing[0] * H), 1) if crossing.size else None}
    for sec in HORIZONS:
        idx = round(sec / H)
        result[f"rmse_{sec}s_cm"] = float(error[idx])
    return result


def scenarios(initial, steps, laws, pool, seeds):
    yield "local", None, simulate(initial, steps, laws)
    yield "base", None, simulate(initial, steps, laws, neighbours=False)
    yield "fixed", None, simulate(initial, steps, laws, fixed_spin=True)
    iid = pool["body"].reshape(-1, 3)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        noise = iid[rng.integers(len(iid), size=(steps, len(initial.pos)))]
        # Reuse the same draws in the body frame for both translation models.
        yield "noisy", seed, simulate(initial, steps, laws, innovations=noise)
        yield "noisy_base", seed, simulate(initial, steps, laws, neighbours=False, innovations=noise)
        # Preserve the 50 s block experiment when extending the two arena variants.
        for name, frame, length in (("body_block", "body", HISTORY), ("arena_iid", "arena", 1),
                                    ("arena_block", "arena", HISTORY)):
            noise = draw_blocks(pool[frame], WINDOW, len(initial.pos), seed, length,
                                rotate=frame == "arena")
            if name == "arena_block" and steps > WINDOW:
                extra = draw_blocks(pool[frame], steps - WINDOW, len(initial.pos),
                                    [seed, WINDOW], length, rotate=True)
                noise = np.concatenate((noise, extra))
            yield name, seed, simulate(initial, len(noise), laws, innovations=noise,
                                       body_frame=frame == "body")
            if name == "arena_block":
                yield "anchored", seed, simulate(initial, len(noise), laws, innovations=noise,
                                                  body_frame=False, anchored=True)


def evaluate_size(n, folder, laws, pool, seeds):
    rec, start, h = inputs(n, folder)
    initial = initialise(rec, start)
    steps = (len(rec.time) - 1 - start) // h if n == 40 else WINDOW
    if start + h * steps >= len(rec.time) or steps < WINDOW:
        raise ValueError(f"{rec.name} is too short for a 50-second test")
    measured = slice(start, start + steps * h + 1, h)
    observed = Trajectory(rec.positions[measured] - rec.center, rec.angles[measured],
                          np.zeros((steps, n)))
    windows = [("first50", 0, WINDOW)]
    if steps > WINDOW:
        windows.extend([("full", 0, steps), ("last50", steps - WINDOW, steps)])
    summaries, errors = [], []
    traces = {f"n{n}_spin": (initial.angles[-1] - initial.angles[0]) / (HISTORY * H)}
    info = dict(recording=rec.name, robots=n)
    errors.append(dict(**info, model="stationary", seed=None, **forecast_errors(observed, None)))

    def record(model, seed, path):
        keys = dict(**info, model=model, seed=seed)
        if model != "observed":
            errors.append(dict(**keys, **forecast_errors(observed, path)))
        for label, lo, hi in windows:
            if hi >= len(path.pos):
                continue
            metrics = comparison(observed, path, lo, hi, rec.radius)
            metrics["opposite_spin_fraction"] = float(np.mean(
                (path.angle[hi] - path.angle[lo]) * traces[f"n{n}_spin"] < 0))
            summaries.append(dict(**keys, window=label, start_s=round(lo*H, 1),
                                  end_s=round(hi*H, 1), **metrics))
        if model in ("observed", "base", "local") or (
                model in ("noisy", "arena_block", "anchored") and seed == seeds[0]):
            traces[f"n{n}_{model}_pos"] = path.pos
            traces[f"n{n}_{model}_angle"] = path.angle

    record("observed", None, observed)
    for model, seed, path in scenarios(initial, steps, laws, pool, seeds):
        record(model, seed, path)
    return summaries, errors, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVES)
    parser.add_argument("--out", type=Path, default=Path("runs/closed"))
    parser.add_argument("--sizes", nargs="+", type=int, choices=(*SIZES, 40), default=(*SIZES, 40))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    laws = coefficients()
    pool = training_residuals(load_stage(1, 16, args.folder), laws)
    evaluate = partial(evaluate_size, folder=args.folder, laws=laws, pool=pool, seeds=SEEDS)
    summaries, errors, traces = [], [], {}
    # Start the longest simulation first, then sort the results by size.
    sizes = sorted(set(args.sizes), reverse=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for n, result in zip(sizes, workers.map(evaluate, sizes)):
            rows, horizons, paths = result
            summaries.extend(rows)
            errors.extend(horizons)
            traces.update(paths)
            print(f"N={n} complete", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "statistics.csv", sorted(summaries, key=lambda x: x["robots"]))
    write_csv(args.out / "positions.csv", sorted(errors, key=lambda x: x["robots"]))
    config = dict(training_stage="exp1_N16", sweep_revision=REVISION, seeds=SEEDS,
                  horizon_s=H, history_s=HISTORY*H, diameter_cm=D, projection_tol_cm=TOL,
                  noise_rows=pool["body"].size // 3, block_steps=HISTORY,
                  noise_std=pool["body"].std(axis=(0, 1)).tolist(), laws=laws)
    (args.out / "settings.json").write_text(json.dumps(config, allow_nan=False, indent=2) + "\n",
                                            encoding="utf-8")
    np.savez_compressed(args.out / "traces.npz", **traces)


if __name__ == "__main__":
    main()
