"""Inputs and position errors for autonomous runs fitted on pairs and trios."""
import numpy as np

from rtj.io.sweeps import load_stage
from rtj.local.run_spin import load_recording
from rtj.simulation.closed import D, H, HISTORY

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


if __name__ == "__main__":
    from rtj.simulation.transfer import main

    main()
