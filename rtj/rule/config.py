"""Fixed protocol for the first 50 Hz experiment. Set before scoring any held-out series."""
import argparse
from pathlib import Path

import numpy as np

D, H, FPS, LAG, WARMUP, RADIUS = 4.87, .20, 50, 10, 100, 20.
WALL, CONTACT, CUTOFF, OBSERVE, FREE = .25, 1.10, 1.50, 2.50, 2.
MAX_STEP, MAX_RADIUS = .50, 18.
SEEDS, BOOT, SHIFT = (42, 43, 44), 1000, 500
TRAIN, RESERVE, TEST = (2, 3, 4, 5), (6, 8), (10, 20, 30)
SIZES = TRAIN + RESERVE + TEST
FOLDS = {'A': ((1, 2), 3), 'B': ((1, 3), 2), 'C': ((2, 3), 1)}
EPDE_RULE_TERMS, RULE_WORKERS = 6, 3
REPEATS, SIM_SEED = 5, 42
OWN_MIN, OWN_BLOCK, EPDE_POP, EPDE_EPOCHS = 100, 50, 12, 5
CI, SLOPE_MIN, SLOPE_MAX, MIN_CLUSTERS, PRIMARY = .95, .8, 1.2, 2, 'radial'
MATCH_MIN = .99
PLACEBO_SECONDS = (10, 15, 20, 25)
BINS = (.95, 1.05, 1.10, 1.15, 1.2, 1.3, 1.4, 1.5, 1.75, 2., 2.5)
MSD_LAGS = (.2, .4, 1., 2., 5., 10., 20., 30., 40., 50.)


def track_path(run, series, n):
    return Path(run) / 'tracks' / f's{series}_n{n}' / 'tracks.npz'


def load_track(run, series, n):
    with np.load(track_path(run, series, n), allow_pickle=False) as arrays:
        return dict(arrays)


def run_path():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True, help='Directory for this experiment')
    run = parser.parse_args().run
    run.mkdir(parents=True, exist_ok=True)
    return run
