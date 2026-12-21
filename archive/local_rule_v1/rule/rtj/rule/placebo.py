"""Exploratory diagnosis of the time-shift control. Never used to select a law.

Changing the neighbour time changes the putative geometry, while the focal
robot is still moving in its real environment. Record the distance to the
nearest real robot at the focal time. Cut each pseudo-encounter by that
distance and by overlap of the shifted disks. A visit can appear in more
than one cut, so only frame counts, not visit counts, add across subsets.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.rule.checks import COMPONENTS, GROUPS, _bounds, _mean, _write
from rtj.rule.config import (CONTACT, CUTOFF, D, FOLDS, FPS, FREE, MATCH_MIN,
                             PLACEBO_SECONDS, SEEDS, TRAIN, load_track, run_path)
from rtj.rule.encounters import table
from rtj.rule.own import params


def nearest_real(track, rows):
    """Minimum simultaneous separation in diameters. IDs need not be sorted."""
    index = pd.Index(track['robot_ids']).get_indexer(rows.robot)
    if (index < 0).any():
        raise ValueError('Unrecognised focal robot')
    p = track['positions'][rows.frame.to_numpy(dtype=int)]
    focal = (np.arange(len(rows)), index)
    distances = np.linalg.norm(p - p[focal][:, None], axis=2)
    distances[focal] = np.inf
    return distances.min(axis=1) / D


def _stage(run, series, n, lag):
    track = load_track(run, series, n)
    own = params(run, series, n, track['robot_ids'])
    frame = table(track, own, shift=round(lag*FPS))
    use = (frame.r < CONTACT) & (frame.at_wall == 0) & (frame.isolated == 1)
    rows = frame.loc[use].copy()
    rows['nearest_real'] = nearest_real(track, rows)
    return rows


def _strata(frame):
    for distance, subset in [('all', frame), ('matched', frame.loc[frame.r >= MATCH_MIN]),
                             ('overlap', frame.loc[frame.r < MATCH_MIN])]:
        yield distance, 'all', subset
        for radius in (CUTOFF, FREE):
            near = subset.nearest_real < radius
            yield distance, f'lt{radius:g}', subset.loc[near]
            yield distance, f'ge{radius:g}', subset.loc[~near]


def diagnose(frame, lag):
    subsets = {fold: train for fold, (train, test) in FOLDS.items()}
    subsets['pooled'] = tuple(sorted({test for _, test in FOLDS.values()}))
    for fold_idx, (fold, series) in enumerate(subsets.items()):
        for chi in GROUPS:
            part = frame.loc[frame.series.isin(series) & (frame.chi == chi)]
            rng = np.random.default_rng([SEEDS[0], lag, fold_idx, chi + 1])
            for distance, neighbour, subset in _strata(part):
                value, draws, count = _mean(subset, 'encounter_id', rng)
                lo, hi = _bounds(draws)
                for k, component in enumerate(COMPONENTS):
                    yield dict(lag_s=lag, fold=fold, chi=chi, component=component,
                               distance=distance, nearest_real=neighbour, encounters=count,
                               rows=len(subset), value=value[k], lo=lo[k], hi=hi[k],
                               frame_mean=subset['res_' + component].mean())


def run(run):
    folder = Path(run)
    series = sorted({test for _, test in FOLDS.values()})
    rows = []
    for lag in PLACEBO_SECONDS:
        data = pd.concat([_stage(folder, i, n, lag) for i in series for n in TRAIN],
                         ignore_index=True)
        rows.extend(diagnose(data, lag))
    _write(folder / 'placebo.csv', rows)


if __name__ == '__main__':
    run(run_path())
