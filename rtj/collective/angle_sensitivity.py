"""Post-hoc sensitivity of P4.share_ge3 to angular mixing, not a selection rule.

Reuse the initial angular ensembles and RNG streams of the primary run. Each
trajectory is sampled just after repair, after the registered eight sweeps,
and after 32 sweeps. Only the four example sizes in the review are examined.
"""
import argparse
from pathlib import Path

from .stage1 import HERE, save
import numpy as np
import pandas as pd

from rtj.io.sweeps import ARCHIVES, download
from .angle_model import ATTEMPTS, SWEEPS, _initial, _mix, _relax, _separations
from .geometry import D
from .tracks import records, sample


def _large(r, theta):
    """Count robots with degree >=2 or adjacent to such a robot."""
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    dist = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    diag = np.arange(r.shape[1])
    dist[:, diag, diag] = np.inf
    if (dist < D - 1.e-9).any():
        raise ValueError("Overlap in conditional control")
    contacts = np.round(dist / D, 12) < 1.10
    middle = contacts.sum(axis=-1) >= 2
    return (middle | (contacts & middle[:, None, :]).any(axis=2)).sum(axis=1)


def _paths(radii, seed):
    """Replay the registered starts, retaining the state before Gibbs updates."""
    if SWEEPS != 8:
        raise ValueError("Expected the v1.1 eight-sweep kernel")
    rng = np.random.default_rng(seed)
    r = np.sort(radii, axis=1)
    gap, impossible = _separations(r)
    gap = np.tile(gap, (8, 1, 1))
    r = np.tile(r, (8, 1))
    theta = np.full_like(r, np.nan)
    pending = np.flatnonzero(~np.tile(impossible, 8))
    for _ in range(ATTEMPTS):
        if not len(pending):
            break
        trial, accepted = _initial(gap[pending], rng)
        fix = np.flatnonzero(~accepted)
        if len(fix):
            trial[fix], accepted[fix] = _relax(trial[fix], gap[pending[fix]])
        theta[pending[accepted]] = trial[accepted]
        pending = pending[~accepted]
    success = np.isfinite(theta[:, 0])
    state, width = theta[success], gap[success]
    for sweep in (0, 8, 16, 24, 32):
        if sweep:
            _mix(state, width, rng)
        if sweep in (0, 8, 32):
            counts = np.full(len(theta), np.nan)
            counts[success] = _large(r[success], state)
            yield sweep, counts.reshape(8, -1)


def _estimate(counts, n):
    """Mean and MC standard error, averaging independent starts within frame."""
    m = np.isfinite(counts).sum(axis=0)
    keep = m >= 2
    total = n[keep].sum()
    if not total:
        return np.nan, np.nan
    counts, m = counts[:, keep], m[keep]
    value = np.nansum(counts / m) / total
    se = np.sqrt((np.nanvar(counts, axis=0, ddof=1) / m).sum()) / total
    return value, se


def run(data, out):
    rows = []
    for series in (1, 2, 3):
        for rec in records(data, series):
            n = len(rec[0])
            if n not in (7, 10, 20, 30):
                continue
            pos, valid, *_ = sample(*rec)
            seed = 120000 + 100 * series + n
            radii = np.where(valid, np.linalg.norm(pos, axis=2), np.nan)
            paths = dict(_paths(radii, seed))
            for sweeps, counts in paths.items():
                mean, se = _estimate(counts, valid.sum(axis=1))
                delta, paired_se = _estimate(counts - paths[8], valid.sum(axis=1))
                rows.append(dict(series=series, N=n, seed=seed, sweeps=sweeps,
                                 post_hoc=True, n_frames=len(valid),
                                 frames_kept=int((np.isfinite(counts).sum(0) >= 2).sum()),
                                 null_mean=mean, mc_se=se, difference_vs_8=delta,
                                 paired_mc_se=paired_se))
    out.mkdir(exist_ok=True, parents=True)
    save(pd.DataFrame(rows), out / "angle_sensitivity.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ARCHIVES)
    parser.add_argument("--out", type=Path, default=HERE / "runs/collective/stage1_v11")
    args = parser.parse_args()
    download(args.data)
    run(args.data, args.out)
