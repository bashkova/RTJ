"""Growth recordings and individual M0 inputs for the retrospective inventory.

One profile per (series, marker). Only free segments at N <= 10 contribute
to a model. Larger stages contribute to tracking and the descriptive ID
audit, never to the fitted coefficients or the decision to fit a profile.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from rtj.collective import agent_data, tracks
from rtj.collective.agent_motion import BLOCK, DT, MIN_ANCHORS
from rtj.collective.geometry import D
from rtj.contact.own10 import _profile

FPS = 50
STRIDE = round(FPS * DT)
TRAIN_MAX = 10
AUDIT_RATIO = 1.25
AUDIT_MIN = 10


@dataclass
class GrowthStage(agent_data.Stage):
    """Native camera frames are retained for timing and visibility audits.

    Camera coordinates are reflected once. Angular increments require
    circular differences. Invalid angles and positions in the native arrays
    have not been filled. Grid index k is native frame k * STRIDE.
    """

    native_pos: np.ndarray = field(default=None, repr=False)
    native_angle: np.ndarray = field(default=None, repr=False)
    native_valid: np.ndarray = field(default=None, repr=False)


def _growth_stage(series, record):
    ids, pos, angle, fps, _, length = record
    if fps != FPS:
        raise ValueError("Expected 50 Hz growth trajectories")
    # tracks.records normally requests dropping 2 s. Here the protocol
    # requires the full stage and initialization from frame zero.
    pos, angle = pos * [1., -1.], -angle
    stage = agent_data._stage(series, (ids, pos, angle, fps, 0, length))
    ok = np.isfinite(pos).all(axis=2) & np.isfinite(angle)
    ok &= np.linalg.norm(pos, axis=2) <= 18.
    ok[1:] &= np.linalg.norm(np.diff(pos, axis=0), axis=2) <= .5
    if not np.array_equal(ok[::STRIDE], stage.valid):
        raise ValueError("Native and sampled visibility masks disagree")
    return GrowthStage(**vars(stage), native_pos=pos, native_angle=angle,
                       native_valid=ok)


def _ratio(n, d):
    return float(n / d) if d else np.nan


def _tracking(st, i):
    """Report losses before discarding invalid observations.

    A missing position has no ascertainable region. The regional rates are
    conditional on a finite centre and can understate actual tracking losses.
    Unlocalized frames are counted separately and in the overall loss.
    """
    row = dict(series=st.series, n=st.n, marker=int(st.ids[i]), spin=int(st.spin[i]))
    pos = st.native_pos[:, i]
    r = np.linalg.norm(pos, axis=1)
    for name, step in (("native", 1), ("grid", STRIDE)):
        ok = st.native_valid[::step, i]
        rad = r[::step]
        finite = np.isfinite(rad)
        wall = finite & (rad > st.radius - .25 * D)
        inside = finite & (rad < st.radius - D)
        gap = finite & ~wall & ~inside
        row["n_" + name] = len(ok)
        row["valid_" + name] = int(ok.sum())
        row[name + "_loss"] = _ratio((~ok).sum(), len(ok))
        row[name + "_unlocalized"] = int((~finite).sum())
        for region, selected in (("wall", wall), ("inside", inside), ("middle", gap)):
            prefix = name + "_" + region
            row[prefix + "_finite"] = int(selected.sum())
            row[prefix + "_valid"] = int((selected & ok).sum())
            row[prefix + "_loss"] = _ratio((selected & ~ok).sum(), selected.sum())
    row["wall_fraction"] = _ratio(row["grid_wall_valid"], row["valid_grid"])
    row["valid_links"] = int(st.links[1:, i].sum())
    row["link_loss"] = _ratio((~st.links[1:, i]).sum(), len(st.pos) - 1)
    return row


def _free_anchors(st, i):
    """All native points of a free run must satisfy geometry and visibility.

    Use 51 samples for a 1.0 s segment including both ends at 50 Hz.
    Return native centre indices of complete triples and distinct grid
    step endpoints. This includes each eligible step once in the ID audit.
    """
    p = st.native_pos
    x = p[:, i, :]
    free = st.native_valid.all(axis=1)
    free &= np.linalg.norm(x, axis=1) <= st.radius - .25 * D
    dist2 = ((p[..., 0] - x[:, 0, None]) ** 2 +
             (p[..., 1] - x[:, 1, None]) ** 2)
    dist2[:, i] = np.inf
    free &= np.min(dist2, axis=1) >= (1.5 * D) ** 2
    edges = np.diff(np.r_[False, free, False].astype(int))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    for start, stop in zip(starts, stops):
        if stop - start < FPS + 1:
            free[start:stop] = False
    blocked = np.r_[0, np.cumsum(~free, dtype=np.int64)]
    t = np.arange(STRIDE, len(p), STRIDE)
    links = t[blocked[t + 1] == blocked[t - STRIDE]]
    anchor = links[:-1][np.diff(links) == STRIDE]
    return anchor, links


def _link_stats(stage, i, links):
    """Count and sum free steps, using .2 s speeds in the corrected axes."""
    p, theta = stage.native_pos[:, i], stage.native_angle[:, i]
    prev = links - STRIDE
    speed = np.linalg.norm(p[links] - p[prev], axis=1) / DT
    turn = theta[links] - theta[prev]
    omega = np.arctan2(np.sin(turn), np.cos(turn)) / DT
    return len(links), speed.sum(), omega.sum()


def _totals(rows):
    n = sum(r[0] for r in rows)
    return n, _ratio(sum(r[1] for r in rows), n), _ratio(sum(r[2] for r in rows), n)


def _longest(t):
    if not len(t):
        return 0
    return int(np.diff(np.r_[0, 1 + np.flatnonzero(np.diff(t) != STRIDE), len(t)]).max())


def _fit(series, marker, parts):
    """Pool within-stage triples only, exactly as for repeated M0 assays."""
    if any(st.n > TRAIN_MAX or st.series != series or st.ids[i] != marker
           for st, i, _ in parts):
        raise ValueError("Attempt to mix training sources")
    triples = sum(len(t) for _, _, t in parts)
    block = max((_longest(t) for _, _, t in parts), default=0)
    sources = " ".join(str(st.n) for st, _, t in parts if len(t))
    counts = dict(triples=triples, longest_block=block, profile_stages=sources)
    signs = {int(st.spin[i]) for st, i, _ in parts}
    if not parts:
        return None, "no_training_stage", counts
    if len(signs) != 1:
        return None, "inconsistent_training_spin", counts
    if triples < MIN_ANCHORS:
        return None, "too_few_triples", counts
    if block < BLOCK:
        return None, "no_contiguous_block", counts

    xy, angles, centres = [], [], []
    offset = 0
    for st, i, t in parts:
        if not len(t):
            continue
        xy.append(st.native_pos[:, i])
        angles.append(st.native_angle[:, i])
        # Each retained centre lies >= STRIDE from both stage boundaries.
        # Hence the minimum centre gap across stages is > 2 * STRIDE.
        centres.append(t + offset)
        offset += len(st.native_pos)
    fit = _profile(np.concatenate(xy), np.concatenate(angles),
                   np.concatenate(centres), STRIDE)
    if fit is None:
        return None, "inadmissible_regression", counts
    if fit["spin"] not in signs or np.sign(fit["params"][3]) != fit["spin"]:
        return None, "inconsistent_free_spin", counts
    if not fit["block_starts"]:
        raise ValueError("Contiguous support lost while pooling")
    return dict(series=series, id=marker, **fit), "ok", counts


def _audit(rows):
    """Conservative grouping for concentration statistics, not a basis for fitting."""
    all_signs = {r["spin"] for r in rows}
    consistent = len(all_signs) == 1 and 0 not in all_signs
    support = len(rows) == 3 and all(r["audit_links"] >= AUDIT_MIN for r in rows)
    ratios = {}
    for key in ("free_speed", "free_omega"):
        values = np.abs([r[key] for r in rows])
        ratios[key + "_ratio"] = (
            float(values.max() / values.min()) if support and values.min() > 0 else np.nan
        )
    if not consistent:
        status = "contradiction"
    elif (support and all(v <= AUDIT_RATIO for v in ratios.values()) and
          all(np.sign(r["free_omega"]) == r["spin"] for r in rows)):
        status = "matched"
    else:
        status = "unknown"
    for r in rows:
        marker = f"M{r['marker']}"
        pid = f"S{r['series']}_{marker}" if status == "contradiction" else marker
        r.update(status=status, physical_id=pid, **ratios)


def summarize(stages):
    """Compute tracking, per-series profiles and marker consistency tables."""
    tracking, robots, profiles = [], [], {}
    parts = defaultdict(list)
    by_marker = defaultdict(list)
    for (series, n), st in sorted(stages.items()):
        if st.series != series or st.n != n:
            raise ValueError("Incorrect stage key")
        for i, rid in enumerate(st.ids):
            t, links = _free_anchors(st, i)
            counts = _link_stats(st, i, links)
            parts[series, int(rid)].append((st, i, t, counts))
            tracking.append(dict(_tracking(st, i), free_links=len(links),
                                 triples=len(t) if n <= TRAIN_MAX else np.nan))
    for (series, marker), records in sorted(parts.items()):
        train = [(st, i, t) for st, i, t, _ in records if st.n <= TRAIN_MAX]
        fit, reason, counts = _fit(series, marker, train)
        if fit is not None:
            profiles[series, marker] = fit
        audit = _totals([stats for _, _, _, stats in records])
        cal = _totals([stats for st, _, _, stats in records if st.n <= TRAIN_MAX])
        spins = {int(st.spin[i]) for st, i, _, _ in records}
        row = dict(series=series, marker=marker, spin=next(iter(spins)) if len(spins) == 1 else 0,
                   first_n=min(st.n for st, _, _, _ in records), n_stages=len(records),
                   audit_links=audit[0], free_speed=audit[1], free_omega=audit[2],
                   train_links=cal[0], train_speed=cal[1], train_omega=cal[2],
                   profile_valid=fit is not None, profile_reason=reason, **counts)
        coefficients = fit["params"] + [fit["sigma"], fit["sdw"]] if fit else [np.nan] * 7
        row.update(zip(("rho", "h", "g", "omega", "phi", "sigma", "sdw"), coefficients))
        robots.append(row)
        by_marker[marker].append(row)
    for rows in by_marker.values():
        _audit(rows)
    return pd.DataFrame(tracking), profiles, pd.DataFrame(robots)


def load(data: Path):
    """Read three verified 50 Hz archives, N=1..30 inclusive. No PWM 10 or N=40."""
    stages = {}
    for series in (1, 2, 3):
        for record in tracks.records(Path(data), series):
            st = _growth_stage(series, record)
            stages[series, st.n] = st
    if set(stages) != {(s, n) for s in (1, 2, 3) for n in range(1, 31)}:
        raise ValueError("All 90 growth recordings are required")
    tracking, profiles, robots = summarize(stages)
    return stages, tracking, profiles, robots
