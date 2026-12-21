"""Directed observations of a pair and of a time-shifted neighbour.

Distances are in body diameters. Projected velocity residuals are in cm/s,
angular velocity changes in rad/s. Event IDs refer to the unfiltered record,
so a dropped sample does not split a physical encounter into two.
"""
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd

from rtj.rule.config import (CONTACT, CUTOFF, D, FPS, H, LAG, OBSERVE, RADIUS,
                             SHIFT, SIZES, WALL, WARMUP, load_track, run_path)


def _events(active, reset=None):
    """Mark the first sample in each visit, including visits already in progress."""
    starts = active.copy()
    starts[1:] &= ~active[:-1]
    if reset is not None:
        starts[reset] = active[reset]
    return starts


def _labels(active, reset, t, edge, offset):
    """Name continuous runs of a pair. The sentinel -1 marks an inactive pair."""
    starts = _events(active, reset)
    labels = np.zeros_like(starts, dtype=np.int32)
    count = int(starts.sum())
    if count >= 10_000_000:
        raise ValueError("Too many visits for the stage identifier")
    labels[starts] = np.arange(1, count + 1)
    np.maximum.accumulate(labels, axis=0, out=labels)
    return np.where(active[t, edge], offset + labels[t, edge].astype(np.int64), -1)


def raw_counts(track):
    """Count undirected encounters across all frames, before any exclusions."""
    p, s = track['positions'], track['sign']
    i, j = np.triu_indices(len(s), 1)
    starts = _events(np.linalg.norm(p[:, i] - p[:, j], axis=-1) < CONTACT * D)
    counts = starts.sum(0)
    return {name: int(counts[s[i] + s[j] == value].sum())
            for name, value in (('opposite', 0), ('cw_cw', -2), ('ccw_ccw', 2))}


def _windows(track):
    p, theta = track['positions'], track['angles']
    if not np.allclose(np.diff(track['time']), 1 / FPS):
        raise ValueError("Pair observations require the configured tracking rate")
    k = np.arange(WARMUP + LAG, len(p) - LAG)
    if not len(k):
        raise ValueError("Stage is too short for two complete windows")
    valid = sliding_window_view(track['valid'], 2 * LAG + 1, axis=0)[WARMUP:].all(-1)
    # OLS slopes on adjacent, disjoint angle windows. Angles are unwrapped in tracks.
    offsets = (np.arange(LAG) - (LAG - 1) / 2) / FPS
    slopes = sliding_window_view(theta, LAG, axis=0) @ (offsets / (offsets @ offsets))
    past = slopes[k - LAG + 1]
    return (k, valid, (p[k] - p[k-LAG]) / H, (p[k+LAG] - p[k]) / H,
            past, slopes[k+1] - past)


def table(track, params, shift=0):
    """One row per focal robot, neighbour and retained forecast origin.

    With a time shift, rotate the vector of eligible frame indices, not the
    trajectories. A derivative can therefore never cross the wrap. A control
    row for i(t), j(t+shift) has different geometry from j(t), i(t+shift),
    so control visit IDs are directional. Real visits share IDs in both views.
    """
    series, n = int(track['series']), int(track['n'])
    ids, signs = track['robot_ids'], track['sign']
    frames, valid, velocity, future, omega, dw = _windows(track)
    if shift < 0 or 2 * shift > len(frames):
        raise ValueError("Both parts of a cyclic shift must be at least as long as the shift")
    theta = track['angles'][frames]
    heading = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    lateral = signs[None, :, None] * heading[..., ::-1] * [-1., 1.]
    vres = (future - params['rho'][None, :, None] * velocity
            - params.get('heading', np.zeros(n))[None, :, None] * heading
            - params.get('lateral', np.zeros(n))[None, :, None] * lateral)
    wres = dw - params['kappa'] * (params['omega'] - omega)
    p = track['positions'][frames]
    q = (np.arange(len(frames)) + shift) % len(frames)
    reset = len(frames) - shift if shift else None
    if shift:
        a, b = np.nonzero(~np.eye(n, dtype=bool))
    else:
        a, b = np.triu_indices(n, 1)
    distance = np.linalg.norm(p[:, a] - p[q[:, None], b], axis=-1)
    visible = (distance < OBSERVE * D) & (distance > 0)
    in_rule = distance < CUTOFF * D
    contact = distance < CONTACT * D
    # The counts include every robot in the frame. Avoid falsely treating a
    # missed neighbour as an isolated pair in the clean training subset.
    good_origin = track['valid'][frames].all(axis=1)
    good = valid[:, a] & valid[q[:, None], b]
    t, edge = np.nonzero(visible & good & (good_origin & good_origin[q])[:, None])
    offset = ((1000 if shift else 0) + series * 100 + n) * 10_000_000
    episodes = {name: _labels(active, reset, t, edge, offset)
                for name, active in [('encounter_id', contact), ('visit', in_rule),
                                     ('block', visible)]}

    def neighbours(mask):
        # Exclude an origin if a nearby partner has an unusable velocity.
        times, edges = np.nonzero(mask)
        counts = np.zeros((len(frames), n), dtype=np.int16)
        np.add.at(counts, (times, a[edges]), 1)
        if not shift:
            np.add.at(counts, (times, b[edges]), 1)
        return counts

    n_near, n_rule = neighbours(contact), neighbours(in_rule)
    bad = neighbours(in_rule & ~good) > 0
    i, j = a[edge], b[edge]
    if not shift:
        i, j = np.r_[i, j], np.r_[j, i]
        t, edge = np.tile(t, 2), np.tile(edge, 2)
        episodes = {k: np.tile(v, 2) for k, v in episodes.items()}
    keep = ~bad[t, i]
    t, edge, i, j = t[keep], edge[keep], i[keep], j[keep]
    qt = q[t]
    d = distance[t, edge]
    u = (p[t, i] - p[qt, j]) / d[:, None]
    closing = np.maximum(0., -np.sum((velocity[t, i] - velocity[qt, j]) * u, axis=1))
    s = signs[i].astype(int)
    bearing = s * (np.arctan2(-u[:, 1], -u[:, 0]) - track['angles'][frames[t], i])
    beta = (bearing + np.pi) % (2 * np.pi) - np.pi
    wall = RADIUS - D/2 - np.linalg.norm(p[t, i], axis=-1) < WALL * D
    residual = vres[t, i]
    return pd.DataFrame(dict(
        series=series, n=n, robot=ids[i], neighbour=ids[j], frame=frames[t],
        encounter_id=episodes['encounter_id'][keep], chi=s * signs[j].astype(int),
        r=d / D, closing=closing, beta=beta, n_near=n_near[t, i], at_wall=wall.astype(int),
        res_radial=np.sum(residual * u, axis=1),
        res_tangential=s * (u[:, 0] * residual[:, 1] - u[:, 1] * residual[:, 0]),
        res_spin=s * wres[t, i], sign=s, omega=omega[t, i], ux=u[:, 0], uy=u[:, 1],
        dx=residual[:, 0], dy=residual[:, 1], block=episodes['block'][keep],
        isolated=(n_rule[t, i] == (d < CUTOFF * D)).astype(int), visit=episodes['visit'][keep],
        neighbour_frame=frames[qt]))


def count_rows(track, rows):
    """Reconcile the raw count with the usable and isolated off-wall subsets."""
    raw = raw_counts(track)
    contact = rows.loc[rows.encounter_id > 0]
    for kind, chi, sign in [('opposite', -1, 0), ('cw_cw', 1, -1), ('ccw_ccw', 1, 1)]:
        part = contact.loc[contact.chi == chi]
        if sign:
            part = part.loc[part.sign == sign]
        clean = part.loc[(part.at_wall == 0) & (part.isolated == 1)]
        yield dict(series=int(track['series']), n=int(track['n']), chi=chi, kind=kind,
                   raw=raw[kind], eligible=part.encounter_id.nunique(),
                   clean=clean.encounter_id.nunique())


def read_stages(run, sizes, shifted=False, columns=None):
    """Stream the sorted CSV up to the last requested stage."""
    source = Path(run) / ('shifted.csv' if shifted else 'encounters.csv')
    use = None if columns is None else list(dict.fromkeys(['n', *columns]))
    rows = []
    with pd.read_csv(source, usecols=use, chunksize=50000) as reader:
        for chunk in reader:
            rows.append(chunk.loc[chunk.n.isin(sizes)])
            if len(chunk) and chunk.n.iloc[-1] > max(sizes):
                break
    data = pd.concat(rows, ignore_index=True)
    return data if columns is None else data[list(columns)]


def _append(out, rows):
    # This file can exceed three million rows. Format numeric columns in one pass.
    if out.tell() == 0:
        out.write(','.join(rows.columns) + '\n')
    fmt = ','.join('%.12g' if kind.kind == 'f' else '%d' for kind in rows.dtypes) + '\n'
    out.writelines(fmt % row for row in rows.itertuples(index=False, name=None))


def run(run):
    from rtj.rule.own import params

    run = Path(run)
    counts = []
    with (run / 'encounters.csv').open('w', encoding='utf-8', newline='') as real, \
            (run / 'shifted.csv').open('w', encoding='utf-8', newline='') as control:
        for n in sorted(SIZES):
            for series in (1, 2, 3):
                track = load_track(run, series, n)
                own = params(run, series, n, track['robot_ids'])
                rows = table(track, own)
                counts.extend(count_rows(track, rows))
                _append(real, rows)
                del rows
                _append(control, table(track, own, shift=SHIFT))
            print(f'N={n} complete', flush=True)
    pd.DataFrame(counts).to_csv(run / 'counts.csv', index=False)


if __name__ == '__main__':
    run(run_path())
