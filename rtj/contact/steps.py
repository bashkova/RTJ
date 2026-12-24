"""Particle geometry and signed wall steps for the contact project.

The caller supplies one calibrated PWM 20 recording. No files are read here.
Frame indices start at zero in the untrimmed stage, not in the parent video.
"""
from math import pi

import numpy as np
import pandas as pd

from rtj.collective.geometry import D

DT = 0.2
WINDOW = 25


def _sampling(pos, angle, stride, limit):
    """As in collective.tracks.sample, with an explicit radial cutoff."""
    ok = np.isfinite(pos).all(axis=2) & np.isfinite(angle)
    ok &= np.linalg.norm(pos, axis=2) <= limit
    ok[1:] &= np.linalg.norm(np.diff(pos, axis=0), axis=2) <= .5
    pairs = ok[1:] & ok[:-1]
    dtheta = np.diff(angle, axis=0)
    dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))
    if not pairs.any(axis=0).all():
        raise ValueError('Missing angular motion')
    spin = np.sign(np.where(pairs, dtheta, 0.).sum(axis=0)).astype(int)
    if (spin == 0).any():
        raise ValueError('Unidentified spin')
    valid = ok[::stride]
    missed = np.cumsum(~ok, axis=0)[::stride]
    links = np.zeros_like(valid)
    links[1:] = valid[:-1] & (missed[1:] == missed[:-1])
    return valid, links, spin, dtheta


def _age(contact, valid, links):
    """Elapsed contact in completed steps, with -1 for left censoring.

    A free endpoint re-establishes the clock even if the incoming link was
    missing. The first subsequent contact step starts at zero.
    """
    t = np.arange(len(valid))[:, None]
    last_free = np.maximum.accumulate(np.where(valid & ~contact, t, -1), axis=0)
    last_gap = np.maximum.accumulate(np.where(~links, t, -1), axis=0)
    ticks = np.where(contact, t - last_free - 1, 0)
    return np.where((last_free >= last_gap) & valid, ticks, -1)


def _front(x, valid, wall, spin, ids):
    """Find contacts everywhere and ordered neighbours ahead in the wall band."""
    i, j = np.triu_indices(len(ids), 1)
    d = np.round(np.linalg.norm(x[:, i] - x[:, j], axis=-1) / D, 12)
    time, edge = np.nonzero(valid[:, i] & valid[:, j] & (d < 1.10))
    a, b = i[edge], j[edge]
    contact = np.zeros_like(valid)
    contact[time, a] = True
    contact[time, b] = True
    # Both orientations can qualify for an opposing pair.
    t = np.tile(time, 2)
    a, b = np.r_[a, b], np.r_[b, a]
    cross = x[t, a, 0] * x[t, b, 1] - x[t, a, 1] * x[t, b, 0]
    ahead = wall[t, a] & wall[t, b] & (spin[a] * cross > 0)
    order = np.lexsort((ids[b[ahead]], np.tile(d[time, edge], 2)[ahead]))
    t, a, b = (arr[ahead][order] for arr in (t, a, b))
    choices = {}
    for step, focal, other in zip(t, a, b):
        choices.setdefault((step, focal), []).append(other)

    nearest = np.full(valid.shape, -1, dtype=int)
    category = np.full(valid.shape, 'none', dtype=object)
    neighbours = np.full(valid.shape, '', dtype=object)
    for (step, focal), indices in choices.items():
        nearest[step, focal] = ids[indices[0]]
        neighbours[step, focal] = '|'.join(str(ids[k]) for k in indices)
        if any(spin[k] != spin[indices[0]] for k in indices[1:]):
            category[step, focal] = 'mixed'
        else:
            category[step, focal] = 'same' if spin[focal] == spin[indices[0]] else 'other'
    return contact, nearest, category, neighbours


def _occupancy(valid, wall, radius):
    # Each endpoint contributes once. The initial anchor has no incoming step.
    starts = np.arange(0, len(valid) - 1, WINDOW)
    all_ends = np.add.reduceat(valid[1:].sum(axis=1), starts)
    wall_ends = np.add.reduceat((valid & wall)[1:].sum(axis=1), starts)
    p3 = np.divide(wall_ends, all_ends, where=all_ends > 0,
                   out=np.full(len(starts), np.nan))
    return valid.shape[1] * p3 / (2 * pi * radius / D)


def extract(record, series, limit, *, geometry_only=False):
    """Return one row per certified focal wall step and a recording audit.

    geometry_only deliberately omits all response columns and jump rates.
    Front IDs are sorted by distance, breaking ties by increasing ID.
    """
    ids, pos, angle, fps, drop, radius = record
    ids = np.asarray(ids, dtype=int)
    n = len(ids)
    start, stride = int(fps * drop), round(DT * fps)
    if series not in range(1, 6) or fps not in (25, 50) or len(pos) <= start + stride:
        raise ValueError('Invalid series, native rate or duration')
    if pos.shape != (len(pos), n, 2) or angle.shape != (len(pos), n):
        raise ValueError('Unexpected position or angle shape')
    if len(set(ids)) != n or radius <= 0 or not np.isfinite(limit) or limit <= 0:
        raise ValueError('Invalid IDs or geometry')
    label = f'S{series}_N{n}' if series <= 3 else f'N40_PWM20_D{series + 36}'
    pos, angle = pos[start:], angle[start:]
    valid, links, spin, dtheta = _sampling(pos, angle, stride, limit)
    x = pos[::stride]
    radial = np.linalg.norm(x, axis=2)
    finite = np.isfinite(x).all(axis=2)
    wall = finite & (radial > radius - .25 * D)
    contact, nearest, category, neighbours = _front(x, valid, wall, spin, ids)
    t, i = np.nonzero(wall & links)
    ticks = _age(contact, valid, links)[t, i]
    q = _occupancy(valid, wall, radius)[(t - 1) // WINDOW]
    step_count = len(x) - 1
    possible = int(wall[1:].sum())
    quality = dict(label=label, series=series, n=n, limit=limit, n_steps=step_count,
                   n_wall_possible=possible, n_wall_valid=len(t),
                   loss=1 - len(t) / possible if possible else np.nan,
                   n_unknown_pos=int((~finite[1:]).sum()),
                   ids='|'.join(map(str, ids)), spins='|'.join(map(str, spin)))
    df = pd.DataFrame(dict(
        label=label, series=series, n=n, step=t, frame0=start + (t - 1) * stride,
        frame1=start + t * stride, id=ids[i], spin=spin[i],
        n_valid=valid.sum(axis=1)[t], contact=contact[t, i],
        front_id=nearest[t, i], front=category[t, i], front_ids=neighbours[t, i],
        age=np.where(ticks >= 0, ticks * DT, np.nan),
        q=q, qbin=np.floor(10 * q).astype(int),
        agebin=np.select([ticks < 0, ticks < 2, ticks <= 5], [-1, 0, 1], default=2)))
    if geometry_only:
        return df, quality

    vel = (x[t, i] - x[t - 1, i]) / DT
    df['u'] = spin[i] * (x[t, i, 0] * vel[:, 1] - x[t, i, 1] * vel[:, 0]) / radial[t, i]
    turns = dtheta[:step_count * stride].reshape(step_count, stride, n).sum(axis=1)
    df['omega'] = turns[t - 1, i] / DT
    free = ~contact[t, i]
    counts = np.bincount(i[free], minlength=n)
    total = np.bincount(i[free], weights=df.omega.to_numpy()[free], minlength=n)
    reference = np.divide(total, counts, where=counts >= 50, out=np.full(n, np.nan))
    reference[np.abs(reference) < .1] = np.nan
    df['free_n'] = counts[i]
    df['r_omega'] = df.omega.to_numpy() / reference[i]
    for key, mask in [('wall_contact', wall & contact), ('inside_free', ~wall & ~contact)]:
        hit = (links & mask)[1:]
        count = int(hit.sum())
        jumps = int((np.abs(turns[hit]) > pi / 2).sum())
        quality['n_' + key] = count
        quality['n_' + key + '_jump'] = jumps
        quality['jump_' + key] = jumps / count if count else np.nan
    return df, quality
