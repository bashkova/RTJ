"""External PWM 10 metrics on the shared 0.2 s clock. No track I/O or fitting."""

import json
from math import pi

import numpy as np
import pandas as pd

from rtj.collective.geometry import D
from rtj.paths import ROOT
from .contrast import _matched
from .steps import DT, WINDOW, _age, _occupancy


SPEC = json.loads((ROOT / 'docs/contact/stage2/protocol.json').read_text(encoding='utf-8'))
TARGETS = tuple(SPEC['test_targets'])
METRICS = (*TARGETS, 'p4', 'm')
LABELS = tuple(SPEC['external'])
WALL_40 = tuple(label for label in LABELS if label.startswith('N40_'))
SPLITS = tuple(SPEC['held'])
MODELS = ('M0', *SPEC['grids'])
MIN_COUNT = 25  # protocol.md, external verification


def _geometry(x, valid, wall, spin):
    """Match steps._front without materializing sorted ID strings.

    Bit 1 means at least one same-spin neighbour ahead, bit 2 an opposite
    neighbour. Both bits means mixed. A vertex belongs to a group of three
    or more iff it or one of its direct neighbours has degree at least two.
    """
    t, n = valid.shape
    i, j = np.triu_indices(n, 1)
    contact = np.zeros_like(valid)
    front = np.zeros((t, n), dtype=np.uint8)
    grouped = 0
    for start in range(0, t, 256):
        block = slice(start, start + 256)
        p, ok, near = x[block], valid[block], wall[block]
        # Coarse filter before applying exactly the stage 1 rounding rule.
        a, b = np.ascontiguousarray(p.T)
        dx, dy = a[i] - a[j], b[i] - b[j]
        d2 = dx * dx + dy * dy
        pair, time = np.nonzero(d2 <= (1.10 * D + 1e-8) ** 2)
        first, second = i[pair], j[pair]
        keep = (ok[time, first] & ok[time, second]
                & (np.round(np.sqrt(d2[pair, time]) / D, 12) < 1.10))
        time, first, second = time[keep], first[keep], second[keep]
        left, right = time * n + first, time * n + second
        degree = np.bincount(np.r_[left, right], minlength=ok.size)
        contact[block] = (degree > 0).reshape(ok.shape)
        big = degree >= 2
        large_edge = big[left] | big[right]
        big[left[large_edge]] = True
        big[right[large_edge]] = True
        grouped += int(big.sum())

        both = near[time, first] & near[time, second]
        u, v, k = first[both], second[both], time[both]
        cross = a[u, k] * b[v, k] - b[u, k] * a[v, k]
        tag = np.where(spin[u] == spin[v], 1, 2).astype(np.uint8)
        for focal, ahead in ((u, spin[u] * cross > 0), (v, spin[v] * cross < 0)):
            np.bitwise_or.at(front, (start + k[ahead], focal[ahead]), tag[ahead])
    return contact, front, grouped


def _contrast(age, q, front, speed):
    """Pool the two pure types with exactly the stage 1 matched support."""
    use = (age >= 0) & ((front == 1) | (front == 2))
    if not use.any():
        return np.nan
    age, front, speed = age[use], front[use], speed[use]
    qbin = np.floor(10 * q[use]).astype(int)
    agebin = np.select([age < 2, age <= 5], [0, 1], default=2)
    cell = 3 * qbin + agebin
    size = int(cell.max()) + 1

    def aggregate(kind, weighted=False):
        mask = front == kind
        return np.bincount(cell[mask], weights=speed[mask] if weighted else None, minlength=size)

    *_, same, other = _matched(aggregate(1), aggregate(2), aggregate(1, True), aggregate(2, True))
    return float(other - same)


def measure_external(stage, pos):
    """Measure one observed or simulated trajectory with the original Stage masks.

    pos[frame, id, xy] uses cm and +y upward. Spin is +1 for CCW. U and C
    are in cm/s, with U positive along the robot's spin and C = other - same.
    q pools all valid endpoints, excluding time zero. P4 includes time zero.
    C uses 5 s occupancy windows, with contact age carried across windows.
    """
    x = np.asarray(pos, dtype=float)
    valid, links = np.asarray(stage.valid), np.asarray(stage.links)
    spin, ids = np.asarray(stage.spin), np.asarray(stage.ids)
    n, radius = stage.n, stage.radius
    if (valid.ndim != 2 or len(valid) < 2 or valid.shape[1] != n or n < 1
            or links.shape != valid.shape or x.shape != valid.shape + (2,)
            or spin.shape != (n,) or not np.isin(spin, (-1, 1)).all()
            or ids.shape != (n,) or len(np.unique(ids)) != n
            or not np.isfinite(radius) or radius <= .25 * D
            or not np.isin(valid, [False, True]).all() or not np.isin(links, [False, True]).all()):
        raise ValueError('Incompatible stage arrays or geometry')
    valid, links = valid.astype(bool, copy=False), links.astype(bool, copy=False)
    if (links[0].any() or np.any(links[1:] & ~(valid[1:] & valid[:-1]))
            or not np.isfinite(x[valid]).all()):
        raise ValueError('Uncertified link or nonfinite visible position')
    radial = np.linalg.norm(x, axis=2)
    wall = valid & (radial > radius - .25 * D)
    contact, front, grouped = _geometry(x, valid, wall, spin)
    t, i = np.nonzero(links & wall)
    changes = (x[t, i] - x[t - 1, i]) / DT
    speed = spin[i] * (x[t, i, 0] * changes[:, 1] - x[t, i, 1] * changes[:, 0]) / radial[t, i]
    age = _age(contact, valid, links)[t, i]
    occupancy = _occupancy(valid, wall, radius)[(t - 1) // WINDOW]
    c = _contrast(age, occupancy, front[t, i], speed)
    ends, points = valid[1:].sum(), valid.sum()
    q = n * (wall[1:].sum() / ends) / (2 * pi * radius / D) if ends else np.nan
    p4 = grouped / points if points else np.nan
    speeds = [speed[spin[i] == sign] for sign in (-1, 1)]
    cw, ccw = (float(u.mean()) if len(u) else np.nan for u in speeds)
    return dict(U_cw=cw, U_ccw=ccw, q=float(q), C=c, p4=float(p4), m=(cw + ccw) / 2)


def _measures(frame, keys):
    cols = list(keys) + list(METRICS[:-1])
    if not set(cols).issubset(frame):
        raise ValueError(f'Expected columns {cols}')
    x = frame.loc[frame.label.isin(LABELS), cols].copy()
    if 'model' in keys:
        x = x[x.model.isin(MODELS)]
        if not x.split.isin(SPLITS).all() or not x.k.isin(range(SPEC['replicates'])).all():
            raise ValueError('Invalid split or realization index')
    if x.duplicated(list(keys)).any():
        raise ValueError('Duplicate recording or realization')
    # The band of m must use paired values, never two marginal quantiles.
    x['m'] = .5 * (x.U_cw + x.U_ccw)
    return x.set_index(list(keys))[list(METRICS)].astype(float)


def _bands(observations, simulations):
    obs = _measures(observations, ['label']).reindex(LABELS)
    keys = ['split', 'model', 'label']
    sim = _measures(simulations, [*keys, 'k'])
    groups = {key: g for key, g in sim.groupby(level=keys)}
    tail = SPEC['alpha'] / 2
    rows = []
    for split in SPLITS:
        for model in MODELS:
            for label in LABELS:
                g = groups.get((split, model, label), sim.iloc[:0])
                for target in METRICS:
                    y = obs.at[label, target]
                    values = g[target].to_numpy()
                    values = values[np.isfinite(values)]
                    lo, med, hi = (np.quantile(values, [tail, .5, 1. - tail], method=SPEC['quantile'])
                                   if len(values) else (np.nan,) * 3)
                    enough = (len(g) == SPEC['replicates'] and len(values) >= MIN_COUNT
                              and np.isfinite(y))
                    width = hi - lo
                    score = (width + (2 / SPEC['alpha']) * max(0., lo - y, y - hi)
                             if enough else np.nan)
                    rows.append(dict(split=split, model=model, label=label, target=target,
                                     observed=y, runs=len(g), finite=len(values), enough=enough,
                                     lo=lo, median=med, hi=hi, width=width, score=score,
                                     covered=bool(lo <= y <= hi) if enough else None))
    b = pd.DataFrame(rows)
    base = b[(b.model == 'M0') & b.enough & b.target.isin(TARGETS)]
    scales = base.groupby(['split', 'target']).width.agg(['median', 'size'])
    scales['m0_scale'] = scales['median'].where((scales['size'] == len(LABELS))
                                                & (scales['median'] > 0))
    b = b.join(scales.m0_scale, on=['split', 'target'])
    b['scaled'] = b.score / b.m0_scale
    return b


def _rotation_state(rotation, split, model):
    r = rotation[(rotation.model == model) & (rotation.split == split)]
    if len(r) != 2 or set(r.front) != {'same', 'other'}:
        return 'unknown'
    lo, hi = SPEC['ratio_bounds']
    votes = []
    for row in r.itertuples():
        if not (SPEC['min_replicates_ratio'] <= row.valid <= SPEC['replicates']
                and np.isfinite(row.median)):
            votes.append('unknown')
        else:
            state = 'inside' if lo <= row.median <= hi else 'outside'
            votes.append(state if row.status == state else 'unknown')
    if 'outside' in votes:
        return 'fail'
    return 'unknown' if 'unknown' in votes else 'pass'


def _state(ok, known):
    return ('pass' if ok else 'fail') if known else 'unknown'


def _scores(bands, rotation):
    if not {'model', 'split', 'front', 'valid', 'median', 'status'}.issubset(rotation):
        raise ValueError('Expected rotation_selected columns')
    if rotation.duplicated(['model', 'split', 'front']).any():
        raise ValueError('Duplicate rotation audit')
    rows = []
    for split in SPLITS:
        for model in MODELS:
            part = bands[(bands.split == split) & (bands.model == model)]
            # NumPy means propagate missing scores. Removing one of the three
            # recordings would change the comparison.
            costs = {name: np.mean(part.loc[part.target == name, 'scaled'].to_numpy())
                     for name in TARGETS}
            loss = np.mean(list(costs.values()))
            p4 = np.mean(part.loc[part.target == 'p4', 'score'].to_numpy())
            if model == 'M0':
                reference, p4_reference = loss, p4
            ratio = p4 / p4_reference if p4_reference > 0 else np.nan
            u = part[(part.target == 'm') & part.label.isin(WALL_40)]
            wall = _state(u.covered.eq(True).all(), u.enough.all())
            win = _state(loss < reference, np.isfinite(loss) and np.isfinite(reference))
            p4_ok = _state(ratio <= SPEC['max_p4_ratio'], np.isfinite(ratio))
            rows.append(dict(split=split, model=model, **costs, loss=loss, loss_m0=reference,
                             p4_score=p4, p4_m0=p4_reference, p4_ratio=ratio,
                             win='baseline' if model == 'M0' else win, wall_40=wall,
                             p4_control=p4_ok, rotation=_rotation_state(rotation, split, model)))
    return pd.DataFrame(rows)


def _decisions(scores):
    def combined(states):
        if 'unknown' in states:
            return 'unknown'
        return 'fail' if 'fail' in states else 'pass'

    rows = []
    for model in MODELS:
        part = scores[scores.model == model]
        states = {name: combined(set(part[name]))
                  for name in ('win', 'wall_40', 'p4_control', 'rotation')}
        if 'fail' in set(part.rotation):
            states['rotation'] = 'fail'
        if model == 'M0':
            states['win'] = status = 'baseline'
        else:
            status = combined(set(states.values()))
        rows.append(dict(model=model, **states, status=status,
                         total_loss=np.sum(part.loss.to_numpy())))
    return pd.DataFrame(rows)


def _ranking(decisions):
    passed = decisions[decisions.status == 'pass'].sort_values('total_loss', kind='stable')
    winners, best = [], np.nan
    if len(passed):
        best = passed.total_loss.iloc[0]
        winners = list(passed.loc[(passed.total_loss == best)
                                  | (passed.total_loss - best < SPEC['tie_relative'] * best),
                                  'model'])
        status = 'tie' if len(winners) > 1 else 'winner'
    else:
        status = 'unknown' if decisions.status.eq('unknown').any() else 'none'
    return pd.DataFrame([dict(status=status, models='|'.join(winners), best_loss=best,
                              unresolved='|'.join(decisions.loc[decisions.status == 'unknown', 'model']))])


def compare(observations, simulations, rotation):
    """Return external model checks as four CSV-ready DataFrames.

    observations contains label and U_cw, U_ccw, q, C, p4. simulations adds
    split, model, k=0..49. Recompute m from paired U in both tables. Only the
    three registered PWM 10 labels and M0/M3/M4/M4w enter. rotation is the
    selected internal calibration audit, one row per split/model/front.

    bands holds empirical intervals by target. scores gives normalized costs
    and four checks per split. P4 uses the ratio of raw mean scores because
    its scale is common to both models. decisions requires all three splits.
    ranking compares total loss only among models passing all four checks.
    """
    bands = _bands(observations, simulations)
    scores = _scores(bands, rotation)
    decisions = _decisions(scores)
    return dict(bands=bands, scores=scores, decisions=decisions, ranking=_ranking(decisions))
