"""Descriptive inventory and pre-specified sufficiency gates.

Counts above N=10 stop at isolation. Primary outcomes, profiles for inference,
bootstrap summaries, and all gate decisions use only the N=2..10 records.
An ID determines a sampling unit, never a source of substituted coefficients.
"""

from collections import Counter
from itertools import product

import numpy as np
import pandas as pd

from .stats import CELLS, KINDS, SEED, ZONES

MAIN = (1.10, 1.50, .25)
AREAS = (*ZONES, 'middle')
FILTERS = ('edge', 'pair_gap', 'hysteresis', 'third_gap', 'third')
N_BOOT = 1000


def _fraction(a, b):
    return a / b if b else np.nan


def _combine(states):
    if 'fail' in states:
        return 'fail'
    return 'undefined' if 'undefined' in states else 'pass'


def _prepare(raw):
    # Project out unavailable endpoints before any aggregation.
    x = raw.copy()
    evaluate = x.n.le(10) & x.zone.isin(ZONES) & x.isolated.eq(True)
    for col in ('known', 'third', 'profiles', 'censored'):
        x[col] = evaluate & x[col].eq(True)
    x['start'] = x.start.eq(True)
    x['isolated'] = x.isolated.eq(True)
    if not (x.reason.isin((*FILTERS, 'ok')).all()
            and x.start.eq(x.reason.isin(('third_gap', 'third', 'ok'))).all()
            and x.isolated.eq(x.reason.eq('ok')).all()):
        raise ValueError('Inconsistent gate reason')
    if not (x.zone.isin(AREAS) & x.kind.isin(KINDS) & x.n.between(2, 30)
            & x.series.isin((1, 2, 3))).all():
        raise ValueError('Invalid inventory cell')
    a, b = x.pid1.astype(str), x.pid2.astype(str)
    x['pa'], x['pb'] = a.where(a < b, b), b.where(a < b, a)
    if x.pa.eq(x.pb).any():
        raise ValueError('Pair contains a repeated physical ID')
    return x


def _inventory(x):
    keys = ['series', 'n', 'zone', 'kind']
    grid = pd.MultiIndex.from_product([range(1, 4), range(1, 31), AREAS, KINDS], names=keys)
    rows = (x.groupby(keys).agg(transitions=('reason', 'size'), starts=('start', 'sum'),
                                isolated=('isolated', 'sum'), known=('known', 'sum'))
            .reindex(grid, fill_value=0).reset_index())
    rows['known'] = rows.known.astype('Int64').where(rows.n.le(10) & rows.zone.isin(ZONES))
    return rows


def _funnel(x):
    rows = []
    for scope, train in [('train', True), ('counts', False)]:
        for zone in AREAS:
            y = x[x.zone.eq(zone) & x.n.le(10).eq(train)]
            losses = [(reason, int(y.reason.eq(reason).sum())) for reason in FILTERS]
            if train and zone != 'middle':
                u = y.isolated & ~y.known
                losses.extend([('censored_third', int((u & y.third).sum())),
                               ('other_unknown', int((u & ~y.third).sum())),
                               ('no_profiles', int((y.known & ~y.profiles).sum()))])
            left = len(y)
            for i, (reason, lost) in enumerate(losses, 1):
                rows.append(dict(scope=scope, zone=zone, step=i, reason=reason,
                                 entered=left, lost=lost, remaining=left - lost))
                left -= lost
    return pd.DataFrame(rows)


def _participants(x, robots, tracking):
    # Include IDs with zero detected contacts. Counts of known outcomes are
    # limited to the training stages, including in the all-N participant tables.
    cols = ['series', 'marker']
    areas = [f'{z}_{metric}' for z in AREAS for metric in ('isolated', 'known')]
    counts = ['starts', 'isolated', 'known', 'train_isolated', *areas]
    detail = x.assign(starts=x.start, train_isolated=x.isolated & x.n.le(10))
    for z in AREAS:
        for metric in ('isolated', 'known'):
            detail[f'{z}_{metric}'] = x[metric] & x.zone.eq(z)
    participants = pd.concat([detail[['series', marker, *counts]].rename(columns={marker: 'marker'})
                              for marker in ('id1', 'id2')], ignore_index=True)
    by_id = participants.groupby(cols)[counts].sum()
    t3 = robots.merge(by_id, how='left', on=cols, validate='one_to_one')
    t3[counts] = t3[counts].fillna(0).astype(int)
    if int(t3.isolated.sum()) != 2 * int(x.isolated.sum()):
        raise ValueError('ID table does not account for both participants')
    stages = tracking.groupby(cols).n.agg(lambda ns: ','.join(map(str, sorted(set(ns)))))
    t3 = t3.merge(stages.rename('stages'), how='left', on=cols, validate='one_to_one')
    cells = detail[detail.start].groupby(['pa', 'pb', 'kind'])
    t4 = cells[counts].sum().astype(int)
    t4['series'] = cells.series.agg(lambda ss: ','.join(map(str, sorted(set(ss)))))
    t4 = t4.reset_index().rename(columns={'pa': 'pid1', 'pb': 'pid2',
                                         **{f'{z}_isolated': z for z in AREAS}})
    # There is no middle-zone endpoint in the protocol.
    return t3.drop(columns='middle_known'), t4.drop(columns='middle_known')


def _units(x):
    ids = {spin: set() for spin in (-1, 1)}
    contributions = Counter()
    pairs = set()
    for a, b, sa, sb in zip(x.pid1, x.pid2, x.spin1, x.spin2):
        ids[sa].add(a)
        ids[sb].add(b)
        contributions.update((a, b))
        pairs.add(frozenset((a, b)))
    return dict(pairs=len(pairs), robots=len(contributions), cw=len(ids[-1]), ccw=len(ids[1])), contributions


def _metrics(x, zone, kind):
    iso = x[x.isolated]
    known = iso[iso.known]
    units, counts = _units(known)
    angles = known.approach.dropna().to_numpy(float)
    hist = np.histogram(angles, bins=np.arange(0, 361, 60))[0]
    n = len(known)
    y = iso.yield_side
    return dict(zone=zone, kind=kind, transitions=len(x), starts=int(x.start.sum()),
                isolated=len(iso), known=n, **units,
                max_robot=_fraction(max(counts.values(), default=0), n),
                max_series=_fraction(max(Counter(known.series).values(), default=0), n),
                profiles_rate=_fraction(int(iso.profiles.sum()), len(iso)),
                sectors=int((hist >= 5).sum()),
                **{f'sector_{i}': int(k) for i, k in enumerate(hist)},
                third_rate=_fraction(int(iso.third.sum()), len(iso)),
                J=int(y.isin(('cw', 'ccw')).sum()) if zone == 'wall' and kind == KINDS[0] else np.nan,
                known_rate=_fraction(n, len(iso)),
                mean_duration=known.duration.mean() if n else np.nan,
                mean_vrel=iso.vrel.mean() if len(iso) else np.nan)


def _criterion(row, key, op, threshold):
    v = row[key]
    status = 'undefined'
    if pd.notna(v):
        good = v >= threshold if op == '>=' else v <= threshold
        status = 'pass' if good else 'fail'
    return dict(zone=row['zone'], kind=row['kind'], criterion=key, value=v, op=op,
                threshold=threshold, status=status)


def _gate(row, t8):
    limits = [('known', '>=', 30), ('pairs', '>=', 10), ('robots', '>=', 6),
              ('max_robot', '<=', .30), ('max_series', '<=', .60),
              ('profiles_rate', '>=', .80), ('sectors', '>=', 4), ('third_rate', '<=', .30)]
    mixed = row['kind'] == KINDS[0]
    if mixed:
        limits += [('cw', '>=', 3), ('ccw', '>=', 3)]
        if row['zone'] == 'wall':
            limits.append(('J', '>=', 15))
    checks = [_criterion(row, *rule) for rule in limits]
    row['selection'] = _combine([check['status'] for check in checks])
    # The supplementary yield-specific test is reported in T8 only.
    for mu, key, op, cut in ((.2, 'power', '>=', .8), (0., 'false_positive', '<=', .1)):
        row[key] = np.nan
        if t8 is not None and not t8.empty:
            m = t8[(t8.zone == row['zone']) & (t8.kind == row['kind'])
                   & (t8.mu == mu) & (t8.endpoint == 'primary')]
            if len(m) == 1 and int(m.tested.iloc[0]) > 0:
                row[key] = float(m.rate.iloc[0])
            elif len(m) > 1:
                raise ValueError('Duplicated synthetic result')
        checks.append(_criterion(row, key, op, cut))
    row['status'] = _combine([check['status'] for check in checks])
    return checks


def _bounds(x):
    """Optimistic upper bounds. Never convert an upper bound into a pass."""
    rows = []
    for kind in KINDS:
        a = x[x.zone.eq('wall') & x.kind.eq(kind) & x.isolated]
        future = a.n.gt(10)
        eligible = a[a.known | future]
        units, _ = _units(eligible)
        j = (int(a.loc[~future, 'yield_side'].isin(('cw', 'ccw')).sum()) + int(future.sum())
             if kind == KINDS[0] else np.nan)
        limits = dict(known=30, pairs=10, robots=6)
        if kind == KINDS[0]:
            limits.update(cw=3, ccw=3, J=15)
        upper = dict(known=len(eligible), J=j, **units)
        impossible = [key for key, threshold in limits.items() if upper[key] < threshold]
        rows.append(dict(kind=kind, isolated=len(a), train_known=int(a.known.sum()),
                         high_isolated=int(future.sum()),
                         **{k + '_upper': v for k, v in upper.items()},
                         impossible=','.join(impossible),
                         status='fail' if impossible else 'undefined'))
    return pd.DataFrame(rows)


def _bootstrap(iso, zone, kind, cell):
    """Resample physical pairs within each series, retaining all their events.

    Each statistic uses the relevant sample. E.g. lower bounds from censored
    events do not enter mean duration; they do enter the known-outcome rate.
    No interval when each stratum has at most one eligible pair.
    """
    rows = []
    known = iso[iso.known]
    items = [('known_rate', iso, iso.known.astype(float)),
             ('duration', known, known.duration), ('vrel', iso, iso.vrel)]
    if zone == 'inner':
        items.append(('dv', known, (known.dv1 + known.dv2) / 2))
    else:
        for label in ('pass', 'stall', 'other'):
            items.append(('p_' + label, known, known.outcome.eq(label)))
        if kind == KINDS[0]:
            sides = iso[iso.yield_side.isin(('cw', 'ccw', 'both', 'neither'))]
            for label in ('cw', 'ccw'):
                items.append(('p_yield_' + label, sides, sides.yield_side.eq(label)))
    for index, (metric, sample, v) in enumerate(items):
        data = sample[['series', 'pa', 'pb']].assign(v=v.astype(float)).dropna()
        clusters = data.groupby(['series', 'pa', 'pb']).v.agg(['sum', 'count'])
        rng = np.random.default_rng([SEED, 110, cell, index])
        totals = np.zeros((N_BOOT, 2))
        variable = False
        for _, g in clusters.groupby(level=0):
            k = len(g)
            variable |= k > 1
            draws = rng.integers(k, size=(N_BOOT, k))
            totals += g.to_numpy()[draws].sum(axis=1)
        lo, hi = np.nan, np.nan
        if variable:
            lo, hi = np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])
        rows.append(dict(zone=zone, kind=kind, metric=metric, value=data.v.mean(),
                         lo=lo, hi=hi, clusters=len(clusters), n=len(data)))
    return rows


def _robustness(cells, robots):
    contributions, by_id, by_series, intervals = [], [], [], []
    ids = sorted(robots.physical_id.unique())
    for i, ((zone, kind), cell) in enumerate(cells.items()):
        iso = cell[cell.isolated]
        known = iso[iso.known]
        _, counts = _units(known)
        _, all_counts = _units(iso)
        for pid in ids:
            contributions.append(dict(zone=zone, kind=kind, physical_id=pid,
                                      isolated=all_counts[pid], known=counts[pid],
                                      share=_fraction(counts[pid], len(known))))
            sample = cell[(cell.pid1 != pid) & (cell.pid2 != pid)]
            row = _metrics(sample, zone, kind)
            _gate(row, None)
            by_id.append(dict(excluded=pid, **row))
        for s in (1, 2, 3):
            for scope, mask in [('without', cell.series != s),
                                ('held_6_10', (cell.series == s) & cell.n.ge(6))]:
                row = _metrics(cell[mask], zone, kind)
                _gate(row, None)
                by_series.append(dict(excluded=s, scope=scope, **row))
        intervals.extend(_bootstrap(iso, zone, kind, i))
    return dict(contributions=pd.DataFrame(contributions), leave_id=pd.DataFrame(by_id),
                leave_series=pd.DataFrame(by_series), bootstrap=pd.DataFrame(intervals))


def build(all_runs, robots, tracking, t8):
    """Consume each threshold once. Only the central combination needs T8."""
    tables, sensitivity, seen = {}, [], set()
    for (contact, isolation, width), raw, _ in all_runs:
        key = (contact, isolation, width)
        if key in seen:
            raise ValueError(f'Duplicate threshold {key}')
        seen.add(key)
        x = _prepare(raw)
        train = x[x.n.le(10)]
        cells = {(z, k): train[train.zone.eq(z) & train.kind.eq(k)] for z, k in CELLS}
        checks = []
        for (z, k), cell in cells.items():
            row = _metrics(cell, z, k)
            checks.extend(_gate(row, t8 if key == MAIN else None))
            sensitivity.append(dict(contact=contact, isolation=isolation, width=width, **row))
        if key == MAIN:
            tables['T1'], tables['T2'] = _inventory(x), _funnel(x)
            tables['T3'], tables['T4'] = _participants(x, robots, tracking)
            tables['T9'] = pd.DataFrame(checks)
            tables['wall_bounds'] = _bounds(x)
            tables.update(_robustness(cells, robots))
    expected = set(product((1.05, 1.10, 1.15), (1.25, 1.50, 2.), (.15, .25, .35)))
    if seen != expected:
        raise ValueError('Require all 27 registered threshold combinations')
    tables['T6'] = pd.DataFrame(sensitivity)
    return tables
