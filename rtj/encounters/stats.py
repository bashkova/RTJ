"""Prespecified episode tests for the retrospective inventory, tables T7 and T8.

No trajectory loading or fitting. Call analyze on isolated events from *eligible*
stages (the same support for recordings and simulations, with both profiles).
Absence of events in a replicate is not evidence that the models agree.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


KINDS = ('cw+ccw', 'cw+cw', 'ccw+ccw')
ZONES = ('inner', 'wall')
CELLS = tuple((zone, kind) for zone in ZONES for kind in KINDS)
MU = (0., .1, .2, .3)
SEED = 20261225
N_M0, N_SYN, PERMUTATIONS = 200, 100, 999
ALPHA = .05
OUTCOMES = ('pass', 'stall', 'other')
SIDES = (('cw', 'ccw', 'both', 'neither'), ('front', 'back', 'both', 'neither'))
SCOPES = ('all', 'without_1', 'without_2', 'without_3', 'held_1', 'held_2', 'held_3')
MEASURES = ('duration', 'turn1', 'turn2', 'dv1', 'dv2', 'dw1', 'dw2')
FIELDS = ('series', 'n', 'zone', 'kind', 'rep', 'mu', 'known', 'censored', 'third',
          'outcome', 'yield_side', 'approach', 'vrel') + MEASURES


def _check_data(events):
    if events.empty:
        return pd.DataFrame(columns=FIELDS)
    missing = set(FIELDS).difference(events.columns)
    if missing:
        raise ValueError(f'Missing inventory fields {sorted(missing)}')
    x = events.loc[:, list(FIELDS)].copy()
    for col, domain in [('series', range(1, 4)), ('n', range(2, 11)),
                        ('kind', KINDS), ('zone', ZONES)]:
        if not x[col].isin(domain).all():
            raise ValueError(f'Unexpected values in {col}')
    for col in ('known', 'censored', 'third'):
        if not x[col].isin([False, True]).all():
            raise ValueError(f'Expected Boolean indicator for {col}')
        x[col] = x[col].astype(bool)
    if (x.third & ~x.censored).any():
        raise ValueError('Third-party censoring must also count toward all censoring')
    labels = x.mu.isin(['obs', 'M0'])
    numeric = pd.to_numeric(x.mu.where(~labels), errors='coerce')
    if not numeric[~labels].isin(MU).all():
        raise ValueError('Unexpected simulation arm')
    x['mu'] = x.mu.astype(object)
    x.loc[~labels, 'mu'] = numeric[~labels]
    x.loc[x.mu.eq('obs'), 'rep'] = 0
    for selector, limit in [(x.mu.eq('M0'), N_M0), (~labels, N_SYN)]:
        if not x.loc[selector, 'rep'].isin(range(limit)).all():
            raise ValueError('Replicate indices must start at zero and be in range')
    x['rep'] = x.rep.astype(int)
    for col in ('approach', 'vrel', *MEASURES):
        x[col] = pd.to_numeric(x[col], errors='raise').astype(float)
    if not x.approach.dropna().between(0., 360., inclusive='left').all():
        raise ValueError('Approach angles must be in [0,360) degrees')
    if (x.vrel.dropna() < 0.).any():
        raise ValueError('vrel must be a nonnegative speed')
    wall = x.zone.eq('wall')
    if not x.loc[wall & x.known, 'outcome'].isin(OUTCOMES).all():
        raise ValueError('Invalid wall outcome')
    for kind in KINDS:
        mask = wall & x.kind.eq(kind)
        if not x.loc[mask, 'yield_side'].isin((*SIDES[int(kind != KINDS[0])], 'unknown')).all():
            raise ValueError('Invalid yield_side for wall pair')
    return x.reset_index(drop=True)


def _sample_sums(values, size, rng, draws):
    """Independent uniform fixed-size subsets, without replacement within a draw."""
    n, dim = values.shape
    if size > n // 2:
        return values.sum(axis=0) - _sample_sums(values, n - size, rng, draws)
    if size == 1:
        return values[rng.integers(n, size=draws)]
    # Typically the M0 reference has about 200x as many rows as the target.
    # Rejecting whole tuples with duplicate indices is exact and then cheap.
    total = np.empty((draws, dim))
    batch = min(draws, max(1, 2_000_000 // (size * dim)))
    sparse = size * size <= n
    if not sparse:
        batch = min(batch, max(1, 1_000_000 // n))
    for start in range(0, draws, batch):
        rows = min(draws - start, batch)
        if sparse:
            subset = rng.integers(n, size=(rows, size))
            bad = np.flatnonzero((np.diff(np.sort(subset, axis=1), axis=1) == 0).any(axis=1))
            while len(bad):
                sample = rng.integers(n, size=(len(bad), size))
                subset[bad] = sample
                bad = bad[(np.diff(np.sort(sample, axis=1), axis=1) == 0).any(axis=1)]
        else:
            ranks = rng.random((rows, n))
            subset = np.argpartition(ranks, size - 1, axis=1)[:, :size]
        total[start:start+rows] = values[subset].sum(axis=1)
    return total


@dataclass(frozen=True)
class _Sample:
    stage: np.ndarray
    raw: np.ndarray

    @property
    def size(self):
        return len(self.stage)


def _sample(frame, zone, kind, endpoint):
    """Keep complete outcomes only. Yield has its own support, independent of pass."""
    if endpoint == 'yield':
        if zone != 'wall':
            raise ValueError('Yield is a wall endpoint')
        labels = SIDES[int(kind != KINDS[0])]
        rows = frame[frame.yield_side.isin(labels)]
        raw = np.column_stack([rows.yield_side.eq(v) for v in labels]).astype(float)
    elif endpoint == 'primary':
        rows = frame[frame.known.eq(True)]
        if zone == 'wall':
            raw = np.column_stack([rows.duration] + [rows.outcome.eq(v) for v in OUTCOMES]).astype(float)
        else:
            raw = rows.loc[:, list(MEASURES)].to_numpy(dtype=float)
    else:
        raise ValueError('Unknown endpoint')
    stage = (rows.series.to_numpy(dtype=int) * 100 + rows.n.to_numpy(dtype=int))
    valid = np.isfinite(raw).all(axis=1)
    return _Sample(stage[valid], raw[valid])


def _cdf_block(a):
    """Nine pooled decile cutoffs, including ties. One contribution per episode."""
    cuts = np.quantile(a, np.arange(1, 10) / 10.)
    block = (a[:, 0, None] <= cuts).astype(float)
    if a.shape[1] == 2:
        block += (a[:, 1, None] <= cuts)
        block *= .5
    return block


def _features(raw, zone, endpoint):
    if endpoint == 'yield':
        blocks = [raw]
    else:
        blocks = [_cdf_block(raw[:, :1])]
        if zone == 'inner':
            turn = raw[:, 1:3]
            blocks.extend([_cdf_block(np.sin(turn)), _cdf_block(np.cos(turn)),
                           _cdf_block(raw[:, 3:5]), _cdf_block(raw[:, 5:7])])
        else:
            blocks.append(raw[:, 1:])
    # Squared norm gives the mean of the within-block mean square differences.
    return np.column_stack([x / np.sqrt(len(blocks) * x.shape[1]) for x in blocks])


def _compare(target, reference, zone, endpoint, rng, permutations):
    """Stratified label permutation, fixed counts in each (series, N) stratum.

    Common stages only. For stratum s with k target and m M0 episodes,
    T = ||sum_s k * (mean_target - mean_M0) / sum_s k||^2. The target
    and reference labels of the two robots always move together.
    """
    shared = np.intersect1d(target.stage, reference.stage)
    result = dict(target_complete=target.size, reference_complete=reference.size,
                  target_compared=0, reference_compared=0, shared_stages=len(shared),
                  statistic=np.nan, p=np.nan, rejected=np.nan)
    if not len(shared):
        return result
    tx = np.isin(target.stage, shared)
    rx = np.isin(reference.stage, shared)
    nt, nr = int(tx.sum()), int(rx.sum())
    values = _features(np.vstack([target.raw[tx], reference.raw[rx]]), zone, endpoint)
    stages = np.r_[target.stage[tx], reference.stage[rx]]
    score = np.zeros((permutations + 1, values.shape[1]))
    for key in shared:
        idx = np.flatnonzero(stages == key)
        k = np.searchsorted(idx, nt)
        group = values[idx]
        total = group.sum(axis=0)
        # k*(mean_target - mean_M0) = (n*sum_target - k*sum_all)/(n-k)
        score[0] += (len(idx)*group[:k].sum(axis=0) - k*total) / (len(idx) - k)
        sims = _sample_sums(group, k, rng, permutations)
        score[1:] += (len(idx)*sims - k*total) / (len(idx) - k)
    statistic = np.sum((score / nt)**2, axis=1)
    exceed = np.count_nonzero(statistic[1:] >= statistic[0] - 1e-12)
    p = (1 + exceed) / (permutations + 1)
    result.update(target_compared=nt, reference_compared=nr, statistic=statistic[0],
                  p=p, rejected=float(p <= ALPHA))
    return result


def compare(target, reference, zone, kind, endpoint='primary', *, seed=SEED,
            permutations=PERMUTATIONS):
    """Test one prefiltered cell against a separate M0 sample."""
    if permutations < 1:
        raise ValueError('Positive number of permutations required')
    if zone not in ZONES or kind not in KINDS:
        raise ValueError('Unrecognized cell')
    return _compare(_sample(target, zone, kind, endpoint),
                    _sample(reference, zone, kind, endpoint), zone, endpoint,
                    np.random.default_rng(seed), permutations)


def _scope(df, name):
    if name == 'all':
        return df
    experiment = int(name[-1])
    if name.startswith('without'):
        return df[df.series.ne(experiment)]
    return df[df.series.eq(experiment) & df.n.ge(6)]


def _quantiles(result, prefix, values):
    finite = values[np.isfinite(values)]
    q = np.quantile(finite, [.1, .5, .9]) if finite.size else (np.nan,)*3
    for suffix, value in zip(('q10', 'median', 'q90'), q):
        result[f'{prefix}_{suffix}'] = value


def _summary(frame, zone, kind):
    """Descriptive summaries. All isolated events for initial conditions."""
    size = len(frame)
    known = frame.known.to_numpy(dtype=bool)
    result = dict(isolated=size, known=int(known.sum()),
                  censored_fraction=frame.censored.mean() if size else np.nan,
                  third_fraction=frame.third.mean() if size else np.nan,
                  known_fraction=known.mean() if size else np.nan)
    angles = frame.approach.to_numpy(dtype=float)
    angles = angles[np.isfinite(angles)]
    sectors = np.bincount((angles // 60).astype(int), minlength=6)
    result['approach_n'] = len(angles)
    result['sectors_with_five'] = int((sectors >= 5).sum())
    for i, count in enumerate(sectors):
        result[f'angle_{i*60}_{(i+1)*60}'] = count / len(angles) if len(angles) else np.nan
    _quantiles(result, 'vrel', frame.vrel.to_numpy(dtype=float))
    _quantiles(result, 'duration', frame.duration.to_numpy(dtype=float)[known])
    if zone == 'inner':
        for name in ('dv', 'dw', 'turn'):
            vals = frame[[name+'1', name+'2']].to_numpy(dtype=float)[known].ravel()
            if name == 'turn':
                vals = np.degrees(np.abs(np.arctan2(np.sin(vals), np.cos(vals))))
                name = 'abs_turn_deg'
            _quantiles(result, name, vals)
    else:
        outcomes = frame.outcome.to_numpy()[known]
        for label in OUTCOMES:
            result[f'outcome_{label}'] = (outcomes == label).mean() if len(outcomes) else np.nan
        labels = SIDES[int(kind != KINDS[0])]
        sides = frame.yield_side.to_numpy()
        valid = np.isin(sides, labels)
        result['yield_known'] = int(valid.sum())
        for label in labels:
            result[f'yield_{label}'] = (sides[valid] == label).mean() if valid.any() else np.nan
    return result


def _descriptive(observed, reference, scope, zone, kind):
    empty = reference.iloc[:0]
    by_rep = {int(rep): rows for rep, rows in reference.groupby('rep')}
    summary = _summary(observed, zone, kind)
    default = _summary(empty, zone, kind)
    runs = [dict(scope=scope, zone=zone, kind=kind, rep=rep,
                 **(_summary(by_rep[rep], zone, kind) if rep in by_rep else default))
            for rep in range(N_M0)]
    metrics = {}
    for key, obs in summary.items():
        values = np.asarray([row[key] for row in runs], dtype=float)
        values = values[np.isfinite(values)]
        q = np.quantile(values, [.05, .5, .95]) if values.size else (np.nan,)*3
        metrics[key+'_obs'] = obs
        metrics[key+'_m0_reps'] = len(values)
        for suffix, value in zip(('p05', 'median', 'p95'), q):
            metrics[f'{key}_m0_{suffix}'] = value
    return metrics, runs


def analyze(events):
    """Return T7, T8, individual tests, and M0 summaries per Monte Carlo run.

    The input is already restricted to training stages that could be simulated.
    mu is 'obs', 'M0', or the numeric M4 coefficient; replicates start at zero.
    Empty strata are reported, not padded with fabricated outcomes. Intervals
    here are prediction bands across trajectories, not bootstrap intervals.
    """
    events = _check_data(events)
    t7, t8, tests, replicates = [], [], [], []
    empty = events.iloc[:0]
    for cell_index, (zone, kind) in enumerate(CELLS):
        subset = events[events.zone.eq(zone) & events.kind.eq(kind)]
        obs = subset[subset.mu.eq('obs')]
        baseline = subset[subset.mu.eq('M0')]
        synthetic = subset[~subset.mu.isin(['obs', 'M0'])]
        sim = {(float(mu), int(rep)): group for (mu, rep), group in synthetic.groupby(['mu', 'rep'])}
        endpoints = ('primary', 'yield') if zone == 'wall' else ('primary',)
        for scope_index, scope in enumerate(SCOPES):
            target = _scope(obs, scope)
            reference = _scope(baseline, scope)
            metrics, runs = _descriptive(target, reference, scope, zone, kind)
            replicates.extend(runs)
            row = dict(scope=scope, zone=zone, kind=kind, **metrics)
            for endpoint_index, endpoint in enumerate(endpoints):
                seed = [SEED, cell_index, endpoint_index, 0, scope_index]
                test = compare(target, reference, zone, kind, endpoint, seed=seed)
                tests.append(dict(scope=scope, zone=zone, kind=kind, endpoint=endpoint,
                                  mu='obs', rep=0, **test))
                suffix = '' if endpoint == 'primary' else '_yield'
                row.update({name + suffix: value for name, value in test.items()})
            t7.append(row)

        for endpoint_index, endpoint in enumerate(endpoints):
            ref = _sample(baseline, zone, kind, endpoint)
            null_target = _sample(empty, zone, kind, endpoint)
            for arm, mu in enumerate(MU):
                records = []
                for rep in range(N_SYN):
                    group = sim.get((mu, rep))
                    target = _sample(group, zone, kind, endpoint) if group is not None else null_target
                    rng = np.random.default_rng([SEED, cell_index, endpoint_index, 1, arm, rep])
                    result = _compare(target, ref, zone, endpoint, rng, PERMUTATIONS)
                    tests.append(dict(scope='all', zone=zone, kind=kind, endpoint=endpoint,
                                      mu=mu, rep=rep, **result))
                    records.append(result)
                tested = sum(np.isfinite(row['p']) for row in records)
                detected = sum(row['rejected'] == 1 for row in records)
                t8.append(dict(zone=zone, kind=kind, endpoint=endpoint, mu=mu,
                               tested=tested, detected=detected, undefined=N_SYN-tested,
                               undefined_rate=1-tested/N_SYN,
                               rate=detected/N_SYN if tested else np.nan,
                               rate_if_tested=detected/tested if tested else np.nan))
    return tuple(pd.DataFrame(rows) for rows in (t7, t8, tests, replicates))
