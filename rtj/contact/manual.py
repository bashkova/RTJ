"""Blinded, stratified video checks for the wall-contact analysis.

Only the first output of sample() is for the annotator. Frame numbers are
zero-based indices in the original stage, before trimming. They are NOT
absolute frame numbers or timestamps in the continuous growth video.
Record the signed unwrapped change over the step in degrees (CCW positive)
and mark id_swap and tracking_gap with 0 or 1. Never replace a failed task.
"""
import numpy as np
import pandas as pd


_QUOTAS = {(series, kind): count
           for series, count in ((1, 34), (2, 33), (3, 33))
           for kind in ('same', 'other')}
_TOTAL = sum(_QUOTAS.values())
_STEP = ['label', 'id', 'step']
_KEY = ['task_id', *_STEP, 'front']
_LOCATION = ['series', 'n', 'frame0', 'frame1', 'id']
_FIELDS = ['signed_delta_deg', 'id_swap', 'tracking_gap']


def sample(df, seed=20261223):
    """Select 200 contacts from geometry alone. Return blind form and private key."""
    pool = df.loc[
        df.series.isin([1, 2, 3]) & df.n.between(20, 30) & df.contact
        & df.front.isin(['same', 'other']),
        [*_LOCATION, 'label', 'step', 'front']
    ].sort_values(['series', 'n', 'step', 'id'])
    if pool.isna().any().any() or pool.duplicated(_STEP).any() or pool.duplicated(_LOCATION).any():
        raise ValueError('Missing or ambiguous step identifiers in the video sample pool')
    rng = np.random.default_rng(seed)
    drawn = []
    for (series, kind), size in _QUOTAS.items():
        group = pool.loc[(pool.series == series) & (pool.front == kind)]
        if len(group) < size:
            raise ValueError(f'S{series} {kind}: need {size} distinct eligible wall steps')
        drawn.append(group.iloc[rng.choice(len(group), size=size, replace=False)])
    rows = pd.concat(drawn).iloc[rng.permutation(_TOTAL)].reset_index(drop=True)
    rows['task_id'] = [f'W{k:03d}' for k in range(1, _TOTAL + 1)]
    blind = rows[['task_id', *_LOCATION]].copy()
    for field in [*_FIELDS, 'notes']:
        blind[field] = ''
    return blind, rows[_KEY].copy()


def evaluate(manual, key, steps):
    """Validate all assignments and score the 0.2 s angular velocities.

    steps must contain the primary growth records, one row per (label, id,
    step), with omega in rad/s. A missing or invalid audit closes the angle
    gate without discarding observations or silently drawing replacements.
    """
    report = dict(pass_angle=False, reason='no_annotations', n_required=_TOTAL,
                  n_submitted=0 if manual is None else len(manual), n_angle=0,
                  n_swap_checked=0, n_swap=0, swap_fraction=None,
                  n_gap_checked=0, n_gap=0, gap_fraction=None)
    if manual is None:
        return report

    def fail(reason):
        return dict(report, reason=reason)

    required = {'task_id', *_LOCATION, *_FIELDS}
    if (not required.issubset(manual) or not set(_KEY).issubset(key)
            or len(manual) != _TOTAL or len(key) != _TOTAL
            or not manual.columns.is_unique or not key.columns.is_unique
            or manual.task_id.duplicated().any() or key.task_id.duplicated().any()
            or manual[['task_id', *_LOCATION]].isna().any().any() or key[_KEY].isna().any().any()
            or set(manual.task_id) != set(key.task_id) or key.duplicated(_STEP).any()):
        return fail('invalid_assignments')
    if steps.duplicated(_STEP).any():
        return fail('ambiguous_reference')
    try:
        ref = key[_KEY].merge(
            steps[[*_STEP, 'series', 'n', 'frame0', 'frame1', 'front', 'contact', 'omega']],
            how='left', on=[*_STEP, 'front'], validate='one_to_one')
    except ValueError:
        return fail('invalid_reference')
    if (ref[_LOCATION].isna().any().any() or ref.duplicated(_LOCATION).any()
            or not ref.contact.eq(True).all() or not ref.n.between(20, 30).all()
            or ref.groupby(['series', 'front']).size().to_dict() != _QUOTAS):
        return fail('invalid_reference')
    submitted = manual.set_index('task_id').loc[ref.task_id].reset_index()
    if not submitted[_LOCATION].eq(ref[_LOCATION]).all().all():
        return fail('location_mismatch')

    for column, name in [('id_swap', 'swap'), ('tracking_gap', 'gap')]:
        flags = pd.to_numeric(submitted[column], errors='coerce')
        checked = int(flags.isin([0, 1]).sum())
        flagged = int(flags.eq(1).sum())
        report[f'n_{name}_checked'] = checked
        report[f'n_{name}'] = flagged
        report[f'{name}_fraction'] = flagged / checked if checked else None

    delta = pd.to_numeric(submitted.signed_delta_deg, errors='coerce').to_numpy(float, na_value=np.nan)
    omega = pd.to_numeric(ref.omega, errors='coerce').to_numpy(float, na_value=np.nan)
    report['n_angle'] = int((np.isfinite(delta) & np.isfinite(omega)).sum())
    if report['n_swap_checked'] != _TOTAL or report['n_gap_checked'] != _TOTAL:
        return fail('incomplete_tracking_checks')
    if report['n_swap'] or report['n_gap']:
        return fail('tracking_error')
    if report['n_angle'] != _TOTAL:
        return fail('incomplete_angles')

    manual_omega = np.deg2rad(delta) / 0.2
    typical = float(np.median(np.abs(manual_omega)))
    if not np.isfinite(typical) or typical <= 0:
        return fail('invalid_scale')
    error = omega - manual_omega
    mae = float(np.median(np.abs(error)))
    same = float(np.median(error[ref.front.eq('same')]))
    other = float(np.median(error[ref.front.eq('other')]))
    difference = abs(same - other)
    report.update(typical_rad_s=typical, median_abs_error_rad_s=mae,
                  signed_median_same_rad_s=same, signed_median_other_rad_s=other,
                  relative_error=mae / typical, relative_bias_gap=difference / typical)
    # Allow round-off in the degrees-to-radians conversion at an inclusive limit.
    eps = 8 * np.finfo(float).eps
    if report['relative_error'] > 0.10 + eps:
        return fail('median_error')
    if report['relative_bias_gap'] > 0.05 + eps:
        return fail('differential_error')
    return dict(report, pass_angle=True, reason='passed')
