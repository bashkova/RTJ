"""Synthetic negative controls and direct resampling for the matched wall contrast."""
import numpy as np
import pandas as pd
import pytest

from rtj.contact.contrast import analyze


IDS = [11, 12, 21, 22, 23, 24]
SIGNS = [-1, -1, 1, 1, -1, 1]


def rows(n, qbin, front, speed, *, spin=-1, agebin=0, ratio=np.nan):
    nbr = {(-1, 'same'): '12', (-1, 'other'): '22', (1, 'same'): '22',
           (1, 'other'): '12', (-1, 'mixed'): '12|22', (-1, 'none'): ''}
    return [dict(label='test', series=1, n=6, step=j+1, spin=spin,
                 front=front, front_ids=nbr[spin, front], u=float(speed), qbin=qbin,
                 age=.2*(j % 2 + 2*agebin), agebin=agebin, r_omega=ratio)
            for j in range(n)]


def run(table, draws=15, n_steps=100):
    return analyze(table, IDS, SIGNS, n_steps, 42, draws=draws)


def test_separate_support_minimum_weights_and_ratio_direction():
    table = pd.DataFrame(
        rows(31, 0, 'same', 1, ratio=.4) + rows(10, 0, 'other', 2, ratio=.9)
        + rows(20, 1, 'same', -1, ratio=.9) + rows(20, 1, 'other', 3)
        + rows(9, 0, 'same', 100, agebin=1) + rows(16, 0, 'other', 0, agebin=1)
        + rows(20, 2, 'none', 1000))
    est, cells, nulls = run(table)
    pooled = est.iloc[0]
    assert pooled.n_cells == 2 and pooled.n_used == 81 and pooled.weight == 30
    assert pooled.c == pytest.approx((10*1 + 20*4)/30)
    assert pooled.r_diff == pytest.approx(-.5) and pooled.r_cells == 1
    assert est.iloc[1].c == pooled.c and np.isnan(est.iloc[2].c)
    assert cells.query('agebin == 1').c.isna().all()
    assert len(nulls) == 45 and set(nulls.kind) == {'perm'}


def test_pooled_support_is_not_inherited_and_unknown_age_excluded():
    data = [item for spin in (-1, 1) for side in ('same', 'other')
            for item in rows(5, 1, side, side == 'other', spin=spin)]
    invalid = rows(30, 1, 'same', -999)
    for row in invalid:
        row['age'] = np.nan
    est, cells, _ = run(pd.DataFrame(data + invalid))
    assert est.iloc[0].c == 1
    assert est.iloc[1:].c.isna().all()
    assert list(cells.eligible) == [True, False, False]


def test_elapsed_slopes_are_centered_within_q_and_require_common_support():
    data = []
    for q in (2, 4):
        for side in ('same', 'other'):
            for row in rows(24, q, side, 0):
                row['age'] += .4 * (q == 4)
                row['agebin'] = int(q == 4)
                row['u'] = q*10 + row['age'] * (-2 if side == 'same' else 1)
                data.append(row)
    data.extend(rows(80, 7, 'same', 0))  # No matched type in this q stratum.
    table = pd.DataFrame(data)
    est = run(table)[0].iloc[0]
    assert est.slope_same == pytest.approx(-2)
    assert est.slope_other == pytest.approx(1)
    table.loc[table.front == 'same', 'age'] = .2
    assert np.isnan(run(table)[0].iloc[0].slope_same)


def test_permutations_preserve_focal_spin_reclassify_mixed_and_redo_support():
    data = rows(16, 1, 'same', 1) + rows(20, 1, 'other', 3) + rows(40, 1, 'mixed', 7)
    for row in data[-40:]:
        row['front_ids'] = '12|24'
    df = pd.DataFrame(data)
    draws = 50
    est, _, nulls = run(df, draws=draws)
    assert est.iloc[0].c == 2 and est.iloc[0].n_mixed == 40
    rng = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[0])
    direct = []
    for _ in range(draws):
        label = dict(zip(IDS, rng.permutation(SIGNS)))
        same, other = [], []
        for row in data:
            spin_set = {label[int(v)] for v in row['front_ids'].split('|')}
            if len(spin_set) == 1:
                (same if row['spin'] in spin_set else other).append(row['u'])
        direct.append(np.mean(other) - np.mean(same)
                      if min(len(same), len(other)) >= 10 else np.nan)
    assert np.isnan(direct).any() and np.nanmin(direct) < 0
    np.testing.assert_allclose(nulls.query("spin == 'all'").c, direct, equal_nan=True)
    np.testing.assert_allclose(nulls.query("spin == 'cw'").c, direct, equal_nan=True)


def test_block_bootstrap_uses_clock_steps_and_clips_last_block():
    n_steps, draws = 175, 35
    data = rows(20, 2, 'same', 1) + rows(20, 2, 'other', 2)
    for j, row in enumerate(data):
        row.update(step=1+4*j, series=4, u=float(j*j))
    table = pd.DataFrame(data)
    _, _, nulls = run(table, draws=draws, n_steps=n_steps)
    rng = np.random.default_rng(np.random.SeedSequence(42).spawn(2)[1])
    direct = []
    for a, b in rng.integers(n_steps, size=(draws, 2)):
        indices = np.r_[a:a+150, b:b+25] % n_steps
        values = {side: [] for side in ('same', 'other')}
        for row in data:
            copies = np.count_nonzero(indices == row['step']-1)
            values[row['front']].extend([row['u']]*copies)
        direct.append(np.mean(values['other']) - np.mean(values['same'])
                      if min(map(len, values.values())) >= 10 else np.nan)
    sample = nulls.query("spin == 'all' and kind == 'block'")
    np.testing.assert_allclose(sample.c, direct, equal_nan=True)
    np.testing.assert_array_equal(sample.draw, np.arange(draws))


def test_no_eligible_contacts_and_absent_chirality_are_undefined():
    table = pd.DataFrame(rows(12, 3, 'none', 1))
    est, cells, nulls = run(table)
    assert cells.empty and est.c.isna().all() and nulls.c.isna().all()
    assert (est.n_used == 0).all()
