"""Only synthetic paths. All ages are measured at the start of the step."""
import numpy as np
import pandas as pd
import pytest

from rtj.collective.geometry import D
from rtj.collective.tracks import sample
from rtj.contact.steps import extract


def record(grid, spin, *, ids=None, drop=0, fps=50, radius=17.565):
    anchors = np.asarray(grid, dtype=float)
    n = len(spin)
    ticks = np.arange(len(anchors)) * (fps // 5) + drop * fps
    frames = np.arange(ticks[-1] + 1)
    pos = np.column_stack([np.interp(frames, ticks, v)
                           for v in anchors.reshape(len(anchors), -1).T])
    angle = frames[:, None] * np.array(spin) / fps
    return (ids if ids is not None else list(range(1, n+1)),
            pos.reshape(-1, n, 2), angle, fps, drop, radius)


def test_directions_neighbour_order_and_blinding():
    grid = [[[17, 0], [17, 2], [17, 2], [17, -3]]] * 4
    rec = record(grid, [1, 1, -1, -1], ids=[13, 9, 8, 7], drop=2)
    full, q = extract(rec, 1, 18)
    blind, audit = extract(rec, 1, 18, geometry_only=True)
    pd.testing.assert_frame_equal(full.drop(columns=['u','omega','r_omega','free_n']), blind)
    assert 'jump_wall_contact' not in audit
    a = full.loc[full.id == 13].iloc[0]
    assert (a.step, a.frame0, a.frame1) == (1, 100, 110)
    assert (a.front, a.front_id, a.front_ids) == ('mixed', 8, '8|9')
    assert full.loc[full.id == 7, 'front'].eq('none').all()
    assert full.age.isna().all() and full.agebin.eq(-1).all()
    assert q['n_steps'] == 3 and q['n_wall_valid'] == 12
    assert q['spins'] == '1|1|-1|-1'


def test_contact_clock_follows_focal_robot_across_partner_changes():
    grid = [[[17, 0], [16, a], [16, -b]] for a, b in
            [(6, 6), (5, 6), (6, 5), (6, 5), (6, 5), (6, 5), (6, 5), (6, 5), (6, 6), (5, 6)]]
    df, _ = extract(record(grid, [1, -1, 1]), 2, 18)
    a = df.loc[df.id == 1]
    np.testing.assert_allclose(a.age, [0, .2, .4, .6, .8, 1, 1.2, 0, 0])
    assert a.agebin.tolist() == [0, 0, 1, 1, 1, 1, 2, 0, 0]
    assert a.contact.tolist() == [True] * 7 + [False, True]
    assert a.front.tolist() == ['other'] + ['none'] * 7 + ['other']


def test_gap_censors_contacts_until_next_observed_free_endpoint():
    grid = [[[17, 0], [16, a]] for a in [6, 5, 5, 5, 5, 6, 5]]
    rec = record(grid, [1, 1])
    rec[2][15, 0] = np.nan
    df, quality = extract(rec, 3, 18)
    _, valid, spin, links, _ = sample(*rec)
    assert quality['spins'] == '|'.join(map(str, spin))
    assert quality['n_wall_valid'] == links.sum()
    assert quality['loss'] == pytest.approx(1/12)
    assert valid.all()
    a = df[df.id == 1]
    assert a.step.tolist() == [1, 3, 4, 5, 6]
    np.testing.assert_allclose(a.age, [0, np.nan, np.nan, 0, 0], equal_nan=True)
    np.testing.assert_allclose(df[df.id == 2].age, [0, .2, .4, .6, 0, 0])


def test_wrapped_rotations_sign_and_per_id_free_reference():
    grid = [[[17, -1 + k/50], [-17, -1 + k/50], [0, 0]] for k in range(52)]
    rec = record(grid, [2, -2, 10])
    rec[2][:] = (rec[2] + np.pi) % (2 * np.pi) - np.pi
    df, quality = extract(rec, 2, 18)
    assert df.free_n.eq(51).all()
    assert df.u.gt(0).all()
    np.testing.assert_allclose(df.omega, 2 * df.spin, atol=1e-12)
    np.testing.assert_allclose(df.r_omega, 1)
    assert quality['jump_inside_free'] == 1
    assert quality['n_inside_free'] == 51 and quality['n_wall_contact'] == 0
    assert np.isnan(quality['jump_wall_contact'])
    shorter, _ = extract(record(grid[:50], [2, -2, 10]), 1, 18)
    assert shorter.free_n.eq(49).all() and shorter.r_omega.isna().all()
    slow, _ = extract(record(grid, [.05, -2, .1]), 1, 18)
    assert slow.loc[slow.id == 1].r_omega.isna().all()
    assert slow.loc[slow.id == 2].r_omega.notna().all()


def test_geometry_cutoff_for_large_arena_and_unlocalized_endpoint():
    rec = record([[[18.2, 0]], [[18.1, 0]], [[17.9, 0]], [[17.8, 0]], [[17.7, 0]]],
                 [1], fps=25, radius=18.065)
    rec[1][-1, 0] = np.nan
    usual, current = extract(rec, 5, 18.5)
    strict, prior = extract(rec, 5, 18.)
    assert usual.step.tolist() == [1, 2, 3] and strict.step.tolist() == [3]
    assert current['n_unknown_pos'] == 1 and current['n_wall_possible'] == 3
    assert current['loss'] == 0 and prior['loss'] == pytest.approx(2/3)
    assert current['label'] == 'N40_PWM20_D41'
    assert usual.frame1.tolist() == [5, 10, 15]


def test_five_second_windows_use_point_masks_and_partial_window():
    grid = [[[17, 0], [-16, 0]]] * 26 + [[[17, 0], [-17, 0]]]
    rec = record(grid, [1, 1])
    rec[2][5, 0] = np.nan
    df, _ = extract(rec, 1, 18)
    assert df.step.min() == 2
    unit = D / (2 * np.pi * rec[-1])
    np.testing.assert_allclose(df.loc[df.step <= 25, 'q'], unit)
    np.testing.assert_allclose(df.loc[df.step == 26, 'q'], 2 * unit)


def test_interior_neighbour_and_strict_threshold():
    grid = [[[17, 0], [16, 0], [17, 1.1 * D]]] * 3
    # Choose a sufficiently large validity radius to keep the boundary point.
    df, _ = extract(record(grid, [1, 1, 1]), 1, 18)
    a = df.loc[df.id == 1]
    assert a.contact.all() and a.front.eq('none').all()
    assert df.loc[df.id == 3, 'contact'].eq(False).all()


def test_empty_wall_and_bad_spin():
    empty, audit = extract(record([[[0, 0]]] * 3, [1]), 1, 18)
    assert empty.empty and np.isnan(audit['loss'])
    with pytest.raises(ValueError, match='spin'):
        extract(record([[[17, 0]]] * 3, [0]), 1, 18)
