"""Analytic external-score checks and synthetic wall trajectories."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from rtj.collective.agent_data import Stage
from rtj.collective.geometry import D, _cluster_totals, _frames
from rtj.contact import contrast, steps
from rtj.contact.external_metrics import _geometry, compare, measure_external


L = 17.565


def _stage(x, valid, spin):
    links = valid.copy()
    links[0] = False
    links[1:] &= valid[:-1]
    n = len(spin)
    return Stage(1, n, f'S1_N{n}', np.arange(n), L, x, valid, np.asarray(spin),
                 links, np.zeros_like(valid, dtype=float))


def test_external_shares_stage1_wall_velocities_and_matched_contrast():
    # Four rotating pairs periodically approach each other. Both pure types
    # occur at the same occupancy and ages, including across block edges.
    spin = np.array([1, 1, 1, 1, 1, -1, 1, -1])
    time = np.arange(530 * 5 + 1)[:, None] / 5
    gap = .318 + .032 * np.sin(time * np.pi / 9)
    azimuth = np.repeat(np.arange(4), 2) * np.pi / 2 + time * .01
    azimuth += gap * np.tile([-.5, .5], 4)
    native = 17. * np.stack((np.cos(azimuth), np.sin(azimuth)), axis=-1)
    angle = time * spin * .4
    ids = np.arange(8)
    ref, info = steps.extract((ids, native, angle, 25, 0., L), 1, 18.)
    valid, links, signs, _ = steps._sampling(native, angle, 5, 18.)
    x = native[::5]
    stage = _stage(x, valid, signs)
    assert_array_equal(stage.links, links)
    estimates, _, _ = contrast.analyze(ref, ids, signs, info['n_steps'], 655, draws=5)
    result = measure_external(stage, x)
    expected = estimates.loc[estimates.spin == 'all', 'c'].item()
    assert np.isfinite(expected) and abs(expected) > 1e-3
    assert_allclose(result['C'], expected, atol=1e-12)
    assert_allclose(result['U_ccw'], ref.loc[ref.spin == 1, 'u'].mean())
    assert_allclose(result['U_cw'], ref.loc[ref.spin == -1, 'u'].mean())
    assert_allclose(result['m'], .5 * (result['U_cw'] + result['U_ccw']))
    assert_allclose(result['q'], 8. * D / (2 * np.pi * L))
    assert result['p4'] == 0.


def test_pair_geometry_matches_stage1_including_mixed_types_and_p4():
    rng = np.random.default_rng(2211)
    n = 16
    angle = rng.uniform(-np.pi, np.pi, (529, n))
    x = 17. * np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    valid = rng.random((len(x), n)) > .1
    x[~valid] = np.nan
    spin = np.where(np.arange(n) % 2, 1, -1)
    contact, flags, grouped = _geometry(x, valid, valid, spin)
    old, _, category, _ = steps._front(x, valid, valid, spin, np.arange(n))
    assert_array_equal(old, contact)
    assert set(np.unique(flags)) == {0, 1, 2, 3}
    assert_array_equal(np.array(['none', 'same', 'other', 'mixed'])[flags], category)
    i, j, *_, edges = _frames(x, valid)
    _, totals = _cluster_totals(valid, edges, i, j)
    assert grouped == totals.sum()


def test_masked_geometry_uses_initial_p4_but_only_endpoints_for_q():
    x = np.array([[[0., 0], [D, 0], [2 * D, 0]], [[0., 17], [0., 0], [np.nan, 0]],
                  [[17., 0], [0., 0], [-17., 0]]])
    stage = _stage(x, np.isfinite(x).all(axis=2), [1, 1, -1])
    stage.links[1] = False
    result = measure_external(stage, x)
    assert_allclose(result['q'], 3 * (3 / 5) * D / (2 * np.pi * L))
    assert_allclose(result['p4'], 3 / 8)
    assert_allclose(result['U_ccw'], -17. / .2)
    assert all(np.isnan(result[key]) for key in ('U_cw', 'm', 'C'))
    stage.links[2, 2] = True
    with pytest.raises(ValueError, match='Uncertified'):
        measure_external(stage, x)


LABELS = ['N30_PWM10_D41', 'N40_PWM10_D40', 'N40_PWM10_D41']


@pytest.fixture
def runs():
    obs, sim, rot = [], [], []
    for label in LABELS:
        obs.append(dict(label=label, U_cw=.1, U_ccw=.3, C=0., p4=.4, q=.6))
    for split in 'ABC':
        for name, scale in [('M0', 1.), ('M3', .5), ('M4', .51), ('M4w', .8)]:
            for front in ['same', 'other']:
                rot.append(dict(split=split, model=name, front=front, valid=50,
                                median=.9 if front == 'same' else 1.1, status='inside'))
            for label in LABELS:
                for k, z in enumerate(np.linspace(-.1, .1, 50)):
                    h = z * scale
                    sim.append(dict(split=split, model=name, k=k, label=label, U_cw=.1 + h,
                                    U_ccw=.3 + h, C=h, q=.6 + h, p4=.4 + z))
    return pd.DataFrame(obs), pd.DataFrame(sim), pd.DataFrame(rot)


def test_normalized_costs_and_tie_among_passing_models(runs):
    output = compare(*runs)
    b = output['bands']
    assert len(b) == 3 * 4 * 3 * 6
    assert b.enough.all()
    cost = output['scores'].set_index(['split', 'model'])
    assert_allclose(cost.loc[('A', 'M0'), 'loss'], 1.)
    assert_allclose(cost.loc[('C', 'M3'), 'loss'], .5)
    assert_allclose(cost.p4_ratio, 1.)
    d = output['decisions'].set_index('model')
    assert list(d.status) == ['baseline', 'pass', 'pass', 'pass']
    assert_allclose(d.total_loss, [3., 1.5, 1.53, 2.4])
    result = output['ranking'].iloc[0]
    assert result.status == 'tie' and result.models == 'M3|M4'


def test_per_split_win_p4_and_paired_m_are_independent_requirements(runs):
    obs, sim, rotation = runs
    # M3 ties M0 in one split only.
    a = (sim.split == 'A') & (sim.model == 'M3')
    ref = (sim.split == 'A') & (sim.model == 'M0')
    sim.loc[a, ['U_cw', 'U_ccw', 'C', 'q']] = sim.loc[ref, ['U_cw', 'U_ccw', 'C', 'q']].values
    b = (sim.split == 'B') & (sim.model == 'M4')
    sim.loc[b, 'p4'] = .4 + (sim.loc[b, 'p4'] - .4) * 1.11
    # Both marginal intervals contain their observations but m is nearly
    # constant and misses the observed half-sum.
    c = (sim.split == 'C') & (sim.model == 'M4w') & (sim.label == LABELS[1])
    sim.loc[c, 'U_ccw'] = .39 - sim.loc[c, 'U_cw']
    result = compare(obs, sim, rotation)
    d = result['decisions'].set_index('model')
    assert d.loc['M3', 'win'] == 'fail'
    assert d.loc['M4', 'p4_control'] == 'fail'
    assert d.loc['M4w', 'wall_40'] == 'fail'
    assert d.loc['M4w', 'win'] == 'pass'
    assert result['ranking'].status.item() == 'none'


def test_rotation_and_minimum_support_do_not_reselect_parameters(runs):
    obs, sim, rotation = runs
    outside = (rotation.model == 'M3') & (rotation.split == 'B') & (rotation.front == 'other')
    rotation.loc[outside, ['median', 'status']] = [1.101, 'outside']
    rotation.loc[rotation.model == 'M4', 'valid'] = 24
    sim.loc[(sim.model == 'M4w') & (sim.k >= 25), 'C'] = np.nan
    output = compare(obs, sim, rotation)
    d = output['decisions'].set_index('model')
    assert d.loc['M3', 'rotation'] == 'fail'
    assert d.loc['M4', 'rotation'] == 'unknown'
    assert d.loc['M4w', 'status'] == 'pass'
    assert output['ranking'].models.item() == 'M4w'
    sim.loc[(sim.model == 'M4w') & (sim.k == 24), 'C'] = np.nan
    d = compare(obs, sim, rotation)['decisions'].set_index('model')
    assert d.loc['M4w', 'status'] == 'unknown'


def test_all_observations_and_replicates_required(runs):
    obs, sim, rot = runs
    assert compare(obs.iloc[:-1], sim, rot)['ranking'].status.item() == 'unknown'
    missing = compare(obs, sim.iloc[:-1], rot)['decisions'].set_index('model')
    assert missing.loc['M4w', 'status'] == 'unknown'
    sim.loc[sim.model == 'M0', 'C'] = 0.
    assert compare(obs, sim, rot)['ranking'].status.item() == 'unknown'
    with pytest.raises(ValueError, match='Duplicate'):
        compare(obs, pd.concat([sim, sim.tail(1)]), rot)
