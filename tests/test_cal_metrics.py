"""Analytic and synthetic checks of contact calibration statistics."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from rtj.collective.agent_data import Stage
from rtj.collective.geometry import D, spatial_stats
from rtj.contact.cal_metrics import measure
from rtj.contact.steps import DT, _front


def _stage(t, spin):
    n = len(spin)
    valid = np.ones((t, n), dtype=bool)
    links = valid.copy()
    links[0] = False
    angle = np.arange(t)[:, None] * DT * np.array(spin)
    return Stage(1, n, 'synthetic', np.arange(n), 17.565,
                 np.zeros((t, n, 2)), valid, np.array(spin), links, angle)


def test_five_step_episode_includes_first_four_steps_and_switches_neighbour():
    s = _stage(6, [1, -1, 1])
    s.pos[:, 0, 0] = [0., .1, .2, .5, .7, 1.]
    s.pos[:, 1, 0] = [D, D, D, 12, 12, 12]
    s.pos[:, 2, 0] = [-D, -12, -12, -4, -4, -4]
    m = measure(s, s.pos, s.angle)
    assert (m['valid_steps'], m['contact_steps'], m['long_steps']) == (15, 10, 5)
    assert (m['episodes'], m['long_episodes']) == (3, 1)
    assert_allclose([m['contact'], m['long_contact'], m['speed'], m['omega']],
                    [2/3, 1/3, 1., 1.])
    # Only the initial frame has a connected group of three, with no triangle.
    assert m['p4'] == 1/6
    s.links[3, 0] = False
    m = measure(s, s.pos, s.angle)
    assert (m['valid_steps'], m['contact_steps'], m['episodes']) == (14, 9, 4)
    assert m['long_episodes'] == m['long_steps'] == 0
    assert np.isnan(m['speed'])


def test_boundary_no_support_and_invalid_points():
    s = _stage(3, [1, -1])
    s.pos[:, 1, 0] = D * 1.10
    s.valid[1, 1] = False
    s.pos[1, 1] = np.nan
    m = measure(s, s.pos, s.angle)
    assert m['valid_steps'] == 2 and m['contact_steps'] == 0
    assert np.isnan(m['omega']) and np.isnan(m['speed'])
    s.links[:] = False
    m = measure(s, s.pos, s.angle)
    assert np.isnan(m['contact']) and np.isnan(m['long_contact'])
    assert m['p4'] == 0
    s.valid[1, 1] = True
    with pytest.raises(ValueError, match='Nonfinite'):
        measure(s, s.pos, s.angle)


def test_observed_angle_wrap_and_continuous_rollout():
    s = _stage(2, [1, -1])
    s.pos[:, 1, 0] = D
    s.angle[0] = [3., -3.]
    s.angle[1] = [-3., 3.]
    assert_allclose(measure(s, s.pos, s.angle)['omega'], (2*np.pi - 6.)/DT)
    assert_allclose(measure(s, s.pos, s.angle.copy(), wrapped=True)['omega'],
                    (2*np.pi - 6.)/DT)
    assert measure(s, s.pos, -s.angle)['omega'] == 6./DT


def test_wall_ratios_by_robot_both_front_types_and_free_support():
    s = _stage(56, [1, 1, -1])
    phi = np.tile([0., 1., -1.], (56, 1))
    phi[51:53] = [0., .30, 1.]
    phi[53:55] = [0., 1., .30]
    phi[55] = [0., .22, .30]  # mixed ahead for ID 0
    s.pos = 17. * np.stack((np.cos(phi), np.sin(phi)), axis=2)
    s.angle[51:, 0] = s.angle[50, 0] + np.arange(1, 6) * DT * .8
    s.angle[:, 2] *= .05  # too slow to serve as a reference
    m = measure(s, s.pos, s.angle)
    assert m['r_same_count'] == 2
    assert m['r_other_count'] == 3  # also ID 1 on the final step
    assert_allclose([m['r_same_sum'], m['r_other_sum']], [1.6, 2.6])
    s.links[2, 0] = False  # 49 free steps left
    m = measure(s, s.pos, s.angle)
    assert (m['r_same_count'], m['r_other_count']) == (0, 1)


def test_simulated_masks_match_reference_geometry_and_stage1_wall_steps():
    rng = np.random.default_rng(1347)
    s = _stage(280, [1, -1] * 5)
    phi = rng.uniform(-np.pi, np.pi, size=s.valid.shape)
    s.pos = 17. * np.stack((np.cos(phi), np.sin(phi)), axis=2)
    s.valid &= rng.random(s.valid.shape) > .04
    s.links[1:] &= s.valid[1:] & s.valid[:-1]
    s.links &= rng.random(s.valid.shape) > .1
    s.angle += rng.normal(0., .02, s.angle.shape)
    m = measure(s, s.pos, s.angle)
    scalar, _ = spatial_stats(s.pos, s.valid, None, 0.)
    assert_allclose(m['p4'], np.average(scalar['P4', 'share_ge3'], weights=s.valid.sum(1)))
    wall = np.linalg.norm(s.pos, axis=-1) > s.radius - .25*D
    contact, _, category, _ = _front(s.pos, s.valid, wall, s.spin, s.ids)
    omega = np.diff(s.angle, axis=0, prepend=s.angle[:1]) / DT
    assert m['contact_steps'] == (contact & s.links).sum()
    assert_allclose(m['omega'], (omega*s.spin)[contact & s.links].mean())
    for kind in ('same', 'other'):
        ratios = []
        for i in range(s.n):
            free = omega[s.links[:, i] & wall[:, i] & ~contact[:, i], i]
            if len(free) >= 50 and abs(free.mean()) >= .1:
                used = s.links[:, i] & (category[:, i] == kind)
                ratios.extend(omega[used, i] / free.mean())
        assert m[f'r_{kind}_count'] == len(ratios) > 0
        assert_allclose(m[f'r_{kind}_sum'], sum(ratios))
