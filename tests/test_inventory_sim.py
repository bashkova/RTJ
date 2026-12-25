"""Synthetic-only regression tests for the unchanged stage-2 kernels."""
from dataclasses import replace

import numpy as np
import pytest

from rtj.collective.agent_data import Stage
from rtj.contact.physics import rollout
from rtj.encounters.sim import full, conditional, conditional_many


def fixture():
    # Opposite spins, initial disc gap 0.13 cm. Robot 2 has different rates.
    pos = np.tile([[-2.5, 0.], [2.5, 0.], [10., 4.]], (18, 1, 1))
    angle = np.tile([0., np.pi, .8], (len(pos), 1))
    valid = np.ones_like(angle, bool)
    links = valid.copy()
    links[0] = False
    st = Stage(1, 3, 'fake', np.array([4, 17, 8]), 17.565,
               pos, valid, np.array([1, -1, 1]), links, angle)
    profiles = {(1, int(marker)): dict(spin=s, params=[.5, 1., .07, s*(3.+j), .18],
                                      sigma=.32, sdw=.4)
                for j, (marker, s) in enumerate(zip(st.ids, st.spin))}
    return st, profiles


@pytest.mark.parametrize('mu', [None, 0., .1, .2, .3])
def test_matches_unmodified_contact_solver(mu):
    st, profiles = fixture()
    seed = [12, 72]
    batch = full(st, profiles, seed, repeats=3, mu=mu)
    assert batch.status == 'ok' and batch.pos.shape == (3, 18, 3, 2)
    draw = np.random.default_rng(seed).standard_normal((3, 17, 3, 3))
    params = [profiles[1, k]['params'] for k in st.ids]
    for r in range(3):
        model = 'M0' if mu is None else 'M4'
        expected = rollout(st.pos[0], st.spin, st.radius, params, st.angle[0],
                           draw[r] * [.32, .32, .4], model, mu or 0.)
        np.testing.assert_array_equal(batch.pos[r], expected.pos)
        np.testing.assert_array_equal(batch.angle[r], expected.angle)
    if mu == 0:
        ref = full(st, profiles, seed, repeats=3)
        np.testing.assert_array_equal(batch.pos, ref.pos)
        np.testing.assert_array_equal(batch.angle, ref.angle)


def test_initial_history_and_no_future_inputs():
    st, profiles = fixture()
    # Pose and displacement before t-5 are measured in the laboratory frame.
    # No wall or pair projection needed on the first step of this case.
    st.pos[:, 0] = [-7., 2.]
    st.pos[:, 1] = [6., 1.]
    st.angle[:, 0] = np.pi/2
    st.angle[:, 1] = -.7
    velocity = np.array([[1., 1.5], [-2., 3.]])
    rate = np.array([5., -4.5])
    st.pos[2, :2] = st.pos[3, :2] - .2 * velocity
    st.angle[2, :2] = st.angle[3, :2] - .2 * rate + 2*np.pi
    for p in profiles.values():
        p.update(sigma=0., sdw=0.)
    out = conditional(st, profiles, 8, 0, 1, 13, repeats=2)
    assert out.warm.all()
    a, s = st.angle[3, :2], st.spin[:2]
    base = np.stack([np.cos(a) - .07*s*np.sin(a),
                     np.sin(a) + .07*s*np.cos(a)], axis=1)
    w0 = np.array([3., -4.])
    np.testing.assert_allclose(out.pos[0, 1], st.pos[3, :2] + .2*(.5*velocity + base))
    np.testing.assert_allclose(out.angle[0, 1], a + .2*(w0 + .18*(rate - w0)))
    st.pos[4:] = 3.
    st.angle[4:] = 1.
    replay = conditional(st, profiles, 8, 0, 1, 13, repeats=2)
    np.testing.assert_array_equal(out.pos, replay.pos)
    np.testing.assert_array_equal(out.angle, replay.angle)


def test_batch_order_mask_and_invalid_entries():
    st, profiles = fixture()
    pos = np.stack([st.pos, st.pos + .9])
    angle = np.stack([st.angle, st.angle + .4])
    st.links[4, 2] = False
    out = conditional_many(st, profiles, pos, angle, [1, 0], [9, 5], [2, 0], [0, 1],
                           45, repeats=4, steps=7)
    assert out.status == 'ok'
    assert out.pos.shape == (8, 8, 2, 2)
    np.testing.assert_array_equal(out.warm, [[False, True], [False, False]])
    np.testing.assert_array_equal(out.pos[:4, 0], np.tile(pos[1, 4, [2, 0]], (4, 1, 1)))
    np.testing.assert_array_equal(out.pos[4:, 0], np.tile(pos[0, 0, [0, 1]], (4, 1, 1)))
    with pytest.raises(ValueError):
        conditional(st, profiles, 4, 0, 1, 13)
    with pytest.raises(ValueError):
        conditional(st, profiles, 5, 1, 1, 13)
    with pytest.raises(ValueError):
        full(st, profiles, 99, mu=-.01)
    assert full(replace(st, spin=-st.spin), profiles, 99).status == 'spin_mismatch'
    del profiles[1, 8]
    assert full(st, profiles, 51).status == 'missing_profile'
    assert conditional(st, profiles, 5, 0, 1, 33).status == 'ok'
    assert conditional(st, profiles, 5, 1, 2, 33).status == 'missing_profile'
    st.valid[0, 0] = False
    assert full(st, profiles, 51).status == 'invalid_start'
    assert conditional(st, profiles, 5, 0, 1, 33).status == 'invalid_start'
