"""No tracks or fitted values: analytic contacts and synthetic rigid discs."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from rtj.collective.agent_physics import rollout as previous
from rtj.contact.physics import rollout


D, L, DT = 4.87, 17.565, .2
R = D / 2


def _scene(n=40, steps=20):
    rng = np.random.default_rng(719)
    spin = np.where(np.arange(n) % 2, 1, -1)
    theta = rng.uniform(-np.pi, np.pi, n)
    initial = L * np.sqrt(rng.random((n, 1))) * np.column_stack((np.cos(theta), np.sin(theta)))
    params = np.tile([.3, 2., .8, 0., .45], (n, 1))
    params[:, 3] = 2.8 * spin
    phase = rng.uniform(-np.pi, np.pi, n)
    return initial, spin, L, params, phase, rng.normal(size=(steps, n, 3))


def test_zero_parameters_match_accepted_m0_byte_for_byte():
    args = _scene()
    reference, peak = previous(*args, 0., 0., 0.)
    baseline = rollout(*args)
    assert baseline.peak == peak > 1
    assert reference.tobytes() == baseline.pos.tobytes()
    for model in ('M3', 'M4', 'M4w'):
        run = rollout(*args, model, 0., trace=True)
        assert peak == run.peak
        for key in ('pos', 'angle', 'omega'):
            assert getattr(run, key).tobytes() == getattr(baseline, key).tobytes()
        if model != 'M3':
            assert run.n_slips > 0
            assert run.max_error == 0.
            assert run.slips[:, 3].tobytes() == run.slips[:, 4].tobytes()


def test_no_neighbour_or_wall_preserves_free_motion_in_all_models():
    args = list(_scene(n=2, steps=8))
    args[0] = [[-6., 0.], [6., 0.]]
    baseline = rollout(*args)
    for model in ('M3', 'M4', 'M4w'):
        run = rollout(*args, model, 1., trace=True)
        assert run.pos.tobytes() == baseline.pos.tobytes()
        assert run.angle.tobytes() == baseline.angle.tobytes()
        assert run.slips.shape == (0, 5)
        assert run.ssq_before == run.ssq_after == run.n_slips == 0
        assert np.isnan(run.min_before) and np.isnan(run.max_after)


@pytest.mark.parametrize('tau0', [.5, 1., 2.])
def test_m3_only_scales_deterministic_drive_and_saturates(tau0):
    steps = 12
    params = np.tile([.1, 1., 2., 0., 0.], (2, 1))
    noise = np.tile([.5, -.8, 0.], (steps, 2, 1))
    run = rollout([[0, 0], [5.1, 0]], [-1, -1], L, params, [0, 0], noise, 'M3', .7, tau0)
    factor = 1. - .7 * np.minimum(np.arange(steps * 10) * .02 / tau0, 1.)
    velocity = np.zeros(2)
    for t, f in enumerate(factor.reshape(steps, 10).mean(axis=1)):
        velocity = .1 * velocity + f * np.array([1., -2.]) + [.5, .8]
        assert_allclose((run.pos[t + 1, 0] - run.pos[t, 0]) / DT, velocity, atol=1e-13)
    assert (run.omega == 0.).all()


def test_m3_keeps_contact_age_when_neighbour_switches():
    start = [[0, 0], [-5.15, 0], [5.45, 0]]
    params = np.zeros((3, 5))
    params[0, 2] = 1.
    noise = np.zeros((1, 3, 3))
    noise[0, 1:, 0] = -2.
    run = rollout(start, [1] * 3, L, params, [0] * 3, noise, 'M3', 1.)
    d = np.linalg.norm(run.pos[:, 1:] - run.pos[:, :1], axis=2)
    np.testing.assert_array_equal(d < 1.10 * D, [[True, False], [False, True]])
    assert_allclose(run.pos[1, 0, 1], DT * (1. - .09))


def test_m3_restarts_after_free_substep():
    params = np.zeros((2, 5))
    params[0, 2] = 1.
    noise = np.zeros((3, 2, 3))
    noise[:, 1, 0] = [3., -3., 0.]
    run = rollout([[0, 0], [5.25, 0]], [1] * 2, L, params, [0] * 2, noise, 'M3', 1.)
    # Free until substep 19, then age 0 at substep 19, age .02 at substep 20.
    assert_allclose(run.pos[3, 0, 1] - run.pos[2, 0, 1], DT * (1. - .11))


@pytest.mark.parametrize('mu', [.02, .5, 1.])
def test_m4_single_physical_contact_and_angular_feedback(mu):
    params = [[0, -1., 1., 2., .5], [0, 1., -1., 2., .5]]
    args = ([1, 1], L, params, [0, 0], np.zeros((2, 2, 3)))
    run = rollout([[-R, 0], [R, 0]], *args, 'M4', mu, trace=True)
    s = 2. + 4. * R
    delta = mu * s / 4
    assert_allclose(run.slips, [[0, 1, 0, s, (1. - mu) * s]], atol=1e-13)
    assert_allclose((run.pos[1] - run.pos[0]) / DT, [[-1., 1. - delta], [1., -1. + delta]])
    assert_allclose(run.omega[0], 2. - delta / R)
    assert_allclose(run.omega[1], 2. - .5 * delta / R)
    assert_allclose(np.diff(run.angle, axis=0), DT * run.omega)
    near = rollout([[-R, 0], [R + 1e-6, 0]], *args, 'M4', mu)
    assert near.n_slips == 0  # Below 1.10 D but outside the hard-disc tolerance.


def test_m4w_stationary_surface_only_in_wall_variant():
    args = ([[L, 0]], [1], L, [[0, -2., 1., 2., 0]], [0], np.zeros((1, 1, 3)))
    assert rollout(*args, 'M4', 1.).n_slips == 0
    run = rollout(*args, 'M4w', 1., trace=True)
    s = 1. + 2. * R
    assert_allclose(run.slips, [[0, 0, -1, s, 0.]], atol=1e-13)
    assert_allclose((run.pos[1, 0] - run.pos[0, 0]) / DT, [-2., 1. - s / 2])
    assert_allclose(run.omega[0], 2. - s / (2 * R))


@pytest.mark.parametrize('wall', [False, True])
def test_nonsymmetric_simultaneous_contacts_match_dense_minimum_norm(wall):
    # Edges share a disc and have nonorthogonal rows. Separating normal
    # velocities ensure one correction, with no subsequent projection.
    if wall:
        p = np.array([[L, 0], [L - R, np.sqrt(3) * R]])
        z = np.array([[-2., .4, .9], [-5., 2.4, -.2]])
        edges = [(0, -1), (1, 0)]
    else:
        p = np.array([[0, 0], [D, 0], [-R, np.sqrt(3) * R]])
        z = np.array([[0, .4, 1.], [4., -.8, .2], [-3., 2., .5]])
        edges = [(1, 0), (2, 0)]
    n = len(p)
    b = np.zeros((len(edges), n, 3))
    for k, (i, j) in enumerate(edges):
        normal = p[i] / L if j == -1 else (p[j] - p[i]) / D
        tangent = np.array([-normal[1], normal[0]])
        b[k, i] = [*tangent, 1.]
        if j != -1:
            b[k, j] = [*(-tangent), 1.]
    b = b.reshape(len(edges), -1)
    assert abs(b[0] @ b[1]) > .1
    mu = .63
    correction = np.linalg.lstsq(b, -mu * (b @ z.ravel()), rcond=None)[0]
    expected = z + correction.reshape(n, 3)
    params = np.zeros((n, 5))
    params[:, 1:4] = z / [1., 1., R]
    run = rollout(p, np.ones(n), L, params, np.zeros(n), np.zeros((1, n, 3)),
                  'M4w' if wall else 'M4', mu, trace=True)
    assert_allclose(run.slips[:, 1:3], edges)
    assert_allclose(run.slips[:, 3], b @ z.ravel())
    assert_allclose(run.slips[:, 4], b @ expected.ravel())
    assert_allclose((run.pos[1] - run.pos[0]) / DT, expected[:, :2], atol=1e-12)
    assert_allclose(R * run.omega[0], expected[:, 2], atol=1e-12)


def test_slip_ledger_matches_dense_trace_and_projection():
    args = _scene()
    mu = .2
    run = rollout(*args, 'M4w', mu, trace=True)
    compact = rollout(*args, 'M4w', mu)
    assert compact.summary() == run.summary()
    assert compact.slips is None
    assert run.n_slips == len(run.slips) > 0
    assert (run.slips[:, 2] == -1).any() and (run.slips[:, 2] >= 0).any()
    for key, s in zip(('before', 'after'), run.slips[:, 3:].T):
        assert getattr(run, 'min_' + key) == s.min()
        assert getattr(run, 'max_' + key) == s.max()
        assert_allclose(getattr(run, 'ssq_' + key), s @ s)
    assert run.max_error < 1e-10
    assert_allclose(run.slips[:, 4], (1. - mu) * run.slips[:, 3], atol=1e-10)
    i, j = np.triu_indices(40, 1)
    assert np.min(np.linalg.norm(run.pos[:, i] - run.pos[:, j], axis=2)) >= D - 1e-8
    assert np.max(np.linalg.norm(run.pos, axis=2)) <= L + 1e-8
    assert_allclose(np.diff(run.angle, axis=0) / DT, run.omega, atol=1e-12)


def test_invalid_arguments_rejected_before_native_call():
    args = _scene(2)
    for options in (('M1',), ('M0', .1), ('M3', -.2), ('M4', 1.01), ('M3', .4, 0.)):
        with pytest.raises(ValueError):
            rollout(*args, *options)
    with pytest.raises(ValueError, match='spin'):
        rollout(args[0], [1, 0], *args[2:])
