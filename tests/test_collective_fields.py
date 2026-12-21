"""Stage 2 tests on synthetic trajectories only."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.collective.fields import fields, radial_kernels, temporal


def _run(xy, signs, radius=17.565):
    valid = np.ones(xy.shape[:2], dtype=bool)
    return fields(xy, valid, signs, valid, radius)


def test_annular_gaussian_preserves_density_and_mass():
    for radius in (3., 17.565, 18.065):
        edges = np.append(np.arange(0., radius), radius)
        area = np.pi * np.diff(edges**2)
        even, odd = radial_kernels(edges)
        assert_allclose(even.sum(axis=1), 1, atol=2e-14)
        assert_allclose(area @ even, area, rtol=2e-14)
        assert_allclose(area[:, None] * even, (area[:, None] * even).T)
        # Odd reflection attenuates normal flux next to both boundaries.
        assert np.all(np.abs(odd) <= even + 1e-14)
        assert np.all(odd.sum(axis=1)[[0, -1]] < 0.6)


def test_staggered_time_derivative_commutes_with_smoothing():
    rng = np.random.default_rng(42)
    for n in (2, 9, 60):
        x = rng.normal(size=(2, n, 5))
        assert_allclose(np.diff(temporal(x, "rho"), axis=1),
                        temporal(np.diff(x, axis=1), "jr"), atol=1e-15)


def test_two_circles_have_only_tangential_current():
    theta = np.arange(60)[:, None] * [-.1, .1]
    xy = np.stack((np.cos(theta), np.sin(theta)), axis=2)
    xy *= np.array([3.5, 17.8])[None, :, None]
    f = _run(xy, [-1, 1])
    # The outer centre is beyond 17.565 but passes the native 18 cm check.
    assert_array_equal(f['counts'].sum(axis=-1), np.ones((2, 60)))
    assert np.all(f['counts'][0, :, 3] == 1)
    assert np.all(f['counts'][1, :, 17] == 1)
    assert_allclose(f['area'][-1], np.pi * (17.565**2 - 17**2))
    assert_allclose(f['rho'] @ f['area'], 1)
    assert_allclose(f['face_flux'], 0)
    assert_allclose(f['jr_raw'], 0, atol=1e-15)
    assert_allclose(f['residual'], 0, atol=1e-15)
    assert np.isnan(f['k2']).all()
    speed = np.array([-3.5, 17.8]) * 2 * np.sin(.05) / .2
    for name in ('jphi_raw', 'jphi'):
        assert_allclose(f[name] @ f['area'], np.tile(speed[:, None], (1, 59)))


def test_multi_ring_crossings_and_tracking_source_separate():
    xy = np.zeros((6, 1, 2))
    xy[:, 0, 0] = [.5, 3.5, 1.5, np.nan, 2.5, 1.5]
    valid = np.isfinite(xy).all(2)
    links = valid.copy()
    links[-1] = False  # endpoints observed, but missing native frames
    f = fields(xy, valid, [-1], links, 3.7)
    assert_array_equal(f['face_flux'][0], [
        [0, 5, 5, 5, 0], [0, 0, -5, -5, 0], [0]*5, [0]*5, [0]*5,
    ])
    assert_allclose(f['tracking_source'][0] * f['area'], [
        [0]*4, [0]*4, [0, -5, 0, 0], [0, 0, 5, 0], [0, 5, -5, 0],
    ])
    assert_allclose(f['jr_raw'][0] @ f['area'], [15, -10, 0, 0, 0])
    assert_allclose(f['jphi_raw'], 0)
    assert_allclose(f['balance_error'], 0, atol=1e-15)
    assert np.any(abs(f['residual']) > 1e-6)
    assert np.isnan(f['k2'][1])


def test_finite_volume_norm_and_nonuniform_wall_bin():
    xy = np.zeros((64, 2, 2))
    xy[:, :, 0] = 2.3 + 1.8 * np.sin(np.arange(64)[:, None] * [.23, .14])
    f = _run(xy, [-1, 1], 4.25)
    assert_allclose(f['t_mid'], .1 + np.arange(63) * .2)
    assert_allclose(f['r'], [.5, 1.5, 2.5, 3.5, 4.125])
    assert_allclose(f['div'] @ f['area'], 0, atol=1e-14)
    for s in range(2):
        drho = np.diff(f['rho'][s], axis=0) / .2
        flux = np.array([np.interp(f['edges'], f['r'], j, left=0, right=0)
                         for j in f['jr'][s]])
        div = np.diff(flux * f['edges'] * (2 * np.pi), axis=1) / f['area']
        assert_allclose(f['residual'][s], drho + div, atol=1e-15)
        assert_allclose(f['k2'][s], np.mean((drho + div)**2) / np.var(drho))


def test_rotations_permutations_and_mirrors():
    rng = np.random.default_rng(849)
    xy = rng.normal(size=(40, 4, 2)) * 2
    xy[1] = -xy[0]  # exactly zero midpoint
    spin = np.array([1, 1, -1, 1])
    original = _run(xy, spin)
    c, s = np.cos(.46), np.sin(.46)
    idx = np.array([1, 3, 0, 2])
    rotated = _run(xy[:, idx] @ [[c, -s], [s, c]], spin[idx])
    mirror = _run(xy * [-1, 1], -spin)
    for key in ('counts', 'rho', 'jr', 'jphi', 'jr_raw', 'jphi_raw',
                'div', 'dt_rho', 'residual', 'k2', 'face_flux', 'tracking_source'):
        parity = -1 if key in ('jphi', 'jphi_raw') else 1
        assert_allclose(rotated[key], original[key], atol=2e-14)
        assert_allclose(mirror[key], parity * original[key][::-1], atol=2e-14)
