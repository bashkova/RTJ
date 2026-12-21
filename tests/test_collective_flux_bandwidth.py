"""Spatial smoothing and diagnostic refits for the stage 2 review."""
import numpy as np
from numpy.testing import assert_allclose

from rtj.collective.flux_bandwidth import (
    BANDWIDTHS, LENGTH, reflected, measured, moments, fit, evaluate
)
from rtj.collective.particle_fields import particles


def test_bandwidth_kernel_mass_boundaries_and_gradient():
    grid = np.linspace(0., LENGTH, 6001)
    x = np.array([0., .1, 8.5, 17.4, LENGTH, 17.98])
    for sigma in BANDWIDTHS:
        even, odd, grad = reflected(grid, x, sigma)
        assert_allclose(np.trapezoid(even, grid, axis=1), 1., atol=1e-12, rtol=0.)
        assert_allclose(odd[:, [0, -1]], 0., atol=1e-14)
        assert_allclose(grad[:, [0, -1]], 0., atol=1e-14)
        step = 1e-5
        plus, minus = [reflected(grid+u, x, sigma)[0] for u in (step, -step)]
        assert_allclose((plus-minus)/(2*step), grad, atol=1e-10)


def test_one_cm_matches_v2_on_gappy_tracks():
    t = np.arange(111)[:, None]*.2
    r = 9+8.8*np.cos(t*[1., .9])
    a = t*np.array([-.65, .35])
    pos = np.stack((r*np.cos(a), r*np.sin(a)), axis=-1)
    valid = np.ones(r.shape, bool)
    links = valid.copy()
    valid[6:10, 0] = False
    links[48, 1] = False
    spin = np.array([-1, 1])
    ref = particles(pos, valid, spin, links)
    for k, result in measured(pos, valid, spin, links, 1.).items():
        assert_allclose(result, ref[k], atol=1e-13, rtol=0.)


def test_bandwidth_fluctuations_recentred_for_every_resample():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 15, 8, 5))
    sample = rng.integers(15, size=15)
    w = np.vstack((np.ones(15), np.bincount(sample, minlength=15)))/15
    a = moments(z, w)
    for i, index in enumerate((np.arange(15), sample)):
        y = z[:, index]
        for tag, values in [('full', y), ('fluct', y-y.mean(1, keepdims=True))]:
            x = values.reshape(2, -1, 5)
            assert_allclose(a[tag][i], x.transpose(0, 2, 1) @ x / x.shape[1], atol=1e-14)


def test_bandwidth_recover_coefficients_and_nonnegative_control():
    rng = np.random.default_rng(31)
    z = rng.normal(size=(400, 5))
    z[:, 0] = -z[:, 1]
    z[:, 3] = .21*z[:, 0]
    z[:, 4] = -.45*z[:, 1] + .58*z[:, 2]
    gram = z.T @ z / len(z)
    assert_allclose(fit(gram), [.21, .21, -.45, .58], atol=1e-13)
    for row in evaluate(gram, np.stack([gram]*5)):
        assert_allclose(row['gain_pct'], 100., atol=1e-5)
    z[:, 3] *= -1
    for row in evaluate(z.T @ z/len(z), np.stack([gram]*5)):
        assert row['D_signed'] < 0 and row['D_nonneg'] == 0 and row['gain_pct'] == 0
