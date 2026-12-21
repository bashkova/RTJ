"""Numerical gate for reflected kernels, before any experimental v2 run."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from rtj.collective.particle_fields import kernels, particles

L = 17.565


def example(mode):
    t = np.arange(201)*.2
    a = .35*t[:, None]*np.array([-1., 1.])
    if mode == 'centre':
        r = 2*np.sin(t[:, None]*[1.4, 1.65])
    elif mode == 'wall':
        r = L - np.abs(2*np.cos(t[:, None]*[.7, 1.2]))
    else:
        r = 9+3.1*np.cos(t[:, None]*[1.4, 1.8])
    return np.stack((r*np.cos(a),r*np.sin(a)),axis=2)


def solve(x, signs=(-1,1)):
    valid = np.ones(x.shape[:2], bool)
    return particles(x, valid, signs, valid)


@pytest.mark.parametrize('mode', ['centre','wall','interior'])
def test_synthetic_balance_below_one_percent(mode):
    f = solve(example(mode))
    print(mode, 'Q_cert', f['k2'])
    assert np.all(f['k2'] < .01)
    assert_allclose(f['dt_cert'], f['dt_all'], atol=1e-13)
    assert_allclose(f['source'], 0)
    assert_allclose(f['residual'], f['dt_cert']+f['div'])


def test_reflected_kernel_mass_and_derivative():
    r = np.linspace(0, L, 5001)
    x = np.array([0., .2, 8.5, 17., L, 17.95])
    even, odd, de, do, dde = kernels(r, x, L)
    assert_allclose(np.trapezoid(even, r, axis=1), 1., atol=1e-12)
    assert_allclose(odd[:, [0,-1]], 0., atol=1e-14)
    assert_allclose(de[:, [0,-1]], 0., atol=1e-14)
    h = 1e-5
    a, b = kernels(r, x+h, L), kernels(r, x-h, L)
    assert_allclose((a[0]-b[0])/(2*h), -do, atol=2e-10)
    assert_allclose((a[3]-b[3])/(2*h), -dde, atol=2e-10)


def test_gaps_preserve_independent_source_budget():
    x = example('wall')
    v = np.ones(x.shape[:2], bool)
    v[45:65, 0] = False
    links = v.copy()
    links[110, 1] = False  # an intermediate frame missing between valid endpoints
    x[~v] = np.nan
    f = particles(x, v, [-1, 1], links)
    assert_allclose(f['dt_all'], f['dt_cert']+f['source'], atol=1e-13)
    assert_allclose(f['dt_all_raw'], f['dt_cert_raw']+f['source_raw'], atol=1e-13)
    assert np.all(np.abs(f['source']).max((1,2)) > 0.)
    assert np.all(f['k2'] < .01)
    assert np.max(abs(f['dt_all']+f['div'])) > .01


def test_superposition_mirror_and_position_invariance():
    x = example('interior')
    a = solve(x)
    b = solve(x[:, ::-1] @ [[0.,1.], [-1.,0.]], (1,-1))
    c = solve(x * [-1,1], (1,-1))
    d = solve(np.tile(x, (1,2,1)), (-1,1,-1,1))
    for k in ('n','n_link','phi','jphi','dn','ddn','dt_cert','source','div','residual'):
        assert_allclose(b[k], a[k], atol=1e-13)
        assert_allclose(c[k][::-1], a[k]*(-1 if k=='jphi' else 1), atol=1e-13)
        assert_allclose(d[k], a[k]*2, atol=1e-13)
    assert a['phi'].shape[1]+1 == a['n'].shape[1]


def test_constant_radius_has_no_radial_velocity():
    x = np.ones((120, 2, 2))
    x[:, :, 0] = [[4.,9.]]
    y = solve(x)
    assert_allclose(y['phi'],0.)
    assert_allclose(y['jphi'],0.)
    assert np.isnan(y['k2']).all()
