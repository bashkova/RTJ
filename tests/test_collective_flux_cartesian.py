"""Tests of secondary Cartesian maps using synthetic positions only."""
import numpy as np
from numpy.testing import assert_allclose

from rtj.collective.flux_cartesian import build, _maps
from rtj.collective.fields import temporal


def test_wall_and_axis_density_and_output(tmp_path):
    pos = np.tile([[[0., 0.], [17.8, 0.]]], (65, 1, 1))
    valid = np.ones(pos.shape[:2], bool)
    rows = build(pos, valid, [-1, 1], valid, 17.565, 'toy', tmp_path)
    with np.load(tmp_path / 'maps/toy.npz', allow_pickle=False) as f:
        x, y = f['x'], f['y']
        assert np.all(x*x + y*y <= 17.565**2)
        assert np.all((x % 2 == 0) & (y % 2 == 0))
        assert len(rows) == 2*len(x)
        assert_allclose(f['rho'].sum(axis=-1)*4, 1., atol=1e-14)
        assert_allclose(f['jx'], 0.)
        assert_allclose(f['jy'], 0.)
        assert_allclose(f['t_mid'], .1 + np.arange(64) * .2)
        for s, centre in enumerate((0., 17.8)):
            kernel = np.exp(-.5*((x-centre)**2 + y*y)/4.87**2)
            expected = kernel / (4*kernel.sum())
            assert_allclose(f['rho'][s, -1], expected)
            assert_allclose([r['rho_cm2'] for r in rows if r['spin'] == ('cw','ccw')[s]],
                            expected)


def test_single_step_chord_and_signed_flux():
    pos = np.array([[[1., 3.]], [[2., 1.]]])
    ok = np.ones((2, 1), bool)
    f = _maps(pos, ok, [-1], ok, 18.065)
    mean = np.zeros_like(f['x'])
    for a in (.5 - np.sqrt(3)/6, .5 + np.sqrt(3)/6):
        w = np.exp(-.5*((f['x']-1-a)**2 + (f['y']-3+2*a)**2)/4.87**2)
        mean += w / (8 * w.sum())
    assert_allclose(f['jx'][0, 0], 5*mean, atol=1e-15)
    assert_allclose(f['jy'][0, 0], -10*mean, atol=1e-15)
    for name in ('rho', 'jx', 'jy'):
        assert_allclose(f[name][1], 0.)


def test_missing_samples_and_uncertified_steps_across_chunks():
    pos = np.zeros((71, 2, 2))
    pos[:, 0, 0] = np.arange(71)*.1
    pos[:, 1, 1] = -np.arange(71)*.2
    valid = np.ones((71, 2), bool)
    valid[35:42, 0] = False
    pos[35:42, 0] = np.nan
    links = valid.copy()
    links[32:36, 1] = False
    f = _maps(pos, valid, [-1, 1], links, 18.065)
    assert_allclose(4*f['rho'].sum(axis=2), temporal(valid.T, 'rho'), atol=1e-14)
    vx = np.full((1, 70), .5)
    vx[:, 34:42] = 0.
    vy = -np.ones((1, 70))
    vy[:, 31:35] = 0.
    assert_allclose(4*f['jx'][0].sum(axis=1), temporal(vx, 'jphi')[0], atol=1e-14)
    assert_allclose(4*f['jy'][1].sum(axis=1), temporal(vy, 'jphi')[0], atol=1e-14)


def test_quarter_turn_and_relabelling():
    pos = np.random.default_rng(42).normal(size=(35, 3, 2))
    valid = np.ones(pos.shape[:2], bool)
    a = _maps(pos, valid, [-1, 1, -1], valid, 17.565)
    b = _maps(pos[:, [1, 0, 2]] @ [[0., 1.], [-1., 0.]],
              valid, [1, -1, -1], valid, 17.565)
    where = dict(zip(zip(b['x'], b['y']), range(len(b['x']))))
    idx = [where[-y, x] for x, y in zip(a['x'], a['y'])]
    assert_allclose(a['rho'], b['rho'][..., idx], atol=1e-14)
    assert_allclose(a['jx'], b['jy'][..., idx], atol=1e-14)
    assert_allclose(a['jy'], -b['jx'][..., idx], atol=1e-14)
