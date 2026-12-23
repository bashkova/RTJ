"""Numerical checks of the ID decomposition of the signed line current."""
import numpy as np
from numpy.testing import assert_allclose

from rtj.collective.flux_pairs import by_id, moments, parts
from rtj.collective.particle_fields import particles


def test_rebuild_each_spin_with_gaps_and_mirror():
    t = np.arange(60)[:, None]*.2
    sign = np.array([1, -1, -1, 1])
    angle = t * sign * .3
    r = np.array([17., 4., 17., 7.]) + np.sin(t)
    p = np.stack((r*np.cos(angle), r*np.sin(angle)), axis=-1)
    valid = np.ones(p.shape[:2], bool)
    links = valid.copy()
    valid[8:11, 0] = False
    links[17, 1] = False
    p[24, 3] = np.nan
    f = particles(p, valid, sign, links)
    a = by_id(p, valid, sign, links, f['r'])
    for j, s in enumerate(f['signs']):
        wall = (17.565-f['r'] < .25*4.87)
        expected = np.stack((f['dn'][j], f['n_link'][j]*wall, s*f['jphi'][j]), axis=-1)
        assert_allclose(a[:, sign == s].sum(axis=1), expected, atol=1e-13)
    # Both s and the physical sign of Jphi reverse on reflection.
    assert_allclose(by_id(p*[1, -1], valid, -sign, links, f['r']), a, atol=1e-13)


def test_weighted_split_equals_explicit_ordered_pairs():
    rng = np.random.default_rng(591)
    a = rng.normal(size=(19, 4, 5, 3))
    # A nonuniform resample must update the temporal mean by ID and R.
    draws = [np.arange(len(a)), rng.integers(len(a), size=len(a))]
    w = np.stack([np.bincount(d, minlength=len(a))/len(a) for d in draws])
    measured = parts(moments(a, w))
    for j, idx in enumerate(draws):
        for k, b in enumerate((a[idx], a[idx]-a[idx].mean(axis=0))):
            joint = b.sum(axis=1).reshape(-1, 3)
            x, y = joint[:, :2], joint[:, 2]
            expected = np.r_[np.mean(y*y), np.linalg.lstsq(x, y, rcond=None)[0]]
            assert_allclose(measured[k, j, :, 0], expected, atol=1e-13)
            for column, same_id in ((1, True), (2, False)):
                terms = [z.reshape(-1, 3) for z in np.moveaxis(b, 1, 0)]
                g = sum(p.T @ q for u,p in enumerate(terms) for v,q in enumerate(terms)
                        if (u == v) == same_id)
                ref = np.r_[g[2, 2]/len(y), np.linalg.solve(x.T @ x, g[:2, 2])]
                assert_allclose(measured[k, j, :, column], ref, atol=1e-13)


def test_one_robot_and_identical_robots():
    a = np.random.default_rng(498).normal(size=(30, 1, 6, 3))
    weights = np.full((1, len(a)), 1/len(a))
    single = parts(moments(a, weights))
    assert_allclose(single[..., 2], 0, atol=1e-13)
    twin = parts(moments(np.repeat(a, 2, axis=1), weights))
    assert_allclose(twin[..., 1], twin[..., 2], atol=1e-13)
    # Squared field quadruples but the two OLS coefficients are unchanged.
    assert_allclose(twin[..., 0], single[..., 0]*[4, 1, 1], atol=1e-13)
