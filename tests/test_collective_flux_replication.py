"""Reference models from the post hoc internal review."""
import numpy as np
from rtj.collective.flux_replication import coefficients, fit, stage, validation


def test_wall_removed_only_in_interior_slopes():
    g = np.array([[[1., 3., 1.], [3., 5., 4.]]]*2)
    n = 1. + g**2
    signs = np.array([-1, 1])
    radius = np.array([.5, 15., 17.])
    t = -2.*g + .75*n*(radius>16.)
    radial = -.5*g + 11.
    radial[..., -1] = -3.*g[..., -1]
    gram, count, rows = stage(dict(signs=signs, dn=g, n_link=n, phi=radial,
                                   jphi=signs[:,None,None]*t, r=radius))
    np.testing.assert_allclose(fit(gram, 2), [-2., .75])
    assert count == g.size
    for row in rows:
        np.testing.assert_allclose([row['k_mean'], row['k_fluct']], [-2., -2.])
        np.testing.assert_allclose(row['D_fluct'], (4.*.5+4.5*3.)/8.5)
        np.testing.assert_allclose(row['mean_share'], (t.mean(1)**2).mean()/(t**2).mean())


def test_whole_record_resampling_and_unequal_lengths():
    def record(n, slope):
        x = np.arange(n) + 1.
        m = np.stack((x, np.ones(n), x*slope))
        return m @ m.T
    grams = {s: record(s+2, s) for s in (1, 2, 3)}
    constant = list(coefficients(np.stack([grams[1]]*15), 1))
    np.testing.assert_allclose([constant[0][k] for k in ('coef','lo','hi')], [1.]*3)
    results = list(validation(grams, {1:3, 2:4, 3:5}))
    assert [r['held'] for r in results] == [3,3,2,2,1,1]
    x = np.r_[1.:4., 1.:5.]
    y = np.r_[1.:4., 1.:5.] * np.r_[1.,1.,1.,2.,2.,2.,2.]
    beta = x @ y / (x @ x)
    np.testing.assert_allclose(results[0]['rmse'], np.sqrt(11.)*(3.-beta))
