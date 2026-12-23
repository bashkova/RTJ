"""P7 wall comparisons on synthetic tracks only."""
import numpy as np
from rtj.collective.wall_comparison import isolated, pooled, summarize, Steps


def test_wall_velocity_direction_and_reflection():
    t = np.arange(6)
    phi = np.column_stack((-.03*t, np.pi+.02*t))
    x = 17*np.stack((np.cos(phi), np.sin(phi)), axis=2)
    ok = np.ones_like(phi, bool)
    signs = np.array([-1, 1])
    ids = [1, 3]
    weights = np.eye(6)
    result = isolated(x, ok, signs, ok, ids, weights)
    mirror = isolated(x*[1, -1], ok, -signs, ok, ids, weights)
    assert result['cw'].ids == {1}
    assert result['ccw'].ids == {3}
    assert result['cw'].frames == 5
    assert np.isnan(result['cw'].means()[1]).all()  # no step at first sample
    expected = 17*np.sin(.03)/.2
    np.testing.assert_allclose(result['cw'].means()[0],
                               [-expected, expected, 2*17*np.sin(.015)/.2, 1.])
    np.testing.assert_allclose(mirror['ccw'].means()[0],
                               result['cw'].means()[0]*[-1, 1, 1, 1])


def test_classification_requires_complete_endpoints_and_valid_focal_link():
    x = np.zeros((8, 2, 2))
    x[:, 0, 0] = 17.
    x[1, 1, 0] = 12.  # excludes links ending at 1 and 2
    ok = np.ones((8, 2), bool)
    ok[4, 1] = False  # excludes 4 and 5
    links = ok.copy()
    links[6, 0] = False
    result = isolated(x, ok, np.array([1,-1]), links, [3, 7], np.eye(8))
    np.testing.assert_array_equal(result['ccw'].sums[1:, 0], [0,0,0,1,0,0,0,1])
    assert not result['cw'].ids
    assert np.isnan(result['cw'].means()).all()
    assert result['ccw'].means()[0, 3] == 0.  # zero speed does not count as aligned


def test_pool_steps_then_difference_on_joint_support():
    def group(x, count, ids):
        sums = np.outer(count, [1, x, x, x, 1])
        return Steps(sums, int(count[0]), frozenset(ids), int(bool(ids)))
    a = group(1., [2,0,2,2], [4])
    b = group(4., [1,0,1,0], [4])
    missing = group(0., [0,0,0,0], [])
    large = group(3., [1,1,1,0], [4])
    assert pooled([a,b]).means()[0, 0] == 2.
    _, diff = summarize(1, 'ccw', {2: a, 3: b, 4: missing, 5: missing, 30: large})
    assert diff[0]['n_shared'] == 1
    assert diff[0]['n_boot'] == 1
    assert diff[0]['delta_30_minus_small'] == 1.
    assert diff[0]['lo'] == 1. == diff[0]['hi']
