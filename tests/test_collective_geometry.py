"""Small swarms with analytic order parameters, independent of recording files."""
import numpy as np
from numpy.testing import assert_allclose

from rtj.collective.geometry import D, RADIAL_EDGES, geometry, spatial_stats

REF = np.full(62, .01)


def sample(pos, spin, valid=None, weights=None):
    if valid is None:
        valid = np.ones(pos.shape[:2], dtype=bool)
    if weights is None:
        weights = np.ones((3, len(pos)))
    rows, curves = geometry(pos, valid, spin, weights, REF)
    return {(r['param'], r['subgroup']): r for r in rows}, curves


def test_chain_and_isolated_robot():
    pos = np.array([[[0., 0.], [D, 0.], [2 * D, 0.], [17.1, 0.]]])
    rows, curves = sample(pos, [1, 1, -1, -1])
    assert_allclose(rows['P1', 'peak_height']['value'], 2 / (6 * .01))
    assert_allclose(rows['P1', 'peak_position']['value'], 1.025)
    assert_allclose(rows['P2', 'mean_radius']['value'], (3 * D + 17.1) / 4)
    assert_allclose(rows['P3', 'all']['value'], 1 / 4)
    assert_allclose(rows['P4', 'mean_size']['value'], (3 * 3 + 1) / 4)
    assert_allclose(rows['P4', 'share_ge3']['value'], 3 / 4)
    # Of two edges one is same-spin. Randomly assigning two labels of each
    # type gives equality probability 2/6 for either edge.
    assert_allclose(rows['P5', 'all']['value'], .5 - 2 / 6, atol=.035)
    assert_allclose(rows['P10', 'all']['value'], 2 / 6)
    g = np.array([r['value'] for r in curves if r['param'] == 'P1'])
    assert_allclose(g @ REF, 1.)
    rho = np.array([r['value'] for r in curves if r['param'] == 'P2'])
    mass = rho * np.pi * np.diff(RADIAL_EDGES**2)
    assert_allclose(mass, np.isin(np.arange(18), [0, 4, 9, 17]) / 4)
    for row in list(rows.values()) + curves:
        assert_allclose([row['lo'], row['hi']], row['value'])
        assert row['n_frames'] == 1


def test_masked_vertex_and_weighted_pair_denominators():
    pos = np.array([[[0., 0.], [D, 0.], [2 * D, 0.]]] * 3)
    valid = np.array([[True, True, True], [True, False, True], [False] * 3])
    rows, _ = sample(pos, [1, 1, 1], valid, np.eye(3))
    # Frame 0 contains a chain of three. Frame 1 has two isolated vertices.
    # The fully invalid frame contributes no zeros to the bootstrap interval.
    assert_allclose(rows['P4', 'mean_size']['value'], 11 / 5)
    assert_allclose(rows['P4', 'share_ge3']['value'], 3 / 5)
    assert_allclose(rows['P5', 'all']['value'], 0.)
    assert rows['P5', 'all']['n_frames'] == 1
    assert rows['P10', 'all']['n_frames'] == 2
    assert_allclose(rows['P10', 'all']['value'], 2 / 4)
    assert_allclose(rows['P10', 'all']['lo'], .025 * 2 / 3)
    assert_allclose(rows['P10', 'all']['hi'], .975 * 2 / 3)
    assert_allclose(rows['P1', 'peak_height']['value'], 2 / (4 * .01))


def test_single_robot_and_open_boundaries():
    pos = np.array([[[17.565 - D / 4, 0.]], [[18., 0.]]])
    rows, _ = sample(pos, [-1])
    assert_allclose(rows['P3', 'all']['value'], .5)
    assert_allclose(rows['P4', 'mean_size']['value'], 1.)
    for key in [('P1', 'peak_height'), ('P1', 'peak_position'),
                ('P5', 'all'), ('P10', 'all')]:
        assert np.isnan(rows[key]['value'])
        assert rows[key]['n_frames'] == 0
    pos = np.array([[[0., 0.], [1.10 * D, 0.]]])
    rows, _ = sample(pos, [-1, 1])
    assert rows['P10', 'all']['value'] == 0.
    assert np.isnan(rows['P5', 'all']['value'])


def test_histogram_uses_all_pairs_and_peak_ties_choose_left():
    pos = np.array([[[0., 0.], [d * D, 0.]] for d in (1., 1.05, 1.3, 5.)])
    valid = np.ones((4, 2), dtype=bool)
    point, profile = spatial_stats(pos, valid, None, REF)
    assert_allclose(point['P1', 'peak_position'], [1.025, 1.075, np.nan, np.nan])
    assert_allclose(point['P1', 'peak_height'], [100., 100., 0., 0.])
    assert_allclose(profile['P1'][1] @ REF, [1., 1., 1., 0.])
    rows, _ = sample(pos, [1, 1])
    assert_allclose(rows['P1', 'peak_height']['value'], 25.)
    assert_allclose(rows['P1', 'peak_position']['value'], 1.025)


def test_rotation_reflection_and_renumbering():
    # The first frame has four equal radii. A mere ID-based tie-break would
    # affect the finite permutation estimate of P5.
    r = D / np.sqrt(2)
    pos = np.array([[[r, 0.], [0., r], [-r, 0.], [0., -r]],
                    [[-8., 1.], [-3., 1.], [4., 0.], [-8., 6.]],
                    [[-8., 1.], [-3., 1.], [2., 1.], [-8., 6.]]])
    signs = np.array([1, 1, -1, -1])
    order = np.array([3, 2, 0, 1])
    base, curves = sample(pos, signs, weights=np.eye(3))
    angle = .76
    c, s = np.cos(angle), np.sin(angle)
    for side in (-1, 1):
        q = (pos[:, order] @ [[c, -s], [s, c]]) * [1, side]
        rows, new_curves = sample(q, side * signs[order], weights=np.eye(3))
        for key in base:
            for field in base[key].keys() - {'param', 'subgroup'}:
                assert_allclose(base[key][field], rows[key][field], atol=1e-10)
        for field in ['x', 'value', 'lo', 'hi', 'n_frames']:
            assert_allclose([r[field] for r in curves], [r[field] for r in new_curves])
