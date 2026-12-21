"""Hard-disk angular control and post-hoc diagnostics on synthetic data only."""
import numpy as np
import pytest

from rtj.collective.angle_model import D, TAU, draw_angles, _uniform_free
from rtj.collective.angle_sensitivity import _large, _paths


def test_free_angle_union_wraps_and_overlaps():
    # Forbidden [-.5,.5], [.1,.9], and [2,3]. Free lengths 1.1 and 2*pi-3.5.
    others = np.tile([0., .5, 2.5], (12_000, 1))
    gaps = np.tile([.5, .4, .5], (len(others), 1))
    choice, ok = _uniform_free(others, gaps, np.random.default_rng(42))
    assert ok.all()
    first = (.9 <= choice) & (choice <= 2.)
    second = (3. <= choice) & (choice <= TAU - .5)
    assert (first | second).all()
    assert abs(first.mean() - 1.1 / (TAU - 2.4)) < .015


def test_preserve_radii_validity_and_disk_clearance():
    radii = np.array([[0., D, 12., np.nan, 17.8], [12., 3., 9., 7., 17.6]])
    xy, flags = draw_angles(radii, 64, np.random.default_rng(43))
    assert not flags["failed"].any()
    np.testing.assert_allclose(np.linalg.norm(xy, axis=-1),
                               np.broadcast_to(radii, xy.shape[:-1]), atol=1e-12)
    i, j = np.triu_indices(5, 1)
    assert np.nanmin(np.linalg.norm(xy[:, :, i] - xy[:, :, j], axis=-1)) >= D - 1e-10
    perm = [3, 0, 4, 2, 1]
    moved, _ = draw_angles(radii[:, perm], 64, np.random.default_rng(43))
    np.testing.assert_array_equal(moved, xy[:, :, perm])


def test_pair_obstruction_and_infeasible_multi_body_order():
    # At radius 2.5, a pair can fit, but even an equilateral triangle cannot.
    radii = np.array([[1., 2., 11.], [2.5] * 3, [0., D, 11.]])
    xy, info = draw_angles(radii, 2, np.random.default_rng(44))
    assert info["impossible"][:, 0].all()
    assert not info["impossible"][:, 1:].any()
    assert info["restarted"][:, 1].all() and info["relaxed"][:, 1].all()
    assert np.isnan(xy[:, :2]).all() and info["failed"][:, :2].all()
    assert np.isfinite(xy[:, 2]).all()
    with pytest.raises(ValueError):
        draw_angles([[-1., 4.]], 1, np.random.default_rng(45))


def test_dense_repair_and_primary_sensitivity_match():
    radii = np.tile(np.repeat([5.5, 11., 16.5], [5, 10, 15]), (12, 1))
    seed = 120130
    xy, diagnostics = draw_angles(radii, 8, np.random.default_rng(seed))
    assert diagnostics["relaxed"].any()
    assert not diagnostics["failed"].any()
    direct = _large(np.tile(radii, (8, 1)),
                    np.arctan2(xy[..., 1], xy[..., 0]).reshape(-1, 30))
    by_sweep = dict(_paths(radii, seed))
    assert list(by_sweep) == [0, 8, 32]
    np.testing.assert_array_equal(by_sweep[8], direct.reshape(8, -1))
