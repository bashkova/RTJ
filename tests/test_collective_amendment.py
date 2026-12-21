"""Small deterministic examples for the post-review stage 1 controls."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from rtj.collective.amendment import (
    DIGEST, PROTOCOL, PAIR, P2, _observations, agreement, angle_control, compare,
    frame_control, mix_rsa, peak_bounds, permutation, probabilities, totals,
)
from rtj.collective.geometry import spatial_stats

REF = np.full(PAIR.size, .01)


def test_amendment_frozen_target():
    assert sha256(PROTOCOL.read_bytes()).hexdigest() == DIGEST
    assert json.loads(PROTOCOL.read_bytes())["frozen_stage3_target"] == ["P4.share_ge3"]


def test_v1_pooled_estimator_with_tracking_loss():
    x = np.array([[[0., 0.], [5., 0.], [10., 0.]], [[0., 0.], [8., 0.], [14., 0.]]])
    ok = np.array([[True, True, True], [True, True, False]])
    a = totals(x, ok, np.array([1, 1, -1]))
    obs = _observations(a, ok, REF, np.eye(2)*2, 1/3)
    v1, profiles = spatial_stats(x, ok, np.ones((1, 2)), REF)
    assert obs[3][0] == v1["P4", "share_ge3"][0] == 3/5
    assert obs[4][0] == v1["P10", "all"][0] == 2/4
    assert obs[5][0] == .5
    assert np.isclose(obs[-3][0], 1/6)
    assert obs[-2][0] == v1["P1", "peak_height"][0]
    assert obs[-1][0] == v1["P1", "peak_position"][0]
    np.testing.assert_allclose(np.array(obs)[6:-3, 0],
                               np.r_[profiles["P1"][1][0], profiles["P2"][1][0]])


def test_mc_restart_stratification_and_incomplete_support():
    # A missing restart must not give more weight to another frame.
    raw = np.zeros((3, 3, P2.stop))
    raw[:, :, 3] = [[2., 4., 1.], [0., 6., 0.], [1., 0., 0.]]
    success = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0]], dtype=bool)
    ctl, keep = frame_control(raw, success)
    assert keep.tolist() == [True, True, False]
    assert ctl.num[3] == 1+5
    assert np.isclose(ctl.var[3], 1/3+2/2)


def test_rsa_strata_sharing_does_not_inflate_precision():
    bank = {3: (np.ones(P2.stop), np.ones(P2.stop)*.09, 100, 100)}
    spin = np.array([1, -1, 1])
    ok = np.ones((6, 3), bool)
    control = mix_rsa(bank, ok, spin)
    assert np.isclose(control.var[3], 36*.09)
    same, se, *_ = control.estimates(ok, REF, 1/3)[5]
    assert np.isclose(same, 1/3)
    assert se < 1e-8  # exact conditional expectation, covariance cancels


def test_angle_support_and_fixed_observables():
    x = np.array([[[1., 0.], [-1., 0.], [-15., 0.]],
                  [[4., 0.], [-9., 0.], [17.6, 0.]]])
    ok = np.ones((2, 3), bool)
    spin = np.array([1, 1, -1])
    control, keep, info = angle_control(x, ok, spin, 42, repeats=4)
    assert info["out_of_arena"] == 1
    assert info["failed"] == info["impossible"] == 4
    assert info["lost_positions"] == 3
    assert info["dropped_frames"] == 1
    assert np.isclose(info["share_ge3_max"]-info["share_ge3_min"], .5)
    exact = totals(x[keep], ok[keep], spin)[0]
    np.testing.assert_allclose(control.num[:2], exact[:2])
    np.testing.assert_allclose(control.num[P2], exact[P2])


def test_sign_permutation_on_whole_contact_graph():
    # All three pairs in contact, one same-sign pair for every permutation.
    x = np.array([[[0., 0.], [5., 0.], [2.5, 4.3]]])
    spin = np.array([1, -1, 1])
    ok = np.ones((1, 3), bool)
    expected = probabilities(spin, ok)[0]
    mean, se, *_ = permutation(x, ok, spin, 18, draws=40)
    assert np.isclose(mean, expected) and se < 1e-10
    assert np.isnan(permutation(x*4, ok, spin, 18, draws=40)).all()


def test_peak_is_from_pooled_g_and_includes_ties():
    g = np.zeros(PAIR.size)
    g[2:4] = 2.
    g[8] = 8.  # outside first shell
    high, loc = peak_bounds(g, np.zeros_like(g))
    assert high[0] == 2. and loc[0] == PAIR[2]
    assert loc[2:] == (PAIR[2], PAIR[3])


def test_endpoint_equality_and_incomplete_support_prevent_agreement():
    def row(high):
        return compare(("P4", "share_ge3", np.nan), (.3, .2, .4),
                       (.1, .05, 0., high), "angles")
    assert row(.2)["direction_mean"] == 1
    assert row(.2)["direction"] == 0
    data = pd.DataFrame([dict(row(.19), N=10, series=s, full_support=s != 2)
                         for s in (1, 2, 3)])
    assert agreement(data).common_direction.iloc[0] == 0
    data["full_support"] = True
    assert agreement(data).common_direction.iloc[0] == 1
    zero = compare(("P4", "share_ge3", np.nan), (0., 0., .1), (0., 0., 0., 0.), "rsa")
    assert np.isnan(zero["ratio"])
