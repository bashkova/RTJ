"""Artificial trajectories only. No growth archives are opened."""

import numpy as np
import pytest

from rtj.contact.own10 import _profile
from rtj.encounters import profiles as pr


def _record(frames=301, seed=18, n=1, shift=0.):
    rng = np.random.default_rng(seed)
    t = np.arange(frames) / pr.FPS
    # Deliberately pass the native sign convention to the reader.
    angles = np.repeat(((-2. * t + np.pi) % (2 * np.pi) - np.pi)[:, None], n, axis=1)
    pos = np.cumsum(rng.normal(scale=.008, size=(frames, n, 2)), axis=0)
    pos[:, 0, 0] += shift
    if n > 1:
        pos[:, 1:, 0] += 11.
    return list(range(10, 10 + n)), pos, angles, 50, 2, 17.565


def test_native_time_zero_axes_and_tracking_masks():
    rec = _record()
    rec[1][50, 0, 0] = np.nan
    st = pr._growth_stage(1, rec)
    assert len(st.pos) == 31
    assert st.spin.tolist() == [1]
    np.testing.assert_array_equal(st.pos[0, 0], rec[1][0, 0] * [1., -1.])
    np.testing.assert_array_equal(st.native_angle, -rec[2])
    np.testing.assert_array_equal(st.native_valid[::10], st.valid)
    assert not st.valid[5, 0] and not st.links[6, 0]
    row = pr._tracking(st, 0)
    assert row["native_unlocalized"] == 1
    assert row["grid_unlocalized"] == 1
    assert row["native_inside_finite"] == 300
    assert row["native_inside_loss"] == pytest.approx(1 / 300)
    assert np.isnan(row["grid_wall_loss"])
    assert row["wall_fraction"] == 0.


def test_native_free_run_inclusive_one_second_and_hidden_interruption():
    rec = _record(frames=51, n=2)
    st = pr._growth_stage(1, rec)
    anchor, links = pr._free_anchors(st, 0)
    assert anchor.tolist() == [10, 20, 30, 40]
    assert links.tolist() == [10, 20, 30, 40, 50]
    # At t=0.50 s the neighbour is too close, between two grid instants.
    st.native_pos[25, 1] = st.native_pos[25, 0] + [7., 0.]
    assert not len(pr._free_anchors(st, 0)[0])
    short = pr._growth_stage(1, _record(frames=50))
    assert not len(pr._free_anchors(short, 0)[0])


def test_support_limit_and_no_contiguous_block_at_joins():
    # 3 x 4 eligible triples is enough in total but no run of five exists.
    stages = [pr._growth_stage(1, _record(51, seed)) for seed in range(3)]
    p, cause, stats = pr._fit(1, 10, [(s, 0, pr._free_anchors(s, 0)[0]) for s in stages])
    assert p is None and cause == "no_contiguous_block"
    assert (stats["triples"], stats["longest_block"]) == (12, 4)
    st = pr._growth_stage(1, _record(frames=101))
    assert pr._fit(1, 10, [(st, 0, pr._free_anchors(st, 0)[0])])[1] == "too_few_triples"
    st = pr._growth_stage(1, _record(frames=111))
    assert pr._fit(1, 10, [(st, 0, pr._free_anchors(st, 0)[0])])[1] == "ok"


def test_identical_to_existing_m0_estimator_and_no_test_stage_fit():
    first = pr._growth_stage(1, _record())
    last = pr._growth_stage(1, _record(n=11, seed=97))
    result = pr.summarize({(1, 1): first, (1, 11): last})
    tracking, profiles, robots = result
    expected = _profile(first.native_pos[:, 0], first.native_angle[:, 0],
                        np.arange(10, 300, 10), 10)
    assert list(profiles) == [(1, 10)]
    assert profiles[1, 10] == dict(series=1, id=10, **expected)
    focal = robots.query("marker == 10").iloc[0]
    assert focal.train_links == 30 and focal.audit_links == 60
    assert not robots.query("marker > 10").profile_valid.any()
    assert tracking.query("n == 11").triples.isna().all()
    assert focal.profile_stages == "1"
    assert focal.free_omega == pytest.approx(2.)


def test_matching_contradiction_and_ambiguous_marker_audit():
    rows = [dict(series=i, marker=10, spin=1, free_speed=1., free_omega=2.,
                 audit_links=10) for i in [1, 2, 3]]
    rows[0]["free_speed"] = 1.25
    pr._audit(rows)
    assert {r["status"] for r in rows} == {"matched"}
    assert {r["physical_id"] for r in rows} == {"M10"}
    rows[0]["free_speed"] = 1.26
    pr._audit(rows)
    assert {r["status"] for r in rows} == {"unknown"}
    rows[0]["spin"] = -1
    pr._audit(rows)
    assert {r["status"] for r in rows} == {"contradiction"}
    assert len({r["physical_id"] for r in rows}) == 3


def test_single_robot_at_wall_is_not_a_free_source():
    st = pr._growth_stage(1, _record(201, shift=17.))
    tracking, profiles, robots = pr.summarize({(1, 1): st})
    assert not profiles and not robots.iloc[0].profile_valid
    assert tracking.iloc[0].wall_fraction == 1.


def test_loader_refuses_incomplete_series(monkeypatch, tmp_path):
    monkeypatch.setattr(pr.tracks, "records", lambda *_: iter([_record()]))
    with pytest.raises(ValueError, match="90"):
        pr.load(tmp_path)
