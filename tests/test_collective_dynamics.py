"""Analytic and transformation checks for the dynamic observables."""

import numpy as np
from numpy.testing import assert_allclose

from rtj.collective.dynamics import dynamics


def results(pos, spin, *, valid=None, steps=None, weights=None):
    if valid is None:
        valid = np.ones(pos.shape[:2], dtype=bool)
    if weights is None:
        weights = np.ones((2, len(pos)))
    rows, curves = dynamics(pos, valid, spin, weights, step_valid=steps)
    scalar = {(r["param"], r["subgroup"]): r for r in rows}
    curve = {(r["param"], r["subgroup"], r["x"]): r for r in curves}
    assert len(scalar) == len(rows) == 28
    assert len(curve) == len(curves) == 28
    return scalar, curve


def test_uniform_quarter_turns():
    # r x v = R² / 0.2 and |v| = sqrt(2) R / 0.2 at each quarter-turn.
    r = 17.0
    pos = r * np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0]])[:, None, :]
    s, c = results(pos, [1])
    assert_allclose(s["P6", "all"]["value"], r / (17.565 * np.sqrt(2)))
    assert_allclose(s["P7", "ccw"]["value"], r / 0.2)
    assert np.isnan(s["P7", "cw"]["value"])
    assert_allclose(c["P12", "all", 0.2]["value"], 0.0, atol=1e-14)
    assert_allclose(s["P13", "all"]["value"], np.sqrt(2) * r / 0.2)
    assert np.isnan(s["P8", "all"]["value"])
    assert np.isnan(c["P11", "all", 20]["value"])


def test_constant_velocity_msd_correlation_and_orbit():
    pos = np.zeros((121, 1, 2))
    pos[:, 0, 0] = 0.1 * np.arange(len(pos))
    s, c = results(pos, [-1])
    for lag in (0.2, 1, 5, 10, 20):
        assert_allclose(s["P11", f"lag_{lag}s"]["value"], (0.5 * lag) ** 2)
        assert_allclose(c["P11", "all", lag]["value"], (0.5 * lag) ** 2)
        assert_allclose(c["P12", "all", lag]["value"], 1.0)
    assert_allclose(s["P13", "all"]["value"], 0.5)
    assert_allclose(s["P14", "mean_radius"]["value"], 6)
    assert_allclose(s["P14", "variance"]["value"], 0.1**2 * (112**2 - 1) / 12)
    assert_allclose(c["P14", "radial_pdf", 0.5]["value"], 6 / 112)
    assert_allclose(sum(r["value"] for k, r in c.items() if k[0] == "P14"), 1)


def test_static_centres_do_not_contribute_to_orbit_variance():
    pos = np.broadcast_to([[0.5, 0], [5.5, 0]], (16, 2, 2))
    s, c = results(pos, [-1, 1])
    assert_allclose(s["P14", "variance"]["value"], 0.0)
    assert_allclose(s["P14", "mean_radius"]["value"], 3.0)
    assert_allclose(c["P14", "radial_pdf", 5.5]["value"], 0.5)
    assert np.isnan(s["P6", "all"]["value"])
    assert np.isnan(c["P12", "all", 0.2]["value"])
    assert s["P13", "all"]["value"] == 0


def test_contacts_censoring_rate_quartiles_and_block_weights():
    # Left- and right-censored contacts surround two complete events.
    pos = np.zeros((9, 2, 2))
    pos[:, 1, 0] = [5, 6, 5, 6, 5, 5, 5, 6, 5]
    weights = np.zeros((2, 9))
    weights[0, 2] = 9
    weights[1, 4] = 9
    s, _ = results(pos, [1, -1], weights=weights)
    assert_allclose(s["P8", "diff"]["value"], 3 * 60 / (8 * 0.2))
    assert np.isnan(s["P8", "same"]["value"])
    for q, value in (("q25", 0.3), ("median", 0.4), ("q75", 0.5)):
        assert_allclose(s["P9", "diff_" + q]["value"], value)
        assert_allclose(s["P9", "all_" + q]["value"], value)
    med = s["P9", "diff_median"]
    assert med["n_frames"] == 2
    assert_allclose([med["lo"], med["hi"]], [0.21, 0.59])


def test_native_frame_gap_blocks_long_spans_and_censors_contacts():
    pos = np.zeros((11, 2, 2))
    pos[:, 1, 0] = [6, 6, 6, 6, 5, 5, 5, 6, 6, 6, 6]
    steps = np.ones(pos.shape[:2], dtype=bool)
    steps[5, 1] = False
    s, _ = results(pos, [-1, -1], steps=steps)
    assert_allclose(s["P8", "same"]["value"], 60 / (9 * 0.2))
    assert np.isnan(s["P9", "same_median"]["value"])
    # The first robot never moved. The second has a gap inside every
    # 2-second orbit window, so only the first contributes.
    assert_allclose(s["P14", "mean_radius"]["value"], 0.0)
    single, _ = results(pos[:, 1:], [-1], steps=steps[:, 1:])
    assert single["P11", "lag_1s"]["n_frames"] == 1
    assert single["P12", "lag_1s"]["n_frames"] == 0
    assert single["P14", "variance"]["n_frames"] == 0


def test_all_observables_rotate_relabel_and_reflect():
    rng = np.random.default_rng(20261221)
    # Opposite chiralities occur at the wall. Other robots alternate
    # between contact and separation on both same- and mixed-spin pairs.
    phase = np.arange(120)[:, None] * [0.086, -0.164, 0.43, -0.3, 0.58]
    pos = np.stack([np.cos(phase), np.sin(phase)], axis=2)
    pos *= np.array([16.8, 17.1, 5.2, 6.4, 8.6])[None, :, None]
    spin = np.array([1, -1, 1, -1, 1])
    weights = rng.multinomial(120, np.ones(120) / 120, size=30)
    angle = 0.123
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, s], [-s, c]])
    idx = np.array([2, 0, 4, 1, 3])
    original = results(pos, spin, weights=weights)
    for xy, signs, mirror in ((pos @ rot, spin, False),
                              (pos[:, idx], spin[idx], False),
                              (pos * [1, -1], -spin, True)):
        transformed = results(xy, signs, weights=weights)
        for before, after in zip(original, transformed):
            for key, row in before.items():
                target = key
                if mirror and key[0] == "P7":
                    target = (key[0], "cw" if key[1] == "ccw" else "ccw")
                new = after[target]
                assert row["n_frames"] == new["n_frames"]
                expected = [row["value"], row["lo"], row["hi"]]
                if mirror and key[0] in ("P6", "P7"):
                    expected = [-row["value"], -row["hi"], -row["lo"]]
                assert_allclose([new["value"], new["lo"], new["hi"]],
                                expected, atol=1e-10, equal_nan=True)
