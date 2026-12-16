"""Small deterministic checks for the focal robot's angular response."""
import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.local.spin import Recording, make_rows, fit_laws, evaluate
from rtj.local.run_spin import experiment, summary, load_recording


def recording(seed=0, cycles=2, signal=False):
    """Alternate contact/free intervals, in random order, with independent wall visits."""
    rng = np.random.default_rng(seed)
    contact = np.concatenate([
        np.repeat(rng.permutation([0, 1]), rng.integers(16, 33)) for _ in range(cycles)
    ])
    t = np.arange(len(contact)) * 0.02
    wall = (np.arange(len(t)) + seed) // 19 % 2
    pos = np.zeros((len(t), 3, 2))
    pos[:, 1, 0] = 3 + 14 * wall
    pos[:, 0, 0] = pos[:, 1, 0] - np.where(contact, 5, 9)
    pos[:, 2, 1] = -11
    angle = np.zeros((len(t), 3))
    # Equal contact/free durations per cycle keep spin bounded without damping.
    accel = 8 * (contact - 0.5) if signal else np.zeros(len(t))
    omega = -2 + 0.02 * np.cumsum(accel)
    angle[:, 1] = (0.02 * np.cumsum(omega) + np.pi) % (2 * np.pi) - np.pi
    angle[:, 0], angle[:, 2] = 3 * t, -4 * t
    return Recording(t, pos, angle, np.array([4, 55, 9]), np.zeros(2), 20., f"run{seed}")


class LocalSpinTests(unittest.TestCase):
    def test_wrapped_quadratic_angle_and_disjoint_slopes(self):
        rec = recording()
        t = rec.time
        rec.angles[:, 1] = (3 + 2 * t + 1.5 * t**2 + np.pi) % (2 * np.pi) - np.pi
        rows = make_rows(rec, 55, window=5)
        assert_array_equal(rows.index, np.arange(4, len(t) - 5))
        self.assertAlmostEqual(rows.step, 0.1)
        assert_allclose(rows.features["omega"], 2 + 3 * t[rows.index - 2], atol=1e-10)
        assert_allclose(rows.target, 3 * rows.step, atol=1e-10)

    def test_rotation_translation_and_robot_permutation(self):
        rec = recording(signal=True)
        a = 1.3
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        order = [1, 2, 0]
        offset = np.array([3., 12.])
        moved = Recording(rec.time, rec.positions[:, order] @ rot.T + offset,
                          rec.angles[:, order] + a, rec.robot_ids[order], offset, 20., "moved")
        first, second = make_rows(rec, 55), make_rows(moved, 55)
        assert_allclose(first.target, second.target, atol=1e-10)
        for key in first.features:
            assert_allclose(first.features[key], second.features[key], atol=1e-10, err_msg=key)

    def test_opposite_contacts_and_wall_are_all_active(self):
        rec = recording()
        rec.positions[:] = [[16.5, 5], [16.5, 0], [16.5, -5]]
        rec.angles[:, 1] = 0
        f = make_rows(rec, 55).features
        assert_array_equal(f["n"], 2)
        assert_allclose(f["bearing_cos"], 0, atol=1e-12)
        assert_allclose(f["bearing_sin"], 0, atol=1e-12)
        assert_array_equal(f["wall"], 1)
        assert_allclose(f["wall_cos"], 1)
        assert_allclose(f["wall_sin"], 0, atol=1e-12)
        rec.positions[:, 2] = [5, 0]
        assert_allclose(make_rows(rec, 55).features["bearing_sin"], 1)

    def test_switching_neighbours_separates_pair_runs(self):
        rec = recording()
        rec.positions[:] = [[5, 0], [0, 0], [-9, 0]]
        rec.positions[14:] = [[9, 0], [0, 0], [-5, 0]]
        rows = make_rows(rec, 55)
        assert_array_equal(rows.features["n"], 1)
        assert_array_equal(rows.pair_lengths, [10, len(rows.index) - 10])

    def test_strict_contact_thresholds(self):
        rec = recording()
        rec.positions[:] = [[12, 0], [17, 0], [0, 0]]
        f = make_rows(rec, 55, diameter=4., alpha=1.25, wall_band=0.25).features
        assert_array_equal(f["n"], 0)
        assert_array_equal(f["wall"], 0)

    def test_future_changes_target_but_not_features(self):
        rec = recording(signal=True)
        before = make_rows(rec, 55)
        t = 25
        rec.angles[t + 1:, 1] += 3 * (rec.time[t + 1:] - rec.time[t])
        rec.positions[t + 1:, 0, 0] -= 3
        after = make_rows(rec, 55)
        keep = before.index <= t
        for key in before.features:
            assert_allclose(before.features[key][keep], after.features[key][keep], err_msg=key)
        assert_allclose((after.target - before.target)[before.index == t], 3.)

    def test_gap_cannot_be_ignored(self):
        rec = recording()
        time = rec.time.copy()
        time[20:] += 0.02
        with self.assertRaises(ValueError):
            replace(rec, time=time)

    def test_contact_signal_improves_independent_run(self):
        laws = fit_laws(recording(1, 45, signal=True), 55)
        rows = make_rows(recording(2, 20, signal=True), 55)
        scores = evaluate(rows, laws)
        self.assertGreater(laws["full"]["coefficients"]["n"], 0)
        self.assertLess(scores["full"]["all"]["rmse"], 0.6 * scores["wall"]["all"]["rmse"])

    def test_separate_recordings_and_same_horizon(self):
        train = recording(1, 5)
        with self.assertRaisesRegex(ValueError, "different recordings"):
            experiment(train, replace(train, name="renamed"), [55])
        test = recording(2, 5)
        with self.assertRaisesRegex(ValueError, "Time scale"):
            experiment(train, replace(test, time=test.time / 2), [55])

    def test_missing_wall_is_not_a_zero_error(self):
        train = replace(recording(1, 5), radius=40.)
        test = replace(recording(2, 5), radius=40.)
        runs = experiment(train, test, [55])
        self.assertIn("wall", runs["55"]["absent_in_fit_prefix"])
        self.assertIsNone(runs["55"]["test"]["full"]["any_wall"]["rmse"])
        self.assertEqual(summary(runs)["wall"]["n"], 0)

    def test_selection_has_disjoint_raw_time_blocks(self):
        rec = recording(2, 5)
        law = fit_laws(rec, 55, window=5)["full"]
        split = 3 * len(rec.time) // 4
        self.assertEqual(law["n_train"], split - 9)
        self.assertEqual(law["n_valid"], len(rec.time) - split - 9)

    def test_calibrated_npz_and_unsigned_coordinates(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        rec = recording()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "recording.npz"
            np.savez(path, time=rec.time, positions=(rec.positions + 100).astype(np.uint16),
                     angles=rec.angles, robot_ids=rec.robot_ids, center=[100., 100.],
                     radius=rec.radius, recording_id=rec.name)
            loaded, _ = load_recording(path)
        self.assertEqual(loaded.name, rec.name)
        assert_allclose(make_rows(rec, 55).features["n"], make_rows(loaded, 55).features["n"])

    def test_constant_spin_needs_no_contact_correction(self):
        laws = fit_laws(recording(3, 25), 55)
        rows = make_rows(recording(4, 15), 55)
        scores = evaluate(rows, laws)
        for model in ("self", "pair", "wall", "full"):
            self.assertLess(scores[model]["all"]["rmse"], 1e-9)


if __name__ == "__main__":
    unittest.main()
