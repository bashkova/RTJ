"""Small-swarm protocols and their interface with optional forward EPDE."""
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rtj.epde.local_spin import fit_forward, forward_inputs
from rtj.io.sweeps import load_stage
from rtj.local.small import cases, run_case, summarize, without_group
from rtj.local.spin import PAIR, WALL, make_rows, predict
from tests.test_local_spin import recording


class SmallSwarmTests(unittest.TestCase):
    def test_bad_archive_rejected_before_deserialization(self):
        with TemporaryDirectory() as tmp, patch("rtj.io.sweeps.pickle.loads") as reader:
            (Path(tmp) / "Experiment_1.zip").write_bytes(b"not the specified archive")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_stage(1, 2, tmp)
            reader.assert_not_called()

    def test_protocols_match_ids_and_split_raw_frames(self):
        data = {}
        for e, (two, four) in enumerate([([68, 77], [45, 55, 68, 77]),
                                           ([5, 29], [5, 29, 34, 46]),
                                           ([46, 76], [8, 28, 46, 76])], 1):
            for ids in (two, four):
                rec = recording(e, 8)
                n, t = len(ids), len(rec.time)
                data[e, n] = replace(rec, robot_ids=ids, angles=np.zeros((t, n)),
                                     positions=np.zeros((t, n, 2)), name=f"exp{e}_N{n}")
        jobs = list(cases(data))
        self.assertEqual(len(jobs), 25)
        for tag, rid, train, test in jobs:
            self.assertIn(rid, train.robot_ids)
            self.assertIn(rid, test.robot_ids)
            if tag.startswith("time"):
                self.assertLess(train.time[-1], test.time[0])
                self.assertEqual(len(train.time), 4 * (len(train.time) + len(test.time)) // 5)
        self.assertEqual([rid for tag, rid, *_ in jobs if tag == "N2_to_N4"],
                         [68, 77, 5, 29, 46, 76])
        self.assertEqual([(tag, rid) for tag, rid, *_ in jobs if tag.startswith("repeat")],
                         [("repeat_N4", 46)])

    def test_same_clip_with_two_names_is_rejected(self):
        rec = recording(3, 10, True)
        with self.assertRaisesRegex(ValueError, "distinct"):
            run_case("repeat", 55, rec, replace(rec, name="copy"))

    def test_epde_inputs_aligned_to_baseline(self):
        rec = recording(3, 10, True)
        rows = make_rows(rec, 55, window=10)
        time, omega, tokens = forward_inputs(rec, 55, 10, 1.1)
        assert_array_equal(time[:-10], rec.time[rows.index])
        assert_allclose(omega[:-10], rows.features["omega"])
        assert_allclose(omega[10:] - omega[:-10], rows.target)
        for name, vector in tokens.items():
            assert_allclose(vector[:-10], rows.features[name])
        product = predict(rows.features, {"n*omega": 1})
        assert_allclose(product, tokens["n"][:-10] * omega[:-10])

    def test_search_only_sees_fit_prefix_and_refit_uses_no_test_frames(self):
        train, test = recording(1, 25, True), recording(2, 8, True)
        split = 3 * len(train.time) // 4
        with patch("rtj.epde.local_spin.search_prefix",
                   return_value=[("const", "omega"), ("const", "n", "omega")]) as search:
            run = run_case("repeat", 55, train, test, discover=fit_forward)
            law = run["laws"]["epde"]
            self.assertEqual(law["terms"], ["const", "n", "omega"])
            self.assertEqual(law["n_train"], split - 19)
            self.assertEqual(law["n_valid"], len(train.time) - split - 19)
            for args, _ in search.call_args_list:
                assert_array_equal(args[0], train.time[9:split])
            other = replace(test, angles=test.angles + test.time[:, None] ** 2)
            result = run_case("repeat", 55, train, other, discover=fit_forward)
            self.assertEqual(run["laws"], result["laws"])
            self.assertNotEqual(run["scores"], result["scores"])

    def test_nested_models_drop_products_and_refit(self):
        rows = make_rows(recording(1, 25, True), 55, window=10)
        law = {"terms": ["const", "omega", "wall", "n*omega", "n*wall", "wall*omega"]}
        no_pair = without_group(rows, law, PAIR)
        no_wall = without_group(rows, law, WALL)
        self.assertEqual(no_pair["terms"], ["const", "omega", "wall", "wall*omega"])
        self.assertEqual(no_wall["terms"], ["const", "omega", "n*omega"])
        for reduced in (no_pair, no_wall):
            residual = rows.target - predict(rows.features, reduced["coefficients"])
            self.assertAlmostEqual(float(np.mean(residual)), 0.0)

    def test_missing_contact_is_not_a_tie(self):
        train, test = recording(1, 10, True), recording(2, 10, True)
        test.positions[:, 0, 0] = -30
        run = run_case("repeat", 55, train, test)
        pair = summarize([run])["repeat"]["pair"]
        self.assertEqual(pair["n"], 0)
        self.assertEqual(pair["tied"], 0)
        self.assertIsNone(pair["median_gain_pct"])

    @unittest.skipUnless(find_spec("epde"), "optional EPDE research checkout")
    def test_real_forward_search(self):
        law = fit_forward(recording(1, 20, True), 55, seeds=(42,))
        self.assertEqual(law["seeds"], [42])
        self.assertAlmostEqual(law["step"], 0.2)
        self.assertTrue(np.isfinite(law["validation_rmse"]))
        self.assertIn("const", law["coefficients"])


if __name__ == "__main__":
    unittest.main()
