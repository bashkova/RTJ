"""Integration checks for moving the code, recordings and saved results together."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rtj import paths
from rtj.epde import per_robot, spin
from rtj.fields import binned, simulate
from rtj.io.single import load_track
from rtj.io.swarm import swarm_files, swarm_meta
from rtj.reports import viewer
from rtj.search import best_subset
from rtj.simulation import contact, spin_contact


class LayoutTests(unittest.TestCase):
    def test_analysis_modules_import_without_external_epde(self):
        # Restoring the entire sys.modules mapping would discard freshly loaded
        # extension modules, including NumPy FFT, which cannot be reimported.
        check = """
import importlib, pkgutil, sys
sys.modules["epde"] = None
import rtj
for info in pkgutil.walk_packages(rtj.__path__, "rtj."):
    importlib.import_module(info.name)
"""
        subprocess.run([sys.executable, "-c", check], cwd=paths.ROOT, check=True)

    def test_single_track_and_baseline(self):
        t, x, y, angle = load_track()
        self.assertEqual(len(t), 1494)
        self.assertEqual(t.shape, x.shape)
        self.assertEqual(t.shape, y.shape)
        self.assertAlmostEqual(t[-1], 59.72)
        self.assertAlmostEqual(np.polyfit(t, angle, 1)[0], 3.3964462214)
        self.assertEqual(next(best_subset.single_equations())["X"].shape, (1474, 337))
        ref = per_robot.ols_reference(*per_robot.robot_data("N1_PWM10", 1))
        self.assertAlmostEqual(ref["v0"], 3.3562018705)

    def test_swarm_inputs_and_saved_runs(self):
        tags = {swarm_meta(p)["tag"] for p in swarm_files()}
        reference = {"N30_PWM10_D41"} | {
            f"N40_PWM{pwm}_D{d}" for pwm in (10, 20) for d in (40, 41)
        }
        self.assertTrue(reference.issubset(tags))
        for tag in reference:
            for path in (simulate.part_path(tag, tau=5), binned.part_path(2, tag, tau=5),
                         contact.part_path(tag), spin_contact.part_path(tag),
                         paths.VIZ_RESULTS / f"{tag}.npz", paths.VIZ_RESULTS / f"{tag}_own_prop.npz"):
                self.assertTrue(Path(path).is_file(), path)

    def test_report_inputs(self):
        for path in (per_robot.RESULTS, spin.RESULTS, paths.SIM_RESULTS / "swarm_sim.json",
                     paths.SEARCH_RESULTS / "robot_pipeline.jsonl"):
            self.assertTrue(Path(path).is_file(), path)
        self.assertIn("/*PAYLOAD*/null", viewer.TEMPLATE.read_text(encoding="utf-8"))

    def test_worker_launches_use_importable_modules(self):
        with patch.object(subprocess, "run") as run:
            run.return_value.stdout = '{"tag":"example"}'
            per_robot._run_subprocess("example", 1, "x", 5, [])
            spin._run_subprocess("example", 1, "vwsr", 5)
            self.assertEqual(run.call_count, 2)
            for call, module in zip(run.call_args_list, (per_robot, spin)):
                self.assertEqual(call.args[0][2:4], ["-m", module.__name__])
                self.assertEqual(call.kwargs["cwd"], paths.ROOT)

    def test_paths_independent_of_working_directory(self):
        check = (
            "from rtj.io.single import load_track; from rtj.io.swarm import swarm_files; "
            "from rtj.reports.viewer import TEMPLATE; "
            "print(len(load_track()[0]), bool(swarm_files()), TEMPLATE.is_file())"
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, "-c", check], cwd=tmp, text=True,
                                    env=dict(os.environ, PYTHONPATH=str(paths.ROOT)),
                                    capture_output=True, check=True)
        self.assertEqual(result.stdout.strip(), "1494 True True")


if __name__ == "__main__":
    unittest.main()
