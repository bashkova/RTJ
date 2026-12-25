"""Synthetic cases only. Run with python docs/contact/wall-plan/test_gate.py."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import gate


class GateTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "pairs.csv"
        self.plan = json.loads(gate.PLAN.read_text(encoding="utf-8"))
        self.rows = [
            dict(run=r["run"], pair_type=r["pair_type"], slot_a=r["slot_a"],
                 slot_b=r["slot_b"], first_contact="wall", yield_slot="neither")
            for r in self.plan["pairs"]
        ]

    def write(self, rows, fields=gate.FIELDS):
        with self.path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            status = gate.main([str(self.path), *args])
        return status, output.getvalue()

    def test_exact_threshold_and_one_type_short(self):
        for kind in gate.TYPES:
            group = [r for r in self.rows if r["pair_type"] == kind]
            for r in group[12:]:
                r.update(first_contact="none", yield_slot="")
        self.write(self.rows[::-1])
        report = gate.evaluate(self.path)
        self.assertTrue(gate.passed(report))
        for r in report.values():
            self.assertEqual((r["K"], r["J"], r["neither"]), (12, 0, 12))
        self.assertEqual(self.cli()[0], 0)
        self.rows[0]["yield_slot"] = "unknown"
        self.write(self.rows)
        self.assertFalse(gate.passed(gate.evaluate(self.path)))
        self.assertEqual(self.cli()[0], 1)

    def test_direction_boundary_at_fixed_k(self):
        for kind in gate.TYPES:
            group = [r for r in self.rows if r["pair_type"] == kind]
            for r in group[12:]:
                r.update(first_contact="outside", yield_slot="")
        mixed = [r for r in self.rows if r["pair_type"] == "cw+ccw"]
        for i, r in enumerate(mixed[:7]):
            r["yield_slot"] = r["slot_a" if i % 2 else "slot_b"]
        mixed[7]["yield_slot"] = "both"
        self.write(self.rows)
        report = gate.evaluate(self.path)
        self.assertTrue(all(g["K"] == 12 for g in report.values()))
        self.assertEqual(report["cw+ccw"]["J"], 7)
        self.assertFalse(gate.direction_eligible(report))
        self.assertEqual(self.cli()[0], 0)
        code, message = self.cli("--direction")
        self.assertEqual(code, 1)
        self.assertIn("только описываем", message)
        mixed[7]["yield_slot"] = mixed[7]["slot_a"]
        self.write(self.rows)
        report = gate.evaluate(self.path)
        self.assertTrue(all(g["K"] == 12 for g in report.values()))
        self.assertEqual(report["cw+ccw"]["J"], 8)
        self.assertEqual(report["cw+cw"]["J"] + report["ccw+ccw"]["J"], 0)
        self.assertTrue(gate.direction_eligible(report))
        self.assertEqual(self.cli("--direction")[0], 0)

    def test_other_types_cannot_supply_j_and_high_j_cannot_rescue_k(self):
        for r in self.rows:
            if r["pair_type"] != "cw+ccw":
                r["yield_slot"] = r["slot_a"]
        self.write(self.rows)
        report = gate.evaluate(self.path)
        self.assertTrue(gate.passed(report))
        self.assertFalse(gate.direction_eligible(report))
        for r in self.rows:
            r["yield_slot"] = r["slot_b"]
        for r in [x for x in self.rows if x["pair_type"] == "cw+cw"][:9]:
            r["yield_slot"] = "unknown"
        self.write(self.rows)
        report = gate.evaluate(self.path)
        self.assertEqual(report["cw+cw"]["K"], 11)
        self.assertEqual(report["cw+ccw"]["J"], 20)
        self.assertFalse(gate.direction_eligible(report))
        self.assertEqual(self.cli("--direction")[0], 1)
        self.assertEqual(self.cli()[0], 1)

    def test_direction_requires_registered_minimum_and_complete_log(self):
        self.write(self.rows[:-1])
        self.assertEqual(self.cli("--direction")[0], 2)
        self.write(self.rows)
        temp_plan = self.path.with_suffix(".json")
        self.plan["gate"]["direction"]["min_unilateral"] = 7
        temp_plan.write_text(json.dumps(self.plan), encoding="utf-8")
        with patch.object(gate, "PLAN", temp_plan):
            self.assertEqual(self.cli("--direction")[0], 2)
            with self.assertRaises(gate.GateError):
                gate.evaluate(self.path)

    def test_distinct_pairs_and_exclusions(self):
        for r in self.rows:
            r["yield_slot"] = r["slot_a"]
        group = [r for r in self.rows if r["pair_type"] == "cw+ccw"]
        for r, reason in zip(group, ("none", "outside", "unknown", "unusable")):
            r.update(first_contact=reason, yield_slot="unknown")
        group[4]["yield_slot"] = "unknown"
        group[5]["yield_slot"] = "both"
        group[6]["yield_slot"] = "neither"
        group[7]["yield_slot"] = group[7]["slot_b"]
        self.write(self.rows)
        result = gate.evaluate(self.path)
        self.assertEqual(result["cw+cw"]["unique_pairs"], 10)
        self.assertEqual(result["ccw+ccw"]["unique_pairs"], 10)
        mixed = result["cw+ccw"]
        self.assertEqual((mixed["first_A"], mixed["first_B"]), (12, 1))
        self.assertEqual((mixed["K"], mixed["J"], mixed["unique_pairs"]), (15, 13, 15))
        for key in ("both", "neither", *gate.EXCLUDED):
            self.assertEqual(mixed[key], 1)

    def test_invalid_or_incomplete_rows_never_report_a_status(self):
        a = self.rows[0]
        for changes in (dict(run="P61"), dict(run="P02"), dict(first_contact=""),
                        dict(first_contact="pass"), dict(first_contact="none"),
                        dict(yield_slot=""), dict(yield_slot="C99"),
                        dict(slot_a=a["slot_b"], slot_b=a["slot_a"]),
                        dict(pair_type="bad")):
            with self.subTest(changes=changes):
                self.write([{**a, **changes}, *self.rows[1:]])
                with self.assertRaises(gate.GateError):
                    gate.evaluate(self.path)
        for rows in (self.rows[:-1], self.rows + [a]):
            self.write(rows)
            status, text = self.cli()
            self.assertEqual(status, 2)
            self.assertNotIn("K=", text)

    def test_no_private_values_in_output(self):
        private = "private-mark"
        for row in self.rows:
            row["notes"] = private + ",\n" + private
        self.write(self.rows, (*gate.FIELDS, "notes"))
        status, text = self.cli()
        self.assertEqual(status, 0)
        self.assertNotIn(private, text)
        self.rows[0]["run"] = private
        self.write(self.rows, (*gate.FIELDS, "notes"))
        status, text = self.cli()
        self.assertEqual(status, 2)
        self.assertNotIn(private, text)

    def test_mismatched_registered_threshold(self):
        self.write(self.rows)
        temp_plan = self.path.with_suffix(".json")
        self.plan["gate"]["known_per_type"] = 11
        temp_plan.write_text(json.dumps(self.plan), encoding="utf-8")
        with patch.object(gate, "PLAN", temp_plan):
            with self.assertRaises(gate.GateError):
                gate.evaluate(self.path)


if __name__ == "__main__":
    unittest.main()
