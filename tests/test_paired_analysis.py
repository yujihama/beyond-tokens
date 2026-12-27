"""Synthetic arithmetic checks only. No model scores are used."""
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from paired_analysis import analyse, FIELDS


def run(mode, rows):
    header = "parent_id,stratum," + ",".join(FIELDS[mode])
    return analyse(io.StringIO(header + "\n" + "\n".join(rows)), mode)


def same(mode, values):
    return run(mode, [str(i) + ",s," + values for i in range(4)])


class TestPaired(unittest.TestCase):
    def test_h_both_and_boundaries(self):
        for mode in ["H5", "H6"]:
            self.assertTrue(all(same(mode, ".70,.65,.40")["checks"].values()))
            self.assertEqual(same(mode, ".70,.65,.66")["candidate"], "保留")
            # Positive point estimate but lower endpoint is zero.
            r = run(mode, ["x,X,.7,.7,.4", "y,X,.9,.7,.4"])
            self.assertEqual(r["differences"]["main_minus_control1"]["lower95"], 0)
            self.assertEqual(r["candidate"], "保留")

    def test_stratification_and_order(self):
        rows = ["a,X,.70,.60,.1", "b,X,.80,.70,.1", "c,Y,.40,.40,.2",
                "d,Y,.45,.45,.2", "e,Y,.50,.50,.2"]
        r = run("H5", rows)
        self.assertEqual(run("H5", rows[::-1]), r)
        self.assertEqual(r["strata"], {"X": 2, "Y": 3})
        self.assertEqual(set(r["differences"]["main_minus_control1"].values()), {.04})

    def test_l6_difference_in_differences(self):
        r = same("L6", ".8,.6,.79,12.5,27,.2,.6,.55,.74")
        self.assertEqual(r["candidate"], "上限不足を支持")
        self.assertEqual(set(r["differences"]["interaction"].values()), {.2})
        self.assertTrue(r["manual_review_required"])

    def test_l5_all_checks_and_strict_bounds(self):
        r = same("L5", ".8,.6,.79,12,27,.2,.6")
        self.assertEqual(r["candidate"], "上限不足を支持")
        self.assertNotIn("interaction", r["differences"])
        for values, key in [
            (".8,.75,.79,12,27,.2,.6", "short_deficit"),
            (".8,.7,.75,12,27,.2,.6", "long_noninferior"),
            (".8,.7,.7,12,27,.2,.6", "long_improves"),
            (".8,.7,.8,12,12,.2,.6", "more_tokens"),
            (".8,.7,.8,12,27,.2,.2", "more_facts"),
        ]:
            r = same("L5", values)
            self.assertFalse(r["checks"][key])
            self.assertEqual(r["candidate"], "保留")

    def test_invalid(self):
        for values in ["nan,.6,.8", ".4,inf,.5", ".4,1.5,.5", ".5,,.3", ".2,.3,.4,1"]:
            with self.assertRaises(ValueError):
                same("H5", values)
        for values in [".8,.6,.79,-1,27,.2,.6", ".8,.6,.79,12,27,.2,1.01"]:
            with self.assertRaises(ValueError):
                same("L5", values)
        for rows in [
            ["a,X,.8,.6,.2","a,Y,.7,.5,.3"],
            ["a,X,.8,.6,.2","a,X,.7,.5,.3"],
            ["a,X,.8,.6,.2","b,Y,.7,.5,.3"],
            ["a,,.8,.6,.2","b,Y,.7,.5,.3"],
            []
        ]:
            with self.assertRaises(ValueError):
                run("H6", rows)


if __name__ == "__main__":
    unittest.main()
