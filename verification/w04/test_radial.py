"""Check the W04 schedule, bit checks, rank and scoring without running motion."""
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import unittest

from freeze import freeze
from radial import JOBS, ROUNDS, STEPS, analyze, compare, provider, schedule

HERE = Path(__file__).parent


class W04(unittest.TestCase):
    def test_preflight(self):
        before, after, frozen = [json.loads((HERE / (key + ".json")).read_text())
                                 for key in ("before-index", "diagnostic", "freeze")]
        self.assertEqual(before["payloads"], after["payloads"])
        self.assertEqual(freeze(after), frozen)
        self.assertEqual([provider("automatic", n, frozen["projection"]) for n in STEPS],
                         ["host", "cuda-particle-rk4"])

    def test_exact_bound(self):
        # Six large ratios put the 14th observation above the cutoff.
        rows = [{key: [1, 10, 1, 12] for key in JOBS} for _ in range(ROUNDS)]
        for i, row in enumerate(rows):
            row["cpu"] = [1, 11 if i < 14 else 12, 1, 13 if i < 14 else 14]
        ratio = compare(rows)["recurring_ratios"]["cpu/indexed"]
        self.assertEqual(Fraction(ratio["upper"]), Fraction(11, 10))
        self.assertTrue(ratio["pass"])
        rows[0]["cpu"] = [1, 12, 1, 14]
        self.assertFalse(compare(rows)["recurring_ratios"]["cpu/indexed"]["pass"])

    def test_replay_rejects_incomplete_or_altered_data(self):
        data = json.loads((HERE / "diagnostic.json").read_text())
        warm = {(row["n"], row["job"]): row for row in data["runs"]}
        for index, n, job in schedule():
            data["runs"].append(dict(warm[n, job], round=index))
        results = analyze(data)
        self.assertEqual(len(results["64"]["recurring_ratios"]), 6)
        for k, value in (("sha256", ""), ("provider", ""), ("round", -1), ("ns", [1, 2, 3, 7])):
            changed = deepcopy(data)
            changed["runs"][12][k] = value
            with self.assertRaises(ValueError):
                analyze(changed)
        data["runs"].pop()
        with self.assertRaises(ValueError):
            analyze(data)


if __name__ == "__main__":
    unittest.main()
