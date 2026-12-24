"""Negative controls on an in-memory copy of the completed receipt."""
from copy import deepcopy
import json
import unittest

from check_w02 import REFERENCE, check, tables

receipt = json.loads(REFERENCE.read_text())


class EvidenceTests(unittest.TestCase):
    def test_tables(self):
        check(receipt)
        report = REFERENCE.parents[1] / "W02-RESULTS.md"
        self.assertIn(tables(receipt), report.read_text())

    def test_altered_receipts(self):
        for field in ("digest", "timer", "comparison", "verdict", "assignment", "order", "median",
                      "rounds", "error", "clock", "split", "affinity"):
            with self.subTest(field=field):
                data = self.alter(field)
                with self.assertRaises(ValueError):
                    check(data)

    @staticmethod
    def alter(field):
        data = deepcopy(receipt)
        case = data["cases"]["baoab-word"]
        row = case["rounds"][-1][-1]
        if field == "digest":
            row["sha256"] = "a" * 64
        if field == "timer":
            row["times"][1] += 1
        if field == "comparison":
            case["comparisons"]["automatic/cuda"]["upper_fraction"] = "1"
        if field == "verdict":
            data["passed"] = not data["passed"]
        if field == "assignment":
            row["dispatch"] = "provider=host bytes=0"
        if field == "order":
            case["rounds"][1].reverse()
        if field == "median":
            case["medians"]["staged-cpu4"][1] += 1
        if field == "rounds":
            case["rounds"].append(case["rounds"][0])
        if field == "error":
            case["preflight"]["native-mixed"]["max_scaled_error"] = 2.0001e-11
        if field == "clock":
            case["clocks"][0] += 1
        if field == "split":
            case["cut"] += 256
        if field == "affinity":
            data["affinity"]["cpu4"] = "2"
        return data


if __name__ == "__main__":
    unittest.main()
