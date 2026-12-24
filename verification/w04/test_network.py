"""Offline checks for independent preflight, mixed pricing and replay."""
from copy import deepcopy
from fractions import Fraction
import unittest

from network import (HERE, JOBS, MIXED, STEPS, analyze, expected, freeze, jobs,
                     load, payload, preflight)


class Network(unittest.TestCase):
    def setUp(self):
        self.diagnostics = load(HERE / "diagnostics.json")
        self.design = load(HERE / "freeze.json")

    def test_pricing(self):
        self.assertEqual(freeze(self.diagnostics), self.design)
        self.assertEqual([expected("automatic", n, self.design["projection"]) for n in STEPS],
                         ["host", MIXED])
        # Isolate one extra wait to check that it is charged twice per step.
        costs = [100, 0, 0, 0, 0, 0, 204]
        self.assertEqual(expected("automatic", 64, costs), MIXED)
        costs[-1] += 1
        self.assertEqual(expected("automatic", 64, costs), "host")

    def test_preflight_requires_all_events(self):
        data = self.diagnostics[0]
        for row in data["runs"][:3]:
            row["events"]["contested_quartets"] = 0
        with self.assertRaises(ValueError):
            preflight(data)

    def test_replay(self):
        data = deepcopy(self.diagnostics[0])
        costs = data["projection"] = self.design["projection"]
        data["runs"] = []
        for index, n, job in jobs(True):
            ref = payload(n, bytes.fromhex(data["payloads"][str(n)]))[0]
            ns = 11 if job in JOBS[3:] else 10
            data["runs"].append(dict(round=index, n=n, job=job, ns=[1, ns, 1, 2+ns],
                                     provider=expected(job, n, costs), sha256=ref))
        ratios = analyze(data)["512"]["recurring_ratios"]
        self.assertEqual(len(ratios), 6)
        for r in ratios.values():
            self.assertEqual(Fraction(r["upper"]), Fraction(11, 10))
            self.assertTrue(r["pass"])
        for key, value in [("round", 0), ("sha256", ""), ("ns", [1, 2, 3, 5]), ("provider", "")]:
            broken = deepcopy(data)
            broken["runs"][-1][key] = value
            with self.assertRaises(ValueError):
                analyze(broken)
        data["runs"].pop()
        with self.assertRaises(ValueError):
            analyze(data)


if __name__ == "__main__":
    unittest.main()
