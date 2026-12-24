"""Independent identities and negative controls for the W03 reductions."""
import unittest

import numpy as np
import moments
from reference import JUMP, N, THERMAL, validate


class Checks(unittest.TestCase):
    def test_independent_reference(self):
        validate()

    def test_sample_and_cost_counts(self):
        sites = 0
        seen = set()
        for case in moments.CASES:
            count, steps = moments.schedule(case)
            sites += count * steps[-1] * N
            for r in range(count):
                seed = moments.resolved_seed(case, r)
                self.assertNotIn(seed, seen)
                seen.add(seed)
        self.assertLess(sites, 2_000_000_000)
        self.assertEqual(len(seen), 16 * len(THERMAL) + 512 * 3)

    def test_lag_is_one_unit_and_drift_is_late_minus_early(self):
        # A known field has two base levels and the same lagged value throughout.
        raw = np.full((16, 128, N), 4.)
        raw[:, 0:64:2] = 1.
        raw[:, 64::2] = 2.
        stats = moments.reduce_case({"v": raw * np.sqrt(2)}, "bath")["sites"]
        self.assertEqual(stats["y"], [1.5] * 16)
        self.assertEqual(stats["y2"], [2.5] * 16)
        self.assertEqual(stats["y4"], [8.5] * 16)
        self.assertEqual(stats["ylag"], [6.] * 16)
        self.assertEqual(stats["ydrift"], [3.] * 16)

    def test_constant_field_projects_only_onto_uniform_mode(self):
        raw = np.ones((16, 128, N)) * np.sqrt(2)
        stats = moments.reduce_case({"q": raw, "v": -raw}, "baoab")
        self.assertAlmostEqual(stats["low"]["x2"][0], 2.)
        self.assertAlmostEqual(stats["low"]["xy"][0], -2.)
        self.assertLess(stats["high"]["y2"][0], 1e-24)

    def test_finite_grouping_and_units(self):
        data = np.repeat(np.arange(1., 17.), 32)[:, None, None]
        v = data * JUMP * np.sqrt([256., 512.])[:, None] * np.ones(N)
        stats = moments.reduce_case({"v": v}, "word")
        self.assertEqual(stats["sites-256"]["y"], list(range(1, 17)))
        # sqrt(512) is irrational and reconstruction involves a rounded quotient.
        np.testing.assert_allclose(stats["sites-512"]["y2"], [i*i for i in range(1, 17)],
                                   rtol=8*np.finfo(float).eps, atol=0.)

    def test_detect_wrong_equilibrium_and_driving(self):
        data = {}
        for mode in ("host", "cuda"):
            cases = {}
            for name in moments.CASES:
                groups = {band: {k: [target]*16 for k, target in row.items()}
                          for band, row in moments.expected(name).items()}
                cases[name] = dict(provider=moments.provider(mode, name), groups=groups, sha256="0"*64)
            data[mode] = dict(cases=cases)
        self.assertEqual(moments.score(data)[1], [])
        for mode in data:
            cases = data[mode]["cases"]
            cases["half"]["groups"]["high"]["y2"] = [1.]*16
            cases["bath-word"]["groups"]["sites"]["y2"] = [1.]*16
        data["cuda"]["cases"]["word"]["sha256"] = "1"*64
        failures = {f[-1] for f in moments.score(data)[1]}
        self.assertEqual(failures, {"moment", "bias", "driving", "cross-provider finite mismatch"})


if __name__ == "__main__":
    unittest.main()
