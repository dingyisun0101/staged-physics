"""Check the controls independently of timed execution."""
from hashlib import sha256
import json
import unittest

import audit_small as audit
import run


class Controls(unittest.TestCase):
    def test_schedule(self):
        keys = list(run.schedule())
        self.assertEqual(len(keys), 56*43)
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(keys, list(run.schedule()))
        for i in range(-1, 42):
            self.assertCountEqual([k[1:] for k in keys if k[0] == i], run.CASES)

    def test_probe(self):
        key = 4, "network", "timed", "exact2"
        refs = {"network": b"sample"}, [8, 5, 56, 3, 8, 8]
        row = dict(round=4, family="network", n=16, variant="timed", job="exact2",
                   capacity=2, workers=2, ranked=[[2, 1], [1, 10]], cpu_ps=[10, 1],
                   provider="rayon", ns=[10, 60, 5, 75], calls=[128, 512, 512, 128],
                   phase_ns=[2, 20, 4, 10], events=[0]*6, sha256=sha256(b"sample").hexdigest())
        run.validate(row, key, refs)
        for k, v in dict(capacity=4, workers=3, ranked=[[2, 1]], provider="host",
                         calls=[128]*4, phase_ns=[10, 50, 1, 2], ns=[10, 60, 5, 77],
                         sha256="", events=refs[1]).items():
            with self.subTest(field=k), self.assertRaises(ValueError):
                run.validate({**row, k: v}, key, refs)

    def test_paired_statistics(self):
        # The 14th and 28th differences straddle zero. Each pair uses its own denominator.
        a = [2000]*11 + [4000]*10 + [1000]*20
        b = [1000]*11 + [2000]*10 + [3000]*20
        self.assertEqual(audit.comparison(a, b), "+1.00 [-2.00, +1.00] | +100.00%")
        with self.assertRaises(ValueError):
            audit.comparison(a, b[:-1])

    def test_replay(self):
        data, limits = [json.loads((audit.ARCHIVE / path).read_bytes())
                        for path in ("receipt.json", "limits.json")]
        cases = audit.check(data, limits)
        self.assertEqual(set(cases), set(run.CASES))
        self.assertTrue(all(len(rows) == 41 for rows in cases.values()))
        for key, value in (("rounds", 42), ("elapsed_s", 301), ("flags", {}),
                           ("runs", data["runs"][:-1]), ("telemetry", data["telemetry"][1:])):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.check({**data, key: value}, limits)
        with self.assertRaises(ValueError):
            audit.check(data, {**limits, "exit_code": 1})
        data["runs"][0]["events"] = [0]*6
        with self.assertRaises(ValueError):
            audit.check(data, limits)
