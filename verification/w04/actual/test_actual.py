"""Test the CPU grant, fit and holdout boundaries without launching a benchmark."""
from copy import deepcopy
from hashlib import sha256
import unittest

import collect_actual as run


def samples():
    return [dict(round=i, family=f, n=n, variant=v, job=j,
                 ns=[0, 128*(n+run.WIDTHS.index(j)+int(v[-1])+i+5), 0, 0])
            for i, f, n, v, j in run.schedule() if i in run.CALIBRATION]


class Calibration(unittest.TestCase):
    def test_schedule(self):
        keys = list(run.schedule())
        self.assertEqual(keys, list(run.schedule()))
        self.assertEqual(len(keys), 7434)
        self.assertEqual(len(set(run.cpu.raw_path(k, run.DESIGN) for k in keys)), len(keys))
        self.assertEqual(set(run.TEST)-set(run.TRAIN), {16, 28, 60})
        self.assertEqual(len(run.cpu.references(run.SIZES)[0]), 20)
        for i in range(-9, 20):
            cells = [(f, n, v, j) for f in run.BINS for n in (run.TRAIN if i < -1 else run.TEST)
                     for v, j in run.cases(i < -1)]
            self.assertCountEqual(cells, [k[1:] for k in keys if k[0] == i])
        self.assertFalse(any(j == "automatic" for _, j in run.cases(True)))

    def test_fit_is_capacity_specific_and_ignores_validation(self):
        rows = samples()
        profiles = run.fit(rows)
        self.assertEqual(profiles["radial"]["host2"][0], [64, 10000, 11000])
        self.assertEqual(profiles["network"]["host4"][0], [64, 12000, 13000, 14000, 15000])
        self.assertEqual(profiles, run.fit(rows+[dict(round=i) for i in (-9, -1, 0, 1, 19)]))
        for bad in (rows[1:], rows+rows[:1]):
            with self.assertRaises(ValueError):
                run.fit(bad)

    def test_projection_and_evidence(self):
        refs = run.cpu.references(run.SIZES)
        profiles = {"radial": {"host3": [[64, 10, 30, 2], [448, 20, 6, 34]]}}
        key = (1, "radial", 16, "host3", "automatic")
        row = dict(round=1, family="radial", n=16, variant="host3", job="automatic",
                   affinity=run.cpu.CPUS, capacity=3, workers=1, ranked=[[1,15],[2,18],[3,18]],
                   cpu_ps=[15,18], events=None, provider="host", ns=[1, 2, 3, 6],
                   sha256=sha256(refs[0]["radial", 16]).hexdigest())
        run.validate(row, key, refs, profiles)
        for field, value in dict(capacity=4, workers=2, cpu_ps=[15, 17], provider="rayon", ranked=[],
                                 sha256="", ns=[1, 2, 3, 5], affinity=[2], events=[0]*6).items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                run.validate({**row, field: value}, key, refs, profiles)
        changed = deepcopy(profiles)
        changed["radial"]["host3"][0][1] += 1
        with self.assertRaises(ValueError):
            run.validate(row, key, refs, changed)

    def test_replay_and_corruption(self):
        import audit_actual as audit
        import json
        profiles, cases = audit.replay()
        self.assertEqual(len(cases), 306)
        self.assertTrue(all([r["round"] for r in rows] == list(range(1, 20))
                            for rows in cases.values()))
        data, limits = [json.loads((audit.ARCHIVE / name).read_bytes())
                        for name in ("receipt.json", "limits.json")]
        for field, value in (("elapsed_s", 301), ("seed", 0), ("runs", data["runs"][:-1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check({**data, field: value}, limits, profiles)
        with self.assertRaises(ValueError):
            audit.check(data, {**limits, "exit_code": 1}, profiles)
        row = next(r for r in data["runs"] if r["job"] == "automatic" and r["round"] == 1)
        row["workers"] = 0
        with self.assertRaises(ValueError):
            audit.check(data, limits, profiles)

    def test_borrowing_keeps_serial_and_uses_each_exact_pool(self):
        import audit_actual as audit
        profiles = {v: [[n, *values] for n in (64, 256)]
                    for v, values in (("host2", [2, 4]), ("host3", [7, 8, 6]),
                                      ("host4", [9, 7, 8, 5]))}
        self.assertEqual([audit.borrowed(profiles, 12, c) for c in run.CAPS], [1, 2, 2])

    def test_eligible_controls_and_upper_bound(self):
        import audit_actual as audit
        cases = {("radial", 16, v, j): [dict(ns=[1, 100, 1, 102]) for _ in range(19)]
                 for v, j in run.cases(False)}
        for i in range(6):
            cases["radial", 16, "host2", "automatic"][i]["ns"] = [1, 111, 1, 113]
        native, staged, _, pairs = audit.compare(cases, "radial", 16, 2)
        self.assertEqual(native, ("direct", "indexed", "workers2"))
        self.assertEqual(staged, ("cpu", "shared2"))
        self.assertEqual(len(pairs), 5)
        self.assertFalse(pairs["automatic/direct"]["pass"])
        cases["radial", 16, "host2", "automatic"][0]["ns"] = [1, 110, 1, 112]
        self.assertTrue(audit.compare(cases, "radial", 16, 2)[3]["automatic/direct"]["pass"])
