"""Check the frozen paired design and trace consistency independently of collection."""
from hashlib import sha256
import json
import unittest

import collect_dispatch as study


class Dispatch(unittest.TestCase):
    def test_paired_design(self):
        schedule = list(study.schedule())
        self.assertEqual(len(schedule), 5160)
        self.assertEqual(len(set(schedule)), len(schedule))
        self.assertEqual(schedule, list(study.schedule()))
        self.assertEqual([len(study.cases(n)) for n in study.SIZES], [16, 20, 24])
        for i in range(-1, 42):
            self.assertCountEqual([key[1:] for key in schedule if key[0] == i],
                                  [(f, n, v, j) for n in study.SIZES for f in study.BINS
                                   for v, j in study.cases(n)])

    def test_trace_checks(self):
        refs = study.references()
        raw, events = refs[0]["network", 60], refs[1][60]
        key = -1, "network", 60, "trace", "workers3"
        row = dict(round=-1, family="network", n=60, job="workers3", variant="trace",
                   provider="native-workers", capacity=3, workers=3, ranked=[], cpu_ps=None,
                   sha256=sha256(raw).hexdigest(), events=events, ns=[1, 100, 2, 103],
                   shape=[512, 3, 8], trace_ns=[1, 90, 3, 200, 35, 60, 15])
        study.validate(row, key, refs)
        for key_name, value in dict(workers=2, events=[0]*6, shape=[512, 3, 7],
                                    sha256="", trace_ns=[1, 90, 3, 271, 35, 60, 15]).items():
            with self.subTest(field=key_name), self.assertRaises(ValueError):
                study.validate({**row, key_name: value}, key, refs)

    def test_archive_and_controls(self):
        import audit_dispatch as audit
        data, limits = [json.loads((audit.ARCHIVE / name).read_bytes())
                        for name in ("receipt.json", "limits.json")]
        cases = audit.check(data, limits)
        self.assertEqual(len(cases), 120)
        self.assertTrue(all(len(v) == 41 for v in cases.values()))
        self.assertEqual(sum(len(list(audit.contrasts(n))) for n in study.SIZES), 79)
        for field, value in (("complete", False), ("elapsed_s", 301),
                             ("seed", 0), ("runs", data["runs"][:-1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.check({**data, field: value}, limits)
        with self.assertRaises(ValueError):
            audit.check(data, {**limits, "exit_code": 1})
        data["runs"][0], data["runs"][1] = data["runs"][1], data["runs"][0]
        with self.assertRaises(ValueError):
            audit.check(data, limits)

    def test_time_decomposition_and_pairing(self):
        import audit_dispatch as audit
        m = audit.intervals({"ns": [20, 120, 10, 150], "trace_ns": [3, 80, 4, 100, 70, 30, 20]})
        self.assertEqual((m["exposed_ns"], m["iterator_ns"], m["outside_ns"]), (7, 87, 33))
        self.assertEqual(m["full_pct"], 25)
        self.assertEqual(audit.difference(list(range(41)), [20]*41), [0, -7, 7])
        with self.assertRaises(ValueError):
            audit.difference([1]*40, [1]*40)
