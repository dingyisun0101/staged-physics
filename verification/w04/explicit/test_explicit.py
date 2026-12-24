"""Freeze the pairing, the independent controls and the measurements eligible for scoring."""
from hashlib import sha256
import json
import unittest

from collect_explicit import DESIGN, study


class Explicit(unittest.TestCase):
    def test_schedule_and_outputs(self):
        order = list(study.schedule(DESIGN))
        self.assertEqual(len(order), 5160)
        self.assertEqual(order, list(study.schedule(DESIGN)))
        self.assertEqual(len({study.raw_path(k, DESIGN) for k in order}), len(order))
        self.assertTrue(all(study.raw_path(k, DESIGN).parent == DESIGN.folder for k in order))
        for i in range(-1, 42):
            self.assertCountEqual([k[1:] for k in order if k[0] == i],
                                  [(f, n, v, j) for n in study.SIZES for f in study.BINS
                                   for v, j in DESIGN.cases(n)])

    def test_matrix(self):
        controls = {("current/plain", j) for j in ("workers2", "workers3", "workers4",
                                                  "exact2", "exact3")}
        for engine in ("current", "join", "targeted"):
            controls.update((engine+"/plain", "shared"+str(i)) for i in (2, 3, 4))
            controls.update((engine+"/trace", "shared"+str(i)) for i in (2, 3))
        for n in study.SIZES:
            self.assertCountEqual(controls, DESIGN.cases(n))

    def test_trace_must_be_present(self):
        refs = study.references()
        for engine in ("current", "join", "targeted"):
            key = -1, "network", 60, engine+"/trace", "shared3"
            row = dict(round=-1, family="network", n=60, job=key[-1], variant=key[-2],
                       provider="rayon", capacity=4, workers=3,
                       ranked=[[3, 1], [1, 10], [2, 20], [4, 40]], cpu_ps=[10, 1],
                       sha256=sha256(refs[0]["network", 60]).hexdigest(), events=[0]*6,
                       ns=[1, 100, 2, 103], shape=[512, 3, 8], trace_ns=[1, 90, 3, 200, 35, 60, 15])
            study.validate(row, key, refs)
            for field, value in (("shape", None), ("capacity", 3), ("variant", engine+"/plain"),
                                 ("trace_ns", [1, 90, 3, 200, 35, 60, 70])):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    study.validate({**row, field: value}, key, refs)

    def test_archive_and_provenance(self):
        import audit_explicit as audit
        cases = audit.replay()
        self.assertEqual(len(cases), 120)
        self.assertTrue(all([r["round"] for r in rows] == list(range(1, 42))
                            for rows in cases.values()))
        data, limits = [json.loads((audit.ARCHIVE / name).read_bytes())
                        for name in ("receipt.json", "limits.json")]
        data["runs"][0]["variant"] = "join/plain"
        with self.assertRaises(ValueError):
            audit.base.check(data, limits, design=DESIGN, driver=audit.DRIVER)

    def test_paired_ratio_ranks(self):
        from fractions import Fraction
        import audit_explicit as audit
        self.assertEqual(audit.ratios(list(range(1, 42)), [10]*41),
                         [Fraction(v, 10) for v in (21, 14, 28)])
        self.assertGreater(audit.ratios([110000001]*41, [100000000]*41)[-1], Fraction(11, 10))
        with self.assertRaises(ValueError):
            audit.ratios([1]*40, [1]*40)
        contrasts = list(audit.contrasts())
        self.assertEqual(len(set(contrasts)), len(contrasts))
        for engine in ("join", "targeted"):
            for width in (2, 3, 4):
                job = "shared"+str(width)
                self.assertIn((engine+"/plain", job, "current/plain", job), contrasts)
