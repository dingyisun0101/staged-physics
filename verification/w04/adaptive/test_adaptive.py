"""Validate the paired design and archive writes without launching any benchmark."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import collect_adaptive as study


class Protocol(unittest.TestCase):
    def test_design(self):
        keys = list(study.schedule())
        self.assertEqual(keys, list(study.schedule()))
        self.assertEqual(len(keys), 5566)
        self.assertEqual(len(set(keys)), len(keys))
        for family, sizes in study.MODELS.items():
            for n in sizes:
                block = [(i, v, j) for i, f, count, v, j in keys if (f, count) == (family, n)]
                self.assertEqual(block[0], (-1, "fixed", "direct"))
                self.assertEqual(len(block), 253)
                for index in range(-1, 20):
                    self.assertCountEqual([(v, j) for i, v, j in block if i == index and j != "direct"],
                                          [(v, j) for v in study.build.VARIANTS for j in study.JOBS])
            if family == "network":
                self.assertTrue(all(n % 4 == 0 for n in sizes))

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(study, "FOLDER", Path(tmp)):
            data = {"seed": study.SEED, "models": {
                f: {"family": f, "payloads": {}, "runs": []} for f in study.MODELS}}
            for i in range(3):
                study.persist(data, time.monotonic())
                self.assertEqual(json.loads((Path(tmp)/"receipt.json").read_bytes()), data)
                data["models"]["radial"]["runs"].append({"seq": i})

    def test_replay(self):
        from copy import deepcopy
        import audit_adaptive as audit
        data, limits = [json.loads((audit.ARCHIVE / "corrected" / path).read_bytes())
                        for path in ("receipt.json", "limits.json")]
        audit.verify(data, limits)
        with self.assertRaises(ValueError):
            audit.verify(data, limits, attempt="original")
        results = list(audit.analyze(data))
        self.assertEqual(len(results), 22)
        for _, _, result in results:
            self.assertEqual(len(result["recurring_ratios"]), 15)
            self.assertEqual(len(result["median_ns"]), 12)
        for field, value in (("rounds", 20), ("elapsed_s", 301), ("sizes", {})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.verify({**data, field: value}, limits)
        with self.assertRaises(ValueError):
            audit.verify(data, {**limits, "exit_code": 1})
        for field, value in (("variant", "fixed"), ("workers", 1), ("ranked", []),
                             ("seq", 0), ("ns", [1, 2, 3, 4]), ("sha256", "")):
            bad = deepcopy(data)
            row = next(r for r in bad["models"]["network"]["runs"]
                       if r["round"] > 0 and r["job"] == "shared3" and r["variant"] == "adaptive")
            row[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.verify(bad, limits)
