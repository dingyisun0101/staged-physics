"""Check the fixed holdout design and the automatic-only scoring rule offline."""
from copy import deepcopy
from hashlib import sha256
import struct
import unittest

import holdout as h


class Holdout(unittest.TestCase):
    def test_fixed_plan(self):
        self.assertEqual(tuple(h.SIZES), (48, 68, 84, 88, 128, 320, 544))
        self.assertEqual(set(h.SIZES.values()), {128})
        for family, expected, first in (("radial", h.radial.provider, 68),
                                        ("network", h.network.expected, 88)):
            fit = h.design(family)
            self.assertEqual(set(fit["steps"]), {"64", "512"})
            self.assertEqual(next(n for n in range(4, 545, 4)
                                  if expected("automatic", n, fit["projection"]) != "host"), first)
            keys = list(h.schedule(family))
            self.assertEqual(len(keys), 602)
            self.assertEqual(len(set(keys)), len(keys))
            for n in h.SIZES:
                for index in range(-1, 20):
                    self.assertCountEqual([j for i, m, j in keys if (i, m) == (index, n)],
                                          h.protocol(family).JOBS if index < 0 else h.strategies(family))

    def test_scoring(self):
        fit = h.design("radial")
        data = dict(family="radial", projection=fit["projection"], seed=10406,
                    fit_sha256=h.FITS["radial"], lock_sha256=fit["lock_sha256"],
                    steps={str(n): 128 for n in h.SIZES}, payloads={}, runs=[])
        for n in h.SIZES:
            initial = sum((2+i%3)*((i%7-3)**2 + (i%5-2)**2) for i in range(n)) / 256
            raw = struct.pack("<Qdd", 128, 2., initial) + bytes(64 + 32*n)
            data["payloads"][str(n)] = raw.hex()
        for i, n, job in h.schedule("radial"):
            # At 48 the fourteenth pair is exactly on the cutoff. Elsewhere
            # only thirteen qualify. Excluded automatic runs are much faster.
            ns = 100
            if job == "automatic":
                ns = 1 if i <= 0 else (110 if i <= (14 if n == 48 else 13) else 111)
            data["runs"].append(dict(
                round=i, n=n, job=job, ns=[1, ns, 1, ns+2],
                provider=h.radial.provider(job, n, fit["projection"]),
                sha256=sha256(bytes.fromhex(data["payloads"][str(n)])).hexdigest()))
        for n, case in h.analyze(data).items():
            ratios = case["recurring_ratios"]
            self.assertEqual(len(ratios), 3)
            for result in ratios.values():
                self.assertEqual(result["pass"], n == "48")
        for error in ("missing", "provider", "fit"):
            bad = deepcopy(data)
            if error == "missing":
                bad["runs"].pop()
            elif error == "provider":
                bad["runs"][-1]["provider"] = "other"
            else:
                bad["projection"][0] += 1
            with self.subTest(error=error), self.assertRaises(ValueError):
                h.analyze(bad)


if __name__ == "__main__":
    unittest.main()
