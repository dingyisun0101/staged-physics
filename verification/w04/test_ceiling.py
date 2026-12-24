"""Protocol and placement checks for the W04 worker ceiling comparison."""
import unittest

import ceiling as c


class WorkerPanel(unittest.TestCase):
    def test_fixed_design(self):
        self.assertTrue(set(c.TRAIN).isdisjoint(c.TEST))
        self.assertEqual(set(c.STEPS.values()), {128})
        for f in c.SEEDS:
            keys = list(c.schedule(f))
            self.assertEqual(len(keys), 1461)
            self.assertEqual(len(set(keys)), 1461)
            self.assertEqual(sum(i > 0 for i, _, _ in keys), 1254)
            self.assertEqual(sum(map(len, c.matches(f).values())), 14)
            self.assertEqual(c.affinity("shared2"), c.affinity("workers4"))
            self.assertEqual(c.affinity("indexed"), [2])
            for width, job in enumerate(c.SHARED, 2):
                for n in c.STEPS:
                    ps = c.parallel.projected(c.profile_for({}, job), n)
                    self.assertEqual(ps.index(min(ps)) + 1, width)

    def test_rank_and_grant_are_separate(self):
        key = (1, 16, "automatic")
        d = {"family": "radial", "profile": {"transfer": [], "points": [
            [64, 100, 220, 200, 220, 150], [448, 400, 80, 100, 140, 150]]}}
        row = dict(round=1, n=16, job="automatic", affinity=c.CPUS, capacity=4,
                   workers=2, ranked=[[2, 150], [3, 150], [4, 180], [1, 250]],
                   ns=[1, 2, 3, 6], provider="rayon", sha256="digest",
                   cpu_ps=[250, 150], device_ps=[150, 150])
        c.validate(d, row, key, "digest")
        for change in (dict(workers=3), dict(capacity=2), dict(provider="host"),
                       dict(ranked=row["ranked"][:-1]), dict(device_ps=[250, 150])):
            with self.assertRaises(ValueError):
                c.validate(d, {**row, **change}, key, "digest")

    def test_reject_changed_evidence(self):
        from copy import deepcopy
        from audit import read
        import audit_ceiling as audit
        for family in c.SEEDS:
            data = audit.audit(family)
            folder = audit.ROOT / family
            limits, frozen = (read(folder / name) for name in ("limits.json", "frozen.json"))
            self.assertEqual(sum(len(v["recurring_ratios"]) for v in data["results"].values()), 84)
            for fault in ("width", "capacity", "rank", "calibration", "cost", "verdict", "order", "payload"):
                with self.subTest(family=family, fault=fault):
                    bad = deepcopy(data)
                    row = next(r for r in bad["runs"] if r["job"] == "automatic" and r["round"] == 1)
                    if fault == "width":
                        row["workers"] += 1
                    elif fault == "capacity":
                        row["capacity"] -= 1
                    elif fault == "rank":
                        row["ranked"].reverse()
                    elif fault == "calibration":
                        bad["profile"]["points"][0][3] += 1
                    elif fault == "cost":
                        row["device_ps"][1] += 1
                    elif fault == "verdict":
                        r = bad["results"]["512"]["recurring_ratios"]["automatic/workers4"]
                        r["pass"] = not r["pass"]
                    elif fault == "order":
                        bad["runs"][-2:] = reversed(bad["runs"][-2:])
                    else:
                        row["sha256"] = "bad digest"
                    with self.assertRaises(ValueError):
                        audit.verify(family, bad, limits, frozen)
