"""Check fixed inputs and ranking independently of the recorded hardware."""
import unittest

import parallel as p


class Parallel(unittest.TestCase):
    def test_schedule(self):
        self.assertTrue(set(p.TRAIN).isdisjoint(p.TEST))
        self.assertEqual(set(p.STEPS.values()), {128})
        for f in p.SEEDS:
            keys = list(p.schedule(f))
            self.assertEqual(len(keys), 780)
            self.assertEqual(len(set(keys)), len(keys))
            self.assertEqual(sum(i > 0 for i, _, _ in keys), 665)
            self.assertEqual(sum(map(len, p.matches(f).values())), 8)
            self.assertEqual(p.affinity("workers"), p.affinity("pool"))

    def test_compare_both_hosts_before_gpu(self):
        key = (1, 10, "automatic")
        profile = dict(points=[[50, 100, 300, 220], [150, 500, 100, 240]], transfer=[])
        data = dict(family="radial", profile=profile)
        row = dict(round=1, n=10, job="automatic", affinity=p.CPUS, provider="rayon",
                   ns=[1, 2, 3, 6], sha256="digest", cpu_ps=[300, 200], device_ps=[200, 230])
        p.validate(data, row, key, "digest")
        for error in [dict(provider="cuda-particle-rk4"), dict(cpu_ps=[200, 300]),
                      dict(device_ps=[300, 230]), dict(affinity=[2])]:
            with self.assertRaises(ValueError):
                p.validate(data, {**row, **error}, key, "digest")
        profile.update(transfer=[0, 0, 1])
        self.assertEqual(p.projected(profile, 10), [300, 200, 2230])

    def test_published_comparisons(self):
        from copy import deepcopy
        import audit_parallel as audit
        from audit import read
        for family in p.SEEDS:
            data = audit.audit(family)
            limits = read(audit.ROOT / family / "limits.json")
            self.assertEqual(len(list(audit.summary(data))), len(p.TEST))
            for fault in ("cost", "calibration", "placement", "affinity", "verdict", "missing"):
                with self.subTest(family=family, fault=fault):
                    bad = deepcopy(data)
                    row = next(r for r in bad["runs"] if r["job"] == "automatic" and r["round"] > 0)
                    if fault == "cost":
                        row["device_ps"][0] += 1
                    elif fault == "calibration":
                        bad["profile"]["points"][-1][2] += 1
                    elif fault == "placement":
                        row["provider"] = "wrong"
                    elif fault == "affinity":
                        row["affinity"] = [2]
                    elif fault == "missing":
                        bad["runs"].pop()
                    else:
                        ratio = bad["results"]["16"]["recurring_ratios"]["pool/workers"]
                        ratio["pass"] = not ratio["pass"]
                    with self.assertRaises(ValueError):
                        audit.verify(family, bad, limits)


if __name__ == "__main__":
    unittest.main()
