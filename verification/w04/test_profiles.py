"""Independent checks on frozen costs and validation inputs."""
import unittest

import holdout
import network
import profiles as p


class Profiles(unittest.TestCase):
    def test_design(self):
        self.assertEqual(tuple(p.SIZES), (56, 76, 92, 96, 100, 108, 112, 120, 192, 352))
        for family in p.SEEDS:
            profile = p.design(family)
            points = profile["points"]
            self.assertEqual([point[0] for point in points], [n*n for n in holdout.SIZES])
            keys = list(holdout.schedule(family, sizes=p.SIZES, seed=p.SEEDS[family]))
            self.assertEqual(len(keys), 860)
            self.assertEqual(len(set(keys)), 860)
            for n, (_, host, resident) in zip(holdout.SIZES, points, strict=True):
                if family == "network":
                    resident += network.charge(network.exchange(n, 1, 1, 1), profile["transfer"])
                self.assertEqual(p.estimate(profile, n), [host, resident])
            for outside in [44, 548]:
                with self.assertRaises(ValueError):
                    p.estimate(profile, outside)

    def test_recorded_costs_and_provider(self):
        for family, n, pair in (("radial", 112, [1050011963, 1031880779]),
                                ("network", 100, [980733314, 982713082])):
            key = (5, n, "automatic")
            data = dict(family=family, profile=p.design(family))
            provider = "host" if family == "network" else "cuda-particle-rk4"
            row = dict(round=5, n=n, job="automatic", provider=provider, ns=[1, 2, 3, 6],
                       projected_ps=pair, sha256="digest")
            p.check(data, row, key, "digest")
            for changed in [dict(provider="other"), dict(projected_ps=None),
                            dict(projected_ps=[pair[0], pair[1]+1])]:
                with self.assertRaises(ValueError):
                    p.check(data, {**row, **changed}, key, "digest")


if __name__ == "__main__":
    unittest.main()
