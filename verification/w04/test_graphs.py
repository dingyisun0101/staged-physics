"""Check that graph qualification can be replayed and corrupted records fail closed."""
from copy import deepcopy
import unittest

from audit import ARCHIVE, read
from audit_graphs import FAMILIES, ROOT, verify


class GraphReceipts(unittest.TestCase):
    def test_replay_and_tampering(self):
        for family in FAMILIES:
            folder = ROOT / family
            inputs = [read(folder / name) for name in (
                "diagnostics.json", "limits.json", "freeze.json", "qualification.json")]
            inputs.append(read(ARCHIVE / f"w04-{family}.json"))
            self.assertGreater(verify(family, *inputs), 0)
            # Keep the recorded fit and check that independent changes to
            # build identity, payloads, measurement order or decisions fail.
            for mistake in ("binary", "payload", "order", "decision", "limit"):
                with self.subTest(family=family, mistake=mistake):
                    cases, limits, design, scored, old = deepcopy(inputs)
                    if mistake == "binary":
                        scored["binary_sha256"] = "different"
                    elif mistake == "payload":
                        old["payloads"]["64"] = ""
                    elif mistake == "order":
                        scored["runs"].reverse()
                    elif mistake == "limit":
                        limits[-1]["exit_code"] = 1
                    else:
                        ratio = scored["results"]["512"]["recurring_ratios"]["cpu/indexed"]
                        ratio["pass"] = not ratio["pass"]
                    with self.assertRaises(ValueError):
                        verify(family, cases, limits, design, scored, old)


if __name__ == "__main__":
    unittest.main()
