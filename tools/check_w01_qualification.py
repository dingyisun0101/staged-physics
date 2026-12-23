#!/usr/bin/env python3
"""Recalculate the W01 gates from archived samples without running the backends."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ("cpu1", "cpu4", "cuda", "mixed")
STAGED = ("cpu1", "cpu4", "cuda", "automatic")
JOBS = [f"native-{p}" for p in NATIVE] + [f"staged-{p}" for p in STAGED]


def require(test, message):
    if not test:
        raise ValueError(message)


def check(path):
    data = json.loads(path.read_text())
    reference = ROOT / "docs/verification/w01-native.json"
    protocol = ROOT / "verification/w01/QUALIFICATION.md"
    for file, key in [(reference, "reference_record_sha256"), (protocol, "protocol_sha256")]:
        require(sha256(file.read_bytes()).hexdigest() == data[key], key)
    cases = data["cases"]
    expected = json.loads(reference.read_text())["cases"]
    require(set(cases) == set(expected) == {"compact", "large"}, "wrong workloads")
    require(data["rounds"] == 19 and data["upper_rank"] == 14, "wrong sample size or rank")
    rng = random.Random(20261223)
    for i in range(20):
        for name in (("compact", "large") if i % 2 == 0 else ("large", "compact")):
            case = cases[name]
            require(len(case["rounds"]) == 19, "wrong round count")
            block = case["rounds"][i-1] if i else case["warmup"]
            order = JOBS.copy()
            if i:
                rng.shuffle(order)
            require([r["key"] for r in block] == order, f"{name} round {i} order")
            for row in block:
                key = row["key"]
                require(row["sha256"] == expected[name]["reference_sha256"], key)
                t = row["times"]
                require(len(t) == 4 and min(t) > 0 and sum(t[:3]) == t[-1], key)
                if key.startswith("staged-"):
                    provider = {"staged-cpu1": "host", "staged-cpu4": "rayon"}.get(key, "cuda-rk4")
                    require(row["dispatch"].startswith(f"provider={provider} "), key)
                elif key in ("native-cuda", "native-mixed"):
                    require("CUDA device 0:" in row["dispatch"], key)
    passed = True
    for name, case in cases.items():
        samples = [{r["key"]: r["times"] for r in block} for block in case["rounds"]]
        for job in JOBS:
            values = [median(r[job][i] for r in samples) for i in range(4)]
            require(values == case["medians"][job], job)
        results = case["comparisons"]
        require(len(results) == 8, "expected eight comparisons per workload")
        for staged, eligible in zip(STAGED, [NATIVE[:1], NATIVE[:2], ("cuda",), NATIVE]):
            for native in eligible:
                key = f"{staged}/{native}"
                ratios = sorted(Fraction(r[f"staged-{staged}"][1], r[f"native-{native}"][1])
                                for r in samples)
                bound = ratios[-6]
                row = results[key]
                require(Fraction(row["upper_fraction"]) == bound and row["upper"] == float(bound)
                        and row["median"] == float(ratios[9]), key)
                require(row["pass"] == (10 * bound.numerator <= 11 * bound.denominator), key)
                passed &= row["pass"]
                print(f"{name:7} {key:17} median {float(ratios[9]):.5f} upper {float(bound):.5f}")
    require(data["passed"] == passed, "inconsistent aggregate")
    print("All 320 output records and 16 comparisons verified")
    if not passed:
        raise SystemExit("Performance gate remains open")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, nargs="?",
                        default=ROOT / "docs/verification/w01-paired.json")
    check(parser.parse_args().receipt)
