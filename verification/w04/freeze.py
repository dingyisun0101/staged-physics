"""Fit fixed nonnegative per-step costs from an excluded W04 diagnostic."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

from radial import JOBS, MATCHES, RANK, ROUNDS, SEED, STEPS, check_payload, validate


def fit(times):
    """Fit ns per step against n squared, then round to whole ps/slot and ns."""
    (a, b), (x, y) = [n*n for n in STEPS], [Fraction(times[n], steps) for n, steps in STEPS.items()]
    slope = (y - x) / (b - a)
    fixed = x - slope*a
    if fixed < 0:
        slope, fixed = (a*x + b*y) / (a*a + b*b), 0
    if slope < 0:
        slope, fixed = 0, (x + y)/2
    return round(1000*slope), round(fixed)


def freeze(data):
    if data["phase"] != "diagnostic" or not data.get("complete") or data["elapsed_s"] > 90:
        raise ValueError("expected one complete diagnostic")
    digests = {str(n): check_payload(n, bytes.fromhex(data["payloads"][str(n)])) for n in STEPS}
    jobs = ((0, n, job) for n in STEPS for job in JOBS)
    for row, key in zip(data["runs"], jobs, strict=True):
        validate(row, key, data["projection"], digests[str(key[1])])
    (cpu, cf), (gpu, gf) = [
        fit({row["n"]: row["ns"][1] for row in data["runs"] if row["job"] == job})
        for job in ("cpu", "gpu")]
    return {"binary_sha256": data["binary_sha256"], "lock_sha256": data["lock_sha256"],
            "projection": [cpu, gpu, cf, gf], "payload_sha256": digests,
            "steps": {str(n): steps for n, steps in STEPS.items()},
            "jobs": list(JOBS), "references": {k: list(v) for k, v in MATCHES.items()},
            "rounds": ROUNDS, "rank": RANK, "seed": SEED}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = freeze(json.loads(args.diagnostic.read_text()))
    with args.destination.open("x") as file:
        print(json.dumps(result, indent=2), file=file)
