"""Train on the previous holdout, freeze before measuring, and score fresh sizes."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import time

import audit_holdout
import holdout
import measure
import network
import radial
from audit import read

SIZES = dict.fromkeys((56, 76, 92, 96, 100, 108, 112, 120, 192, 352), 128)
SEEDS = {"radial": 10408, "network": 10409}
ROOT = Path(__file__).resolve().parent / "profiles"
TRAINING = {
    "radial": "e4e4e094f9b597f2d05f8d032107ec590592124be96513c3f6882615a0c978df",
    "network": "fe90530f5df6a1d9e97f90628982ba93cdc373d09858c99cd4d5753ceb596b87",
}
LOCK = "c22a4fa50a7d9a1d7bcf600cfa6375d0311a48163d24101b9be4fcec0cf4bad3"


def nearest(value):
    """Positive rational to whole picoseconds, nearest with half rounded up."""
    return int(value + Fraction(1, 2))


def train(family):
    if (measure.digest(audit_holdout.ROOT / family / "receipt.json") != TRAINING[family]
            or set(SIZES).intersection(holdout.SIZES) or set(SIZES).intersection(radial.STEPS)):
        raise ValueError("training source or validation sizes changed")
    data = audit_holdout.audit(family)
    mixed = family == "network"
    prices = data["projection"][4:]
    points = []
    for n, steps in holdout.SIZES.items():
        times = data["results"][str(n)]["median_ns"]
        host = times["indexed"][1]*1000
        gpu = times["hybrid" if mixed else "cuda"][1]*1000
        if mixed:
            changes, impulses = next(r["updates"] for r in data["runs"]
                                     if r["round"] == -1 and r["n"] == n and r["job"] == "hybrid")
            gpu -= network.charge(network.exchange(n, steps, changes, impulses), prices)
        if min(host, gpu) <= 0:
            raise ValueError("nonpositive base cost")
        points.append([n*n, nearest(Fraction(host, steps)), nearest(Fraction(gpu, steps))])
    return {"training_sha256": TRAINING[family], "points": points, "transfer": prices,
            "provider": network.MIXED if mixed else "cuda-particle-rk4"}


def design(family):
    profile = read(ROOT / f"{family}.json")
    if profile != train(family):
        raise ValueError("frozen profile disagrees with training data")
    return profile


def estimate(profile, n):
    """Independent rational interpolation, including the full network bound once."""
    points = profile["points"]
    for a, b in zip(points, points[1:]):
        if a[0] <= n*n <= b[0]:
            fraction = Fraction(n*n-a[0], b[0]-a[0])
            costs = [nearest(a[j]+fraction*(b[j]-a[j])) for j in (1, 2)]
            if profile["transfer"]:
                costs[1] += network.charge(network.exchange(n, 1, 1, 1), profile["transfer"])
            return costs
    raise ValueError("outside profile")


def check(data, row, key, digest):
    _, n, job = key
    profile = data["profile"]
    costs = estimate(profile, n)
    if job in holdout.strategies(data["family"])[:3]:
        expected = "native-" + job
    elif job == "cpu" or (job == "automatic" and costs[0] <= costs[1]):
        expected = "host"
    else:
        expected = profile["provider"]
    if row["projected_ps"] != (costs if job in ("gpu", "mixed", "automatic") else None):
        raise ValueError(f"wrong plan costs for {key}")
    radial.validate_sample(row, key, expected, digest)


def analyze(data):
    family = data["family"]
    if (data["profile"] != design(family) or data["lock_sha256"] != LOCK
            or data["seed"] != SEEDS[family]
            or data["steps"] != {str(n): s for n, s in SIZES.items()}):
        raise ValueError("profile campaign changed")
    return holdout.score(data, SIZES, SEEDS[family], check)


def invoke(data, key, folder, deadline):
    index, n, job = key
    profile = data["profile"]
    path = folder / f"{index}-{n}-{job}.bin"
    mixed = data["family"] == "network"
    args = ["taskset", "-c", "2", network.BINARY if mixed else measure.BINARY,
            job, str(n), path, "profile"]
    args.extend(",".join(map(str, point)) for point in profile["points"])
    if mixed:
        args.extend([*map(str, profile["transfer"]), data["phase"]])
    output = subprocess.check_output(args, text=True, timeout=deadline-time.monotonic())
    first, *extra = output.splitlines()
    provider, *fields = first.split(maxsplit=5)
    row = {"round": index, "n": n, "job": job, "provider": provider,
           "ns": list(map(int, fields[:4])), "sha256": measure.digest(path),
           "projected_ps": json.loads(extra[0]) if extra else None}
    data["runs"].append(row)
    if len(extra) > 1 or len(fields) != (5 if mixed else 4):
        raise ValueError(f"unexpected timer output for {key}")
    if mixed and job in network.JOBS[:3]:
        events, _ = json.JSONDecoder().raw_decode(fields[-1])
        row["updates"] = events[-2:]
        if index == -1:
            row["events"] = dict(zip(network.EVENTS, events, strict=True))
    raw = path.read_bytes().hex()
    if raw != data["payloads"].setdefault(str(n), raw):
        raise ValueError(f"bit mismatch for {key}")
    return row


def collect(family, folder):
    start = time.monotonic()
    data = measure.metadata(network.BINARY if family == "network" else measure.BINARY)
    original = read(audit_holdout.ROOT / family / "receipt.json")
    if (data["dirty"] or data["lock_sha256"] != LOCK or any(
            data[k] != original[k] for k in ("cpu", "gpu", "nvrtc", "rustc", "cargo", "flags", "affinity"))):
        raise ValueError("need a clean build with the pinned dependencies and training environment")
    data.update(family=family, seed=SEEDS[family], profile=design(family),
                steps={str(n): s for n, s in SIZES.items()},
                phase="preflight", runs=[], payloads={}, telemetry=[])
    holdout.run(folder, data, start, SIZES, invoke, check, analyze)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=SEEDS)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    collect(args.family, args.folder)
