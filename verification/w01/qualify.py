#!/usr/bin/env python3
"""Fixed paired W01 qualification. See QUALIFICATION.md for the frozen design."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile

from collect import CASES, metadata, output

ROUNDS = 19
RANK = 14
SEED = 20261223
NATIVE = ("cpu1", "cpu4", "cuda", "mixed")
STAGED = ("cpu1", "cpu4", "cuda", "automatic")
MATCHES = {"cpu1": ("cpu1",), "cpu4": ("cpu1", "cpu4"), "cuda": ("cuda",),
           "automatic": NATIVE}
AFFINITY = {"cpu1": "2", "cpu4": "0,2,4,6", "cuda": "2", "mixed": "0,2,4,6",
            "automatic": "0,2,4,6"}
PROVIDERS = {"cpu1": "host", "cpu4": "rayon", "cuda": "cuda-rk4", "automatic": "cuda-rk4"}
JOBS = [f"native-{p}" for p in NATIVE] + [f"staged-{p}" for p in STAGED]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sample(binaries, key, case, path, expected):
    """Preserve all costs charged by each process, along with the actual dispatch."""
    family, provider = key.split("-")
    command = ["taskset", "-c", AFFINITY[provider], binaries[family],
               "sample", provider, case, path]
    done = subprocess.run(command, text=True, capture_output=True, timeout=60)
    if done.returncode:
        raise RuntimeError(f"{key} exit {done.returncode} {done.stderr}")
    dispatch = done.stderr.strip()
    if family == "staged" and not dispatch.startswith(f"provider={PROVIDERS[provider]} "):
        raise RuntimeError(f"unexpected dispatch for {key} {dispatch}")
    if provider in ("cuda", "mixed") and family == "native" and "CUDA device 0:" not in dispatch:
        raise RuntimeError(f"missing GPU record for {key}")
    times = list(map(int, done.stdout.split()))
    if len(times) != 4 or min(times) <= 0 or sum(times[:3]) != times[3]:
        raise ValueError(f"invalid timers for {key}")
    actual = digest(path)
    path.unlink()
    if actual != expected:
        raise ValueError(f"{key} {case} output mismatch {actual}")
    return {"key": key, "times": times, "dispatch": dispatch, "sha256": actual}


def compare(rows):
    """The unit of pairing is a complete randomized round for one size."""
    if len(rows) != ROUNDS or any(sorted(r) != sorted(JOBS) for r in rows):
        raise ValueError("incomplete block")
    summary = {}
    for staged, eligible in MATCHES.items():
        for ref in eligible:
            ratios = [Fraction(r[f"staged-{staged}"][1], r[f"native-{ref}"][1]) for r in rows]
            bound = sorted(ratios)[RANK-1]
            summary[f"{staged}/{ref}"] = {
                "median": float(median(ratios)), "upper": float(bound),
                "upper_fraction": str(bound), "pass": bound <= Fraction(11, 10),
            }
    return summary


def analyze(data):
    for case in data["cases"].values():
        rows = [{s["key"]: s["times"] for s in block} for block in case["rounds"]]
        case["medians"] = {key: [median(r[key][i] for r in rows) for i in range(4)]
                           for key in JOBS}
        case["comparisons"] = compare(rows)
    data["passed"] = all(c["pass"] for case in data["cases"].values()
                         for c in case["comparisons"].values())


def persist(data, path):
    """Keep each completed invocation even if a later child fails."""
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "staged", "receipt"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if output("git", "status", "--porcelain"):
        parser.error("qualification requires a clean physics checkout")
    if os.environ.get("RUSTFLAGS") != "-Ctarget-cpu=native":
        parser.error("set the native CPU build flags")
    if os.environ.get("CARGO_PROFILE_RELEASE_CODEGEN_UNITS") != "1":
        parser.error("use one release code generation unit")
    binaries = {"native": args.native, "staged": args.staged}
    reference = Path("docs/verification/w01-native.json")
    archive = json.loads(reference.read_text())["cases"]
    data = metadata(args.native)
    data["native_executable_sha256"] = data.pop("executable_sha256")
    data["native_lock_sha256"] = data.pop("lock_sha256")
    data.update({
        "staged_executable_sha256": digest(args.staged),
        "staged_lock_sha256": digest(Path("Cargo.lock")),
        "reference_record_sha256": digest(reference),
        "protocol_sha256": digest(Path("verification/w01/QUALIFICATION.md")),
        "codegen_units": 1, "affinity": AFFINITY, "rounds": ROUNDS, "shuffle_seed": SEED,
        "columns": ["setup", "recurring", "completion", "total"],
        "upper_rank": RANK, "coverage": sum(comb(ROUNDS, j) for j in range(RANK)) / 2**ROUNDS,
        "cases": {case: {"sites": n, "steps": steps, "warmup": [], "rounds": []}
                  for case, (n, steps) in CASES.items()},
    })
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.touch(exist_ok=False)
    persist(data, args.receipt)
    rng = random.Random(SEED)
    with tempfile.TemporaryDirectory() as folder:
        for i in range(ROUNDS + 1):
            for case in list(CASES)[::1 if i % 2 == 0 else -1]:
                entry = data["cases"][case]
                block = entry["warmup"] if i == 0 else []
                order = JOBS.copy()
                if i:
                    entry["rounds"].append(block)
                    rng.shuffle(order)
                for key in order:
                    block.append(sample(binaries, key, case, Path(folder) / "payload",
                                        archive[case]["reference_sha256"]))
                    persist(data, args.receipt)
            print("warm-up verified" if i == 0 else f"round {i}/{ROUNDS} verified", flush=True)
    analyze(data)
    data["finished_utc"] = datetime.now(timezone.utc).isoformat()
    persist(data, args.receipt)
    for name, case in data["cases"].items():
        for key, result in case["comparisons"].items():
            print(name, key, result)
    if not data["passed"]:
        raise SystemExit("One or more timing bounds exceed the ceiling")


if __name__ == "__main__":
    main()
