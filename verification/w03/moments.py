#!/usr/bin/env python3
"""Reduce W03 field files or recheck the archived replicate statistics against theory."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
from reference import (BASIS, CHAIN, DRIVEN, FINITE, FREQUENCY, JUMP, LAMBDA, N,
                       THERMAL, bands, require, targets, validate)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "docs/verification/w03.json"
MASK = 2**64 - 1
CASES = THERMAL + FINITE


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def resolved_seed(case, replicate):
    """Independent encoding of the indexed-v1 independent stream identity."""
    def domain(name):
        x = 0xcbf29ce484222325
        for byte in name.encode("ascii"):
            x = ((x ^ byte) * 0x100000001b3) & MASK
        return x

    def split(x):
        x = (x + 0x9e3779b97f4a7c15) & MASK
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9 & MASK
        x = (x ^ (x >> 27)) * 0x94d049bb133111eb & MASK
        return x ^ (x >> 31)

    state = split(7303 ^ 0x6a09e667f3bcc909)
    for coordinate in (0, domain("staged_math.experiment.stream.v1"), 0, domain(case), replicate):
        state = split(state ^ split(coordinate + 0x9e3779b97f4a7c15))
    return state


def provider(mode, case):
    if mode == "host":
        return "host"
    return "cuda-" + {"quarter": "baoab", "half": "baoab", "word": "impulse",
                      "real": "impulse"}.get(case, case.replace("-word", "-impulse"))


def schedule(case):
    if case in FINITE:
        return 512, [256, 512]
    rate = FREQUENCY.get(case, 64)
    return 16, [(64 + 16*j + offset) * rate for j in range(64) for offset in (0, 1)]


def read_fields(file, mode, case):
    count, steps = schedule(case)
    require(file.readline() == f"{case} {provider(mode, case)}\n".encode(), f"{case} dispatch")
    columns = [("index", "<u8", 5), ("v", "<f8", N)]
    if case in CHAIN:
        columns.append(("q", "<f8", N))
    dtype = np.dtype(columns)
    size = count * len(steps) * dtype.itemsize
    payload = file.read(size)
    require(len(payload) == size, f"{case} incomplete fields")
    rows = np.frombuffer(payload, dtype=dtype).reshape(count, len(steps))
    reps = np.arange(count, dtype=np.uint64)[:, None]
    seeds = np.array([resolved_seed(case, r) for r in range(count)], dtype=np.uint64)[:, None]
    times = np.array(steps, dtype=np.uint64)
    checks = [reps, seeds, times, times + 11 if case in THERMAL else 0,
              times + 23 if case in DRIVEN or case in FINITE else 0]
    for k, expected in enumerate(checks):
        require(np.all(rows["index"][:, :, k] == expected), f"{case} coordinate {k}")
    for field in ("v", "q") if case in CHAIN else ("v",):
        require(np.isfinite(rows[field]).all(), f"{case} invalid {field}")
    return rows, hashlib.sha256(payload).hexdigest()


def reduce_case(rows, case):
    """Keep 16 independent estimates per statistic, preserving all within-run dependence."""
    scale = math.sqrt(2.)
    if case in FINITE:
        multiplier = {"word": 1, "real": 3, "rk4-word": 2}[case]
        scale = JUMP * np.sqrt(np.array([256., 512.]) / multiplier)[:, None]
    fields = {"y": rows["v"] / scale}
    if case in CHAIN:
        fields = {"x": (rows["q"] @ BASIS.T) * np.sqrt(LAMBDA) / scale,
                  "y": (rows["v"] @ BASIS.T) / scale}
    output = {}
    for band, indices in bands(case).items():
        for n in ([None] if case in THERMAL else [256, 512]):
            key = band if n is None else f"{band}-{n}"
            metrics = output[key] = {}
            index = slice(0, None, 2) if n is None else (0 if n == 256 else 1)
            values = {label: z[:, index, indices] for label, z in fields.items()}

            def average(array):
                return array.reshape(16, -1).mean(axis=1).tolist()

            for label, z in values.items():
                square = z**2
                metrics[label] = average(z)
                metrics[label+"2"] = average(square)
                if n is None:
                    metrics[label+"lag"] = average(z * fields[label][:, 1::2, indices])
                    metrics[label+"drift"] = average(square[:, 32:] - square[:, :32])
                    if case not in DRIVEN:
                        metrics[label+"4"] = average(square**2)
            if case in CHAIN:
                metrics["xy"] = average(values["x"] * values["y"])
    return output


def read(path, mode):
    results = {}
    with path.open("rb") as fields:
        require(fields.readline() == f"W03-v1 {mode} {N}\n".encode(), "wrong stream or size")
        for case in CASES:
            rows, digest = read_fields(fields, mode, case)
            results[case] = dict(provider=provider(mode, case), sha256=digest,
                                 groups=reduce_case(rows, case))
        require(not fields.read(1), "unexpected trailing data")
    return dict(sha256=sha(path), cases=results)


def expected(case):
    if case in THERMAL:
        return targets(case)
    return {f"{band}-{n}": row for n in (256, 512) for band, row in targets(case, n).items()}


def limit(case, metric):
    if metric.endswith("drift"):
        return .055
    if metric.endswith("4"):
        return .18
    if metric.endswith(("2", "lag")):
        return .025 if case in THERMAL else .035
    return .018 if case in THERMAL else .025


def score(data):
    """Evaluate every gate, including additional sign and magnitude controls."""
    results = {}
    failures = []
    for mode in ("host", "cuda"):
        cases = data[mode]["cases"]
        require(set(cases) == set(CASES), "wrong case list")
        for name, case in cases.items():
            require(case["provider"] == provider(mode, name), "wrong provider")
            reference = expected(name)
            require(case["groups"].keys() == reference.keys(), "wrong bands")
            for band, target in reference.items():
                stats = case["groups"][band]
                require(stats.keys() == target.keys(), "wrong metrics")
                for key, truth in target.items():
                    samples = stats[key]
                    require(len(samples) == 16 and np.isfinite(samples).all(), "invalid group data")
                    mean = math.fsum(samples) / 16
                    se = math.sqrt(math.fsum((x-mean)**2 for x in samples) / (15*16))
                    tolerance = limit(name, key)
                    label = (mode, name, band, key)
                    results[label] = (mean, se, truth, tolerance)
                    if abs(mean-truth) > tolerance:
                        failures.append([*label, "moment"])
                    if key == "y2":
                        if name == "baoab" and mean <= .97:
                            failures.append([*label, "fine velocity"])
                        if name in ("quarter", "half") and band == "high":
                            if mean >= {"quarter": .96, "half": .80}[name]:
                                failures.append([*label, "bias"])
                        if name in DRIVEN:
                            baseline = targets(name.removesuffix("-word"))[band]["y2"]
                            if mean-baseline < .01:
                                failures.append([*label, "driving"])
    for case in FINITE:
        a, b = (data[mode]["cases"][case] for mode in ("host", "cuda"))
        if a["sha256"] != b["sha256"] or a["groups"] != b["groups"]:
            failures.append([case, "cross-provider finite mismatch"])
    for (mode, name, band, metric), row in results.items():
        if mode == "host" and name in THERMAL:
            other = results[("cuda", name, band, metric)]
            if abs(row[0]-other[0]) > 1e-9:
                failures.append([name, band, metric, "cross-provider mean"])
    return results, failures


def provenance(host, cuda, binary):
    def output(*args):
        return subprocess.check_output(args, text=True, cwd=ROOT).strip()
    require(not output("git", "status", "--porcelain"), "require clean source tree")
    return dict(revision=output("git", "rev-parse", "HEAD"), binary_sha256=sha(binary),
                protocol_sha256=sha(HERE / "PROTOCOL.md"), lock_sha256=sha(HERE / "Cargo.lock"),
                rustc=output("rustc", "-Vv"), python=platform.python_version(), numpy=np.__version__,
                cpu=next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                         if s.startswith("model name")),
                gpu=output("nvidia-smi", "-i", "0", "--query-gpu=name,driver_version", "--format=csv,noheader"),
                host=read(host, "host"), cuda=read(cuda, "cuda"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--collect", nargs=3, type=Path, metavar=("HOST", "CUDA", "BINARY"))
    parser.add_argument("--csv", action="store_true")
    args = parser.parse_args()
    validate()
    if args.collect:
        data = provenance(*args.collect)
        results, failures = score(data)
        data["failures"] = failures
        with args.receipt.open("x") as output:
            json.dump(data, output, allow_nan=False, indent=2)
            output.write("\n")
    else:
        data = json.loads(args.receipt.read_text())
        require(data["protocol_sha256"] == sha(HERE / "PROTOCOL.md"), "protocol changed")
        require(data["lock_sha256"] == sha(HERE / "Cargo.lock"), "dependency pins changed")
        results, failures = score(data)
        require(data["failures"] == failures, "inconsistent verdict")
    if args.csv:
        print("provider,case,band,metric,mean,standard_error,reference,tolerance")
        for label, values in results.items():
            print(*label, *values, sep=",")
    else:
        print(f"{len(results)} moment estimates, {len(failures)} failed checks")
    if failures:
        print(failures, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
