"""Replay W04 CPU-pool calibration, dispatch, numerical outputs and paired bounds."""
import argparse
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import holdout
import measure
import parallel
from audit import ARCHIVE, read, check_resources
from audit_network import NAMES, PROVIDERS, check_files, tables
from radial import ROUNDS

ROOT = ARCHIVE / "w04-parallel"
REVISIONS = {"staged-compute": "b0d74604fbe5943c91621163e86214f66b8657c1",
             "staged-math": "65c82f357545bfbc6176f28c2eb0b0e8bcea3326",
             "staged-physics": "9c55f721ba35caf2951b7ab81155abebf03943ae"}
BINARIES = {
    "radial": "ce16e1210f2cd0fe5b0b8711cdbb6d75745e7c80ccc249933b206e0db52232b9",
    "network": "343b90b2167100652654fc8abc2890f12bc3e4b2986f074d85af1868e958486e",
}


def verify(family, data, limits):
    check_resources(data, limits)
    if (data["family"] != family or data["dirty"] or data.get("failure")
            or not data.get("complete") or data["revisions"] != REVISIONS
            or data["binary_sha256"] != BINARIES[family] or data["flags"] != measure.FLAGS
            or not set(parallel.CPUS) <= set(limits["allowed_cpus"])
            or not 0 < data["elapsed_s"] <= holdout.DEADLINE):
        raise ValueError("invalid resource grant or build")
    if [r["round"] for r in data["telemetry"]] != [*range(-4, ROUNDS+1), "end"]:
        raise ValueError("incomplete telemetry")
    if parallel.analyze(data) != data["results"]:
        raise ValueError("incorrect summary or paired decision")


def audit(family, raw=None):
    folder = ROOT / family
    data = read(folder / "receipt.json")
    verify(family, data, read(folder / "limits.json"))
    if raw is not None:
        check_files(raw / family, data)
        binary = "network" if family == "network" else "w04"
        if measure.digest(raw / "release" / binary) != BINARIES[family]:
            raise ValueError("wrong executable")
    return data


def summary(data):
    """Show the largest bound across all eligible native references per policy."""
    for n in parallel.TEST:
        case = data["results"][str(n)]
        times = case["median_ns"]
        rows = {r["job"]: r for r in data["runs"] if r["n"] == n and r["round"] == 1}
        best = min(parallel.native(data["family"]), key=lambda j: times[j][1])
        bounds = []
        for job, refs in parallel.matches(data["family"]).items():
            ratios = [case["recurring_ratios"][f"{job}/{ref}"] for ref in refs]
            worst = max(Fraction(r["upper"]) for r in ratios)
            bounds.append(f"{float((worst-1)*100):+.2f}%")
        status = "Pass" if all(r["pass"] for r in case["recurring_ratios"].values()) else "Unqualified"
        serial, pooled, device = parallel.projected(data["profile"], n)
        forecast = " | ".join(f"{c*parallel.STEPS[n]/1e9:,.2f}" for c in (serial, pooled, device))
        yield (f"| {n} | {forecast} | {PROVIDERS[rows['cpu-auto']['provider']]} | "
               f"{PROVIDERS[rows['automatic']['provider']]} | {NAMES[best].removeprefix('Native ')} | "
               f"{' | '.join(bounds)} | {status} |")


def sections(data):
    scored = [r for r in data["runs"] if r["round"] > 0]
    timing, paired = tables({**data, "runs": scored})
    return ("\n".join(summary(data)), timing, paired)


def exercise(data, raw):
    """Test branch coverage on the recorded executables, independent of timings."""
    family = data["family"]
    binary = raw / "release" / ("network" if family == "network" else "w04")
    for size in (parallel.TRAIN[0], parallel.TRAIN[-1]):
        case = {"family": family, "runs": [], "payloads": dict(data["payloads"]),
                "profile": data["profile"]}
        with TemporaryDirectory(dir=raw) as directory:
            parallel.invoke(case, binary, Path(directory), time.monotonic()+30, (0, size, "automatic"))
        row = case["runs"][0]
        print(f"{family} · calibration endpoint {size} · {row['provider']} · bitwise match")
    n = 104
    reference = data["payloads"][str(n)]
    device = "cuda-particle-rk4" if family == "radial" else "cuda-rk4-host-connections"
    for expected, rates in [("host", [1, 2, 3]), ("rayon", [2, 1, 3]),
                            (device, [3, 2, 1]), ("host", [1, 1, 1])]:
        points = [[items, *(v*10**9 for v in rates)] for items in (64, 544*544)]
        case = {"family": family, "runs": [], "payloads": {str(n): reference},
                "profile": {"points": points, "transfer": data["profile"]["transfer"]}}
        with TemporaryDirectory(dir=raw) as directory:
            parallel.invoke(case, binary, Path(directory), time.monotonic()+30, (0, n, "automatic"))
        if case["runs"][0]["provider"] != expected:
            raise ValueError(f"failed {expected} dispatch")
        print(f"{family} · {rates} · {expected} · bitwise match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="optional original target directory")
    parser.add_argument("--exercise", action="store_true",
                        help="add unscored endpoint and synthetic routing checks on the measured machine")
    args = parser.parse_args()
    if args.exercise and args.raw is None:
        parser.error("--exercise needs --raw and the original CUDA environment")
    for family in parallel.SEEDS:
        data = audit(family, args.raw)
        if args.exercise:
            exercise(data, args.raw)
            continue
        print(f"{family} · {data['elapsed_s']:.3f} seconds")
        print(*sections(data), sep="\n\n")
