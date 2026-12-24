"""Replay the archived W04 measurements without compiling or touching a device."""
from fractions import Fraction
import json
from math import comb
from pathlib import Path
from statistics import median

from freeze import freeze
from radial import JOBS, RANK, ROUNDS, STEPS, analyze

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "docs/verification"


def read(path):
    return json.loads(path.read_text())


def check_resources(data, limits):
    cap = limits["verified"]
    quota, period = cap["cpu.max"]
    if (limits["exit_code"] != 0 or quota > 9*period or cap["memory.max"] > 8*2**30
            or any(cap[k] != data[k] for k in ("cpu.max", "memory.max"))
            or int(limits["usage"]["memory.peak"]) > cap["memory.max"]
            or data["affinity"] != [2] or 2 not in limits["allowed_cpus"]
            or data["flags"]["CUDA_VISIBLE_DEVICES"] != "0"):
        raise ValueError("inconsistent resource records")


def audit():
    pre = read(HERE / "diagnostic.json")
    original = read(HERE / "before-index.json")
    frozen = read(HERE / "freeze.json")
    data = read(ARCHIVE / "w04-radial.json")
    check_resources(original, read(HERE / "before-index-limits.json"))
    check_resources(pre, read(HERE / "diagnostic-limits.json"))
    check_resources(data, read(ARCHIVE / "w04-limits.json"))
    if (freeze(pre) != frozen or freeze(original)["payload_sha256"] != frozen["payload_sha256"]
            or any(frozen[k] != data[k] for k in ("binary_sha256", "lock_sha256", "projection"))
            or data["payloads"] != pre["payloads"]):
        raise ValueError("the diagnostic, frozen plan and scored run disagree")
    if (data["phase"] != "qualification" or not data.get("complete") or data["dirty"]
            or data["elapsed_s"] > 1530
            or sum(record["elapsed_s"] for record in (original, pre, data)) > 1800):
        raise ValueError("incomplete or out-of-scope run")
    if analyze(data) != data["results"]:
        raise ValueError("summary differs from the paired measurements")
    return data


def report(data):
    coverage = Fraction(sum(comb(ROUNDS, k) for k in range(RANK)), 2**ROUNDS)
    print(f"One-sided coverage under independent sampling {float(coverage):.6%}")
    for n in STEPS:
        rows = [row for row in data["runs"] if row["n"] == n and row["round"]]
        case = data["results"][str(n)]
        print(f"\n{n} particles · medians in ms · late/early recurring time")
        for job in JOBS:
            samples = [r for r in rows if r["job"] == job]
            times = [r["ns"][1] for r in samples]
            drift = median(times[-5:]) / median(times[:5])
            print(job, samples[0]["provider"], *(f"{t/1e6:.6f}" for t in case["median_ns"][job]),
                  f"{drift:.3f}")
        for key, row in case["recurring_ratios"].items():
            ratio, upper = (float(Fraction(row[k])) for k in ("median", "upper"))
            print(key, f"{ratio:.6f}", f"{upper:.6f}", "pass" if row["pass"] else "unqualified")


if __name__ == "__main__":
    report(audit())
