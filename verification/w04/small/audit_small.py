"""Replay the small CPU study without executing a model or querying any hardware."""
import argparse
import json
from math import comb
from pathlib import Path
from statistics import median

import run as study

ARCHIVE = Path("docs/verification/w04-small")
DRIVER = "b565edc4db16f6141a432319c2ac8f906949a00e"
RECEIPT = "ade1a80deb01500abb3a1735172763ce96765fff92d1a2b4c7f4398fd5d98e2e"
LIMITS = "930e0452dbda81126dfbb926fedef7aa9193c2da24ef108a027912e494d70ec1"
PAIRS = (("shared2", "exact2"), ("shared3", "exact3"),
         ("exact2", "workers2"), ("exact3", "workers3"),
         ("shared2", "workers2"), ("shared3", "workers2"), ("shared4", "workers2"),
         ("shared3", "workers3"), ("shared4", "workers4"))


def check(data, limits, raw=False):
    if (not data["complete"] or not 0 < data["elapsed_s"] <= study.BUDGET
            or data["base"] != study.BASE or data["driver"] != DRIVER
            or data["binaries"] != json.loads((study.HERE / "binaries.json").read_bytes())
            or data["seed"] != study.SEED or data["rounds"] != study.ROUNDS
            or data["rows"] != study.VARIANTS or data["flags"] != study.FLAGS
            or data["lock_sha256"] != study.ceiling.LOCK):
        raise ValueError("incomplete or changed experiment")
    cap = limits["verified"]
    quota, period = data["quota"]
    if (limits["exit_code"] != 0 or cap["cpu.max"] != data["quota"] or quota != 9*period
            or cap["memory.max"] != data["memory"] or data["memory"] != 8*2**30
            or int(limits["usage"]["memory.peak"]) > data["memory"]
            or data["cpus"] != study.CPUS or not set(study.CPUS) <= set(limits["allowed_cpus"])):
        raise ValueError("resource discrepancy")
    last = 0
    for i, item in zip(range(-1, study.ROUNDS+1), data["telemetry"], strict=True):
        if item["round"] != i or not last < item["elapsed_s"] < data["elapsed_s"]:
            raise ValueError("unexpected telemetry")
        last = item["elapsed_s"]
    if raw and (study.binaries() != data["binaries"]
                or study.digest(study.FOLDER / "receipt.json") != RECEIPT
                or set(study.FOLDER.glob("*.bin")) != set(map(study.raw_path, study.schedule()))):
        raise ValueError("changed executables, local receipt or raw file set")
    refs = study.references()
    cases = {key: [] for key in study.CASES}
    for row, key in zip(data["runs"], study.schedule(), strict=True):
        study.validate(row, key, refs)
        if raw and study.raw_path(key).read_bytes() != refs[0][key[1]]:
            raise ValueError(f"raw discrepancy for {key}")
        if key[0] > 0:
            cases[key[1:]].append(row)
    return cases


def comparison(left, right):
    """Return paired differences in microseconds and relative differences in percent."""
    if len(left) != study.ROUNDS or len(right) != study.ROUNDS:
        raise ValueError("incomplete pair")
    diffs = sorted((a-b)/1000 for a, b in zip(left, right, strict=True))
    pct = median(100*(a-b)/b for a, b in zip(left, right, strict=True))
    return f"{median(diffs):+.2f} [{diffs[13]:+.2f}, {diffs[27]:+.2f}] | {pct:+.2f}%"


def label(job):
    return job[:-1].replace("workers", "native").capitalize() + " " + job[-1]


def report(cases):
    def times(family, job, variant="eight", column=1):
        return [r["ns"][column] for r in cases[family, variant, job]]

    def pair(family, a, b, va="eight", vb="eight"):
        return comparison(times(family, a, va), times(family, b, vb))

    coverage = 1 - 2*sum(comb(41, k) for k in range(14))/2**41
    print("# W04 · CPU diagnostic tables\n")
    print("All times are microseconds per 128 steps. Each row summarizes 41 rounds.",
          "Differences and percentages are paired medians of A − B and 100 × (A/B − 1).",
          f"Brackets give ranks 14 and 28 ({coverage:.2%} individual median coverage",
          "for independent continuous samples). See the [interpretation](../../W04-SMALL-RESULTS.md).")
    for family in study.FAMILIES:
        print(f"\n## {family.capitalize()}\n")
        print("Setup and completion are separate from recurring work.",
              "Each group of three columns gives the medians for one region size.\n")
        print("| Plan | 8 setup | 8 recurring | 8 end | 4 setup | 4 recurring | 4 end |",
              "16 setup | 16 recurring | 16 end |")
        print("| --- |" + " ---: |"*9)
        for job in study.JOBS:
            values = [median(times(family, job, v, k))/1000
                      for v in ("eight", "four", "single") for k in range(3)]
            print(f"| {label(job)} |", " | ".join(f"{t:.2f}" for t in values), "|")
        print("\n### Pool comparisons\n")
        print("| A | B | 8 rows Δ [interval] | % | 4 rows Δ [interval] | % |")
        print("| --- | --- | ---: | ---: | ---: | ---: |")
        for a, b in PAIRS:
            print(f"| {label(a)} | {label(b)} | {pair(family, a, b)} |",
                  f"{pair(family, a, b, 'four', 'four')} |")
        print("\n### Region changes within each plan\n")
        print("| Plan | 4 minus 8 Δ [interval] | % | 16 minus 8 Δ [interval] | % |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for job in study.JOBS:
            print(f"| {label(job)} | {pair(family, job, job, 'four')} |",
                  f"{pair(family, job, job, 'single')} |")
    print("\n## Instrumented network at eight rows\n")
    print("Each column is a median. The last two columns compare instrumented and",
          "ordinary recurring time for the same plan.\n")
    print("| Plan | Order | Contact | Springs | Boundary | Remainder | Recurring | Probe Δ [interval] | % |")
    print("| --- |" + " ---: |"*8)
    spans = {}
    for job in study.JOBS:
        rows = cases["network", "timed", job]
        spans[job] = [(*r["phase_ns"], r["ns"][1]-sum(r["phase_ns"]), r["ns"][1]) for r in rows]
        values = [median(col)/1000 for col in zip(*spans[job], strict=True)]
        print(f"| {label(job)} |", " | ".join(f"{v:.2f}" for v in values),
              f"| {pair('network', job, job, 'timed')} |")
    print("\n### Paired phase differences\n")
    print("| A | B | Phase | Δ [interval] | % |")
    print("| --- | --- | --- | ---: | ---: |")
    for a, b in PAIRS:
        names = ["Order", "Contact", "Springs", "Boundary", "Remainder", "Recurring"]
        for name, left, right in zip(names, zip(*spans[a]), zip(*spans[b]), strict=True):
            print(f"| {label(a)} | {label(b)} | {name} | {comparison(left, right)} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="also verify local binaries and outputs")
    args = parser.parse_args()
    receipt, limits = (ARCHIVE / name for name in ("receipt.json", "limits.json"))
    if study.digest(receipt) != RECEIPT or study.digest(limits) != LIMITS:
        raise ValueError("archive digest mismatch")
    report(check(json.loads(receipt.read_bytes()), json.loads(limits.read_bytes()), args.raw))
