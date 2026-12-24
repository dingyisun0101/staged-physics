#!/usr/bin/env python3
"""Verify W02 evidence offline. A valid receipt can report failed performance gates."""
import argparse
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/verification/w02-paired.json"
CASES = ("word", "real", "bath", "bath-word", "rk4", "rk4-word", "baoab", "baoab-word")
NATIVE = ("cpu1", "cpu4", "cuda", "mixed")
ELIGIBLE = {"cpu1": ("cpu1",), "cpu4": ("cpu1", "cpu4"), "cuda": ("cuda",),
            "automatic": NATIVE}
JOBS = [f"native-{k}" for k in NATIVE] + [f"staged-{k}" for k in ELIGIBLE]
GRANT = dict(cpu1="2", cpu4="0,2,4,6", cuda="2", mixed="0,2,4,6", automatic="0,2,4,6")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_row(case, row, n_cpu):
    times = row["times"]
    key = row["key"]
    require(len(times) == 4 and all(type(t) is int and t > 0 for t in times)
            and sum(times[:3]) == times[3], f"{case} {key} timers")
    require(re.fullmatch("[0-9a-f]{64}", row["sha256"]), f"{case} {key} digest")
    device = {"word": "impulse", "real": "impulse"}.get(case, case.replace("-word", "-impulse"))
    family, mode = key.split("-")
    dispatch = row["dispatch"]
    if family == "native":
        cut = n_cpu if mode == "mixed" else 0
        require(dispatch.splitlines()[0] == f"provider={mode} cut={cut}", f"{case} {key} split")
        if mode in ("cuda", "mixed"):
            require("CUDA device 0:" in dispatch, f"{case} {key} missing GPU")
    else:
        provider = {"cpu1": "host", "cpu4": "rayon"}.get(mode, "cuda-" + device)
        require(re.fullmatch(f"provider={provider} bytes=[1-9][0-9]*", dispatch),
                f"{case} {key} provider")


def check_case(name, case):
    thermal = name.startswith(("bath", "baoab"))
    chain = name.startswith(("rk4", "baoab"))
    steps = 256 if thermal else 512
    cut = 2048 if thermal else 16384 if chain else 4096
    jump = name.endswith("word") or name == "real"
    require((case["thermal"], case["chain"], case["steps"], case["sites"], case["cut"]) ==
            (thermal, chain, steps, 131072, cut), f"{name} workload")
    require(case["clocks"] == [11 + steps if thermal else 0, 23 + steps if jump else 0],
            f"{name} event coordinates")
    refs = case["preflight"]
    require(list(refs) == ["native-oracle", "native-cuda", "native-mixed"], f"{name} references")
    for key, row in refs.items():
        require(row["key"] == key, f"{name} reference identity")
        check_row(name, row, cut)
        limit = 2e-11 if thermal and key != "native-oracle" else 0.
        require(0 <= row["max_scaled_error"] <= limit, f"{name} {key} accuracy")
        if not thermal:
            require(row["sha256"] == refs["native-oracle"]["sha256"], f"{name} exact reference")
    require(len(case["rounds"]) == 19, f"{name} incomplete")
    seen = {}
    for block in [case["warmup"], *case["rounds"]]:
        for row in block:
            key = row["key"]
            check_row(name, row, cut)
            require(seen.setdefault(key, row["dispatch"]) == row["dispatch"], f"{name} dispatch drift")
            ref = {"native-mixed": "native-mixed", "native-cuda": "native-cuda",
                   "staged-cuda": "native-cuda", "staged-automatic": "native-cuda"}.get(
                       key, "native-oracle")
            require(row["sha256"] == refs[ref]["sha256"], f"{name} {key} output")
    rows = [{s["key"]: s["times"] for s in block} for block in case["rounds"]]
    expected = {job: [median(r[job][i] for r in rows) for i in range(4)] for job in JOBS}
    require(expected == case["medians"], f"{name} medians")
    comparisons = {}
    for mode, refs in ELIGIBLE.items():
        for ref in refs:
            series = sorted(Fraction(r["staged-"+mode][1], r["native-"+ref][1]) for r in rows)
            upper = series[13]
            comparisons[f"{mode}/{ref}"] = {
                "median": float(series[9]), "upper": float(upper), "upper_fraction": str(upper),
                "pass": 10 * upper.numerator <= 11 * upper.denominator,
            }
    require(comparisons == case["comparisons"], f"{name} paired ratios")
    return comparisons


def check(data):
    require(data["rustflags"] == "-Ctarget-cpu=native" and data["codegen_units"] == 1
            and data["precision"] == "binary64" and data["dt"] == 1/64
            and data["energy_period"] == 64 and data["affinity"] == GRANT, "execution conditions")
    require(data["columns"] == ["setup", "recurring", "completion", "total"] and
            data["timing_units"] == "ns", "timer format")
    require(re.fullmatch("[0-9a-f]{40}", data["source_commit"]), "source revision")
    require(datetime.fromisoformat(data["finished_utc"]) > datetime.fromisoformat(data["started_utc"]),
            "invalid time range")
    for binary in ("native", "staged"):
        require(re.fullmatch("[0-9a-f]{64}", data[binary+"_executable_sha256"]), "binary digest")
    for name, field in [("QUALIFICATION.md", "protocol_sha256"), ("Cargo.lock", "lock_sha256")]:
        path = ROOT / "verification/w02" / name
        require(data[field] == sha256(path.read_bytes()).hexdigest(), field)
    require(data["rounds"] == 19 and data["upper_rank"] == 14 and data["shuffle_seed"] == 20261224
            and data["coverage"] == sum(comb(19, i) for i in range(14)) / 2**19, "sampling plan")
    cases = data["cases"]
    require(list(cases) == list(CASES), "wrong workloads")
    rng = random.Random(20261224)
    sequence = []
    for i in range(20):
        workloads = list(CASES)
        rng.shuffle(workloads)
        for name in workloads:
            sequence.append([i, name])
            expected = JOBS.copy()
            rng.shuffle(expected)
            block = cases[name]["rounds"][i-1] if i else cases[name]["warmup"]
            require([r["key"] for r in block] == expected, f"round {i} {name} order")
    require(sequence == data["execution_order"], "workload order")
    failures = [(k, job, row["upper"]) for k, case in cases.items()
                for job, row in check_case(k, case).items() if not row["pass"]]
    require(data["passed"] is (not failures), "wrong gate verdict")
    return failures


def tables(data):
    """Generate reviewable cost and ratio tables from a verified receipt."""
    lines = ["## Paired recurring ratios", "",
             "Each cell gives the median and the one-sided upper bound, separated by a slash. "
             "Columns identify the native strategy. Bold cells exceed the exact 1.10 limit. "
             "A dash indicates an ineligible comparison. Values below one favor staged execution.", "",
             "| Case | Staged | CPU 1 | CPU 4 | CUDA | Mixed |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, case in data["cases"].items():
        for mode in ELIGIBLE:
            row = [name, mode]
            for ref in NATIVE:
                stats = case["comparisons"].get(f"{mode}/{ref}")
                if not stats:
                    row.append("–")
                    continue
                pair = f"{stats['median']:.4f} / {stats['upper']:.4f}"
                row.append(pair if stats["pass"] else f"**{pair}**")
            lines.append("| " + " | ".join(row) + " |")
    lines.extend(["", "## Wall time in milliseconds", "",
                  "Each column is the median over 19 fresh processes. Component medians can sum "
                  "to a different value from the median total. Recurring time covers all steps "
                  "and scheduled observations. The final column names the actual provider.", "",
                  "| Case | Request | Setup | Recurring | Completion | Total | Provider |",
                  "| --- | --- | ---: | ---: | ---: | ---: | --- |"])
    for name, case in data["cases"].items():
        dispatch = {r["key"]: r["dispatch"].split()[0].split("=")[1] for r in case["warmup"]}
        for key, costs in case["medians"].items():
            row = [name, key, *(f"{ns/1e6:.4f}" for ns in costs), dispatch[key]]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def check_archive():
    """Check the original receipt and measured grant independently of a new run."""
    digest = "e45143a83850249a7def204a6d8331f0d3e7c35f3d26fd7a5b4f312f68d3898e"
    require(sha256(REFERENCE.read_bytes()).hexdigest() == digest, "archived receipt changed")
    limits = json.loads(REFERENCE.with_name("w02-limits.json").read_text())
    quota, period = limits["verified"]["cpu.max"]
    memory = limits["verified"]["memory.max"]
    require(quota / period == limits["cpu_equivalents"] == 9 and
            memory == limits["memory_limit_bytes"] == 8 * 2**30, "resource grant")
    require(limits["resource_fraction"] <= 0.30 and limits["exit_code"] == 0 and
            set(limits["allowed_cpus"]) >= {0, 2, 4, 6} and
            int(limits["usage"]["memory.peak"]) <= memory, "resource record")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="?", type=Path, default=REFERENCE)
    parser.add_argument("--require-pass", action="store_true")
    parser.add_argument("--tables", action="store_true", help="print Markdown tables")
    args = parser.parse_args()
    if args.receipt.resolve() == REFERENCE:
        check_archive()
    data = json.loads(args.receipt.read_text())
    failures = check(data)
    if args.tables:
        print(tables(data))
    else:
        print(f"W02 evidence verified, {64-len(failures)}/64 comparisons within the limit")
        for case, job, ratio in failures:
            print(case, job, f"{ratio:.6f}")
    if args.require_pass and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
