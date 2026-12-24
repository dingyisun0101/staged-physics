"""Replay the CPU dispatch experiment without executing a model or querying any hardware."""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median

import collect_dispatch as study

ARCHIVE = Path("docs/verification/w04-dispatch")
DRIVER = "f6a568a583e75a82a7cf260607c2934c920cd208"
RECEIPT = "b87787f0d4540a3a28599684ac7534e9cfd0ceff1de73bcbbd9efaffa17f1d8d"
LIMITS = "c6a96e4128be5c301ef6fdf84eeac9f0258590dea12d01f7213460e66cec071b"
MATCHES = (("shared2", "exact2"), ("shared3", "exact3"),
           ("shared2", "workers2"), ("shared3", "workers3"), ("shared4", "workers4"),
           ("exact2", "workers2"), ("exact3", "workers3"))


def check(data, limits, raw=False, *, design=study.DEFAULT, driver=DRIVER, receipt=RECEIPT):
    if (not data["complete"] or not 0 < data["elapsed_s"] <= study.BUDGET
            or data["base"] != design.base or data["driver"] != driver
            or data["binaries"] != json.loads((design.here / "binaries.json").read_bytes())
            or data["seed"] != design.seed or data["rounds"] != study.ROUNDS
            or data["sizes"] != list(study.SIZES) or data["flags"] != study.FLAGS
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
    if raw and (design.binaries() != data["binaries"]
                or study.digest(design.folder / "receipt.json") != receipt
                or set(design.folder.glob("*.bin")) != {study.raw_path(k, design) for k in study.schedule(design)}):
        raise ValueError("changed executables, local receipt or raw file set")
    refs = study.references()
    cases = {(f, n, v, j): [] for f in study.BINS for n in study.SIZES for v, j in design.cases(n)}
    for row, key in zip(data["runs"], study.schedule(design), strict=True):
        study.validate(row, key, refs)
        if raw and study.raw_path(key, design).read_bytes() != refs[0][key[1], key[2]]:
            raise ValueError(f"raw discrepancy for {key}")
        if key[0] > 0:
            cases[key[1:]].append(row)
    return cases


def contrasts(n):
    """Keep within-pool and between-pool comparisons distinct."""
    for a, b in MATCHES:
        yield "plain", a, "plain", b
    for v in ("packed", "balanced"):
        if n == 16 or (v == "balanced" and n != 60):
            continue
        for a, b in MATCHES[:2]:
            yield v, a, v, b
        for j in study.NARROW:
            yield v, j, "plain", j
            yield v, j, "plain", "workers"+j[-1]
            if v == "balanced":
                yield v, j, "packed", j
    for j in study.JOBS:
        yield "trace", j, "plain", j


def difference(a, b):
    if len(a) != study.ROUNDS:
        raise ValueError("incomplete rounds")
    changes = sorted(x-y for x, y in zip(a, b, strict=True))
    return [changes[i] for i in (20, 13, 27)]


def recurring(out, cases):
    out.writerow(["model", "n", "variant_a", "job_a", "variant_b", "job_b",
                  "median_ns", "lower_ns", "upper_ns", "median_pct"])
    for f in study.BINS:
        for n in study.SIZES:
            for va, ja, vb, jb in contrasts(n):
                a = [r["ns"][1] for r in cases[f, n, va, ja]]
                b = [r["ns"][1] for r in cases[f, n, vb, jb]]
                pct = median(100*(x-y)/y for x, y in zip(a, b, strict=True))
                out.writerow([f, n, va, ja, vb, jb, *difference(a, b), f"{pct:.5f}"])


def timing(out, cases):
    out.writerow(["model", "n", "variant", "job", "setup_ns", "recurring_ns",
                  "end_ns", "total_ns", "recurring_min_ns", "recurring_max_ns"])
    for k, rows in cases.items():
        cols = list(zip(*(r["ns"] for r in rows), strict=True))
        out.writerow([*k, *map(median, cols), min(cols[1]), max(cols[1])])


def intervals(row):
    """Compute every derived duration per process before pairing or taking medians."""
    entry, span, join, work, longest, spread, full = row["trace_ns"]
    gather = entry + span + join
    return {"entry_ns": entry, "span_ns": span, "join_ns": join,
            "exposed_ns": entry + join, "iterator_ns": gather, "callback_sum_ns": work,
            "longest_ns": longest, "start_spread_ns": spread, "full_ns": full,
            "full_pct": 100*full/span, "outside_ns": row["ns"][1]-gather,
            "recurring_ns": row["ns"][1]}


def tracing(out, cases, paired):
    """Show both direct summaries and within-round contrasts for every measured interval."""
    names = list(intervals(cases["radial", 16, "trace", "shared2"][0]))
    if paired:
        out.writerow(["model", "n", "job_a", "job_b", "measure", "median", "lower", "upper"])
    else:
        out.writerow(["model", "n", "job", "regions", *names])
    for f in study.BINS:
        for n in study.SIZES:
            records = {j: [intervals(r) for r in cases[f, n, "trace", j]] for j in study.JOBS}
            if paired:
                for a, b in MATCHES:
                    for name in names:
                        values = difference([r[name] for r in records[a]], [r[name] for r in records[b]])
                        out.writerow([f, n, a, b, name, *[round(x, 5) for x in values]])
            else:
                for j, rows in records.items():
                    count = cases[f, n, "trace", j][0]["shape"][2]
                    out.writerow([f, n, j, count, *[round(median(r[k] for r in rows), 5) for k in names]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="verify original outputs and binaries")
    parser.add_argument("--table", choices=("recurring", "timing", "trace", "intervals"),
                        default="recurring")
    args = parser.parse_args()
    receipt, limits = (ARCHIVE / name for name in ("receipt.json", "limits.json"))
    if study.digest(receipt) != RECEIPT or study.digest(limits) != LIMITS:
        raise ValueError("changed archive")
    cases = check(json.loads(receipt.read_bytes()), json.loads(limits.read_bytes()), args.raw)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.table == "recurring":
        recurring(writer, cases)
    elif args.table == "timing":
        timing(writer, cases)
    else:
        tracing(writer, cases, args.table == "intervals")
