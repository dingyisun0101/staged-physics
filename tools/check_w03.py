#!/usr/bin/env python3
"""Verify the recorded W03 replicate summaries and all published numeric rows."""
import csv
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification/w03"))
from moments import ARCHIVE, HERE, score, sha
from reference import require, validate


def check_report(rows):
    """Check displayed rounding directly against the independent group summaries."""
    report = (ROOT / "docs/W03-RESULTS.md").read_text()

    def cell(case, band, metric):
        mean, error, _, _ = rows["host", case, band, metric]
        return f"{mean:.5f} ± {error:.5f}"

    for case, step in (("baoab", "1/64"), ("quarter", "1/4"), ("half", "1/2")):
        for band, modes in (("low", "0–127"), ("high", "128–255")):
            position = cell(case, band, "x2")
            velocity = cell(case, band, "y2")
            prediction = rows["host", case, band, "y2"][2]
            require(f"| {step} | {modes} | {position} | {velocity} | {prediction:.5f} |" in report,
                    f"wrong {case} {band} report entry")
    for case, band in (("bath-word", "sites"), ("baoab-word", "low"), ("baoab-word", "high")):
        velocity = cell(case, band, "y2")
        prediction = rows["host", case, band, "y2"][2]
        require(f"| {velocity} | {prediction:.5f} |" in report, "wrong impulse summary")
    for metric in ("y2", "ylag"):
        require(cell("bath", "sites", metric) in report, f"wrong bath {metric}")


def check():
    validate()
    require(sha(ARCHIVE) == "eead0ae2dfd95b50922ead131da5abbfbf37946cb1eadd830dee9628f7e5269e",
            "archived W03 statistics changed")
    data = json.loads(ARCHIVE.read_text())
    require(data["protocol_sha256"] == sha(HERE / "PROTOCOL.md"), "protocol mismatch")
    require(data["lock_sha256"] == sha(HERE / "Cargo.lock"), "lockfile mismatch")
    limits = json.loads(ARCHIVE.with_name("w03-limits.json").read_text())
    quota, period = limits["verified"]["cpu.max"]
    require(quota / period == limits["cpu_equivalents"] == 9 and limits["resource_fraction"] <= .30
            and int(limits["usage"]["memory.peak"]) <= limits["verified"]["memory.max"] == 8*2**30
            and 2 in limits["allowed_cpus"] and limits["exit_code"] == 0, "invalid limits")
    rows, failures = score(data)
    require(failures == data["failures"] == [], "failed statistical controls")
    require(len(rows) == 242, "wrong count")
    check_report(rows)
    with ARCHIVE.with_name("w03-moments.csv").open(newline="") as source:
        reader = csv.reader(source)
        require(next(reader) == ["provider", "case", "band", "metric", "mean", "standard_error",
                                 "reference", "tolerance"], "wrong table header")
        for row in reader:
            key = tuple(row[:4])
            require(key in rows and len(row) == 8, f"unexpected row {key}")
            expected = rows.pop(key)
            require(all(isclose(float(x), y, abs_tol=1e-12, rel_tol=1e-12)
                        for x, y in zip(row[4:], expected, strict=True)), f"wrong estimate {key}")
    require(not rows, "missing numeric rows")
    print("W03 verified. All 242 estimates and additional controls passed.")


if __name__ == "__main__":
    check()
