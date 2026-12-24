"""Verify the explicit W04 study and reproduce one table, without launching any model."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys

from collect_explicit import DESIGN, ENGINES, study
import audit_dispatch as base

ARCHIVE = Path("docs/verification/w04-explicit")
DRIVER = "b809d6161ef80639ae0dc0982ca963989abf6ba5"
RECEIPT = "d4c600c14c3d64f5b3d0c3dfc7f505c630f059cd9baea9792d488828cdce5d62"
LIMITS = "a800bcc0fde8f18ca8f06d8410406ac8f57ed3058a1087a33ef76a42cc33d93b"
NARROW = ("shared2", "shared3")


def replay(raw=False):
    receipt, limits = (ARCHIVE / name for name in ("receipt.json", "limits.json"))
    if study.digest(receipt) != RECEIPT or study.digest(limits) != LIMITS:
        raise ValueError("changed archive")
    return base.check(json.loads(receipt.read_bytes()), json.loads(limits.read_bytes()), raw,
                      design=DESIGN, driver=DRIVER, receipt=RECEIPT)


def contrasts():
    for e in ENGINES:
        for job in study.ceiling.SHARED:
            if e != "current":
                yield e+"/plain", job, "current/plain", job
            yield e+"/plain", job, "current/plain", "workers"+job[-1]
            if job in NARROW:
                yield e+"/plain", job, "current/plain", "exact"+job[-1]
                yield e+"/trace", job, e+"/plain", job
    for job in NARROW:
        yield "current/plain", "exact"+job[-1], "current/plain", "workers"+job[-1]


def ratios(a, b):
    if len(a) != study.ROUNDS:
        raise ValueError("incomplete rounds")
    changes = sorted(Fraction(x, y) for x, y in zip(a, b, strict=True))
    return [changes[i] for i in (20, 13, 27)]


def recurring(out, cases):
    out.writerow(["model", "n", "variant_a", "job_a", "variant_b", "job_b",
                  "median_ns", "lower_ns", "upper_ns", "median_pct", "lower_pct", "upper_pct",
                  "upper_below_one", "upper_within_ten_pct"])
    for f in study.BINS:
        for n in study.SIZES:
            for va, ja, vb, jb in contrasts():
                a = [r["ns"][1] for r in cases[f, n, va, ja]]
                b = [r["ns"][1] for r in cases[f, n, vb, jb]]
                paired = ratios(a, b)
                out.writerow([f, n, va, ja, vb, jb, *base.difference(a, b),
                              *[f"{float(100*(x-1)):.5f}" for x in paired],
                              paired[-1] < 1, paired[-1] <= Fraction(11, 10)])


def tracing(out, cases, paired):
    names = list(base.intervals(cases["radial", 16, "current/trace", "shared2"][0]))
    if paired:
        out.writerow(["model", "n", "job", "engine", "measure", "median", "lower", "upper"])
    else:
        out.writerow(["model", "n", "job", "engine", "regions", *names])
    for f in study.BINS:
        for n in study.SIZES:
            for job in NARROW:
                records = {e: [base.intervals(r) for r in cases[f, n, e+"/trace", job]]
                           for e in ENGINES}
                if paired:
                    for e in ENGINES[1:]:
                        for name in names:
                            values = base.difference([r[name] for r in records[e]],
                                                     [r[name] for r in records["current"]])
                            out.writerow([f, n, job, e, name, *[round(x, 5) for x in values]])
                else:
                    for e, rows in records.items():
                        count = cases[f, n, e+"/trace", job][0]["shape"][2]
                        out.writerow([f, n, job, e, count,
                                      *[round(median(r[k] for r in rows), 5) for k in names]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="verify original outputs and binaries")
    parser.add_argument("--table", choices=("recurring", "timing", "trace", "intervals"),
                        default="recurring")
    args = parser.parse_args()
    cases = replay(args.raw)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.table == "recurring":
        recurring(writer, cases)
    elif args.table == "timing":
        base.timing(writer, cases)
    else:
        tracing(writer, cases, args.table == "intervals")
