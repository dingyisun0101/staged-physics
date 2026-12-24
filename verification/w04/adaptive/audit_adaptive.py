"""Replay the adaptive W04 CPU experiment from its archive, optionally checking raw files."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys

import collect_adaptive as study
from collect_adaptive import build, c, measure, radial

ARCHIVE = Path("docs/verification/w04-adaptive")
INITIAL = "82a204cb55cc62d80f49b4bef5aacdbc201efde8"
INITIAL_ROOT = Path("target/w04-adaptive")
DRIVER = "606481326968a74c23bfd2b82e28da7c65e76309"
RECEIPT = "13d13cdb9216e804df4ea102312931016dd728e13f0fa06a2b896fd7837badfb"
LIMITS = "1176e128c7bfd57584892dafa75b7f8c2f91678455900820f6448e7494858866"
INCOMPLETE = "008dd0b29a4285a9f28deaf1e3e88854fb19e7d4b16d9a86910b6444d14b479e"
INITIAL_CAP = "63d1eba32f292ab1c37172416b8b434f22fd6057d1bb9f77a798a4b03f7f966e"
CORRECTED_DRIVER = "0fc1346224ea7bd0c5fb85aa6927a482a410af81"
CORRECTED_RECEIPT = "7529726feeaac2f9da7ff352bcfbed25ca727f52f7c502acd6d1c4ef5de0309d"
CORRECTED_LIMITS = "466aa0a79799abb98b27c69e46f92600a4fca400eb640e84c70c88d1e31cc614"
# Names are independent of the Rust job names used to validate the receipt.
PAIRS = (("adaptive-shared", "fixed-shared"), ("adaptive-shared", "fixed-workers"),
         ("adaptive-shared", "adaptive-workers"), ("fixed-shared", "fixed-workers"),
         ("adaptive-workers", "fixed-workers"))


def verify(data, limits, raw=False, *, attempt="corrected"):
    """Require all 5,566 records in the frozen order before computing any ratios."""
    corrected = attempt == "corrected"
    interrupted = attempt == "interrupted"
    driver, source, manifest, cap_s = (
        (CORRECTED_DRIVER, build.ADAPTIVE, "binaries.json", 120) if corrected
        else (DRIVER, INITIAL, "initial-binaries.json", study.BUDGET))
    if (not data["complete"] or not 0 < data["elapsed_s"] <= cap_s
            or data["driver"] != driver or data["fixed"] != build.FIXED
            or data["adaptive"] != source or data["lock_sha256"] != c.LOCK
            or data["flags"] != study.FLAGS or data["sizes"] != study.MODELS
            or data["rounds"] != radial.ROUNDS or data["steps"] != 128
            or data["seed"] != study.SEED or set(data["models"]) != set(study.MODELS)
            or data["binaries"] != json.loads((build.HERE / manifest).read_bytes())):
        raise ValueError("unexpected inputs or incomplete collection")
    cap = limits["verified"]
    quota, period = data["quota"]
    if interrupted:
        if ("exit_code" in limits or "usage" in limits or limits["launcher_status"] != 143
                or limits["scope_elapsed_s"] < data["elapsed_s"]):
            raise ValueError("unexpected status of the interrupted launcher")
    elif limits["exit_code"] != 0 or int(limits["usage"]["memory.peak"]) > data["memory"]:
        raise ValueError("incomplete resource record")
    if (cap["cpu.max"] != data["quota"] or quota != 9*period
            or cap["memory.max"] != data["memory"] or data["memory"] != 8*2**30
            or not set(c.CPUS) <= set(limits["allowed_cpus"])):
        raise ValueError("resource discrepancy")
    last = 0
    for i, item in zip(range(-1, radial.ROUNDS+1), data["telemetry"], strict=True):
        if item["round"] != i or not last < item["elapsed_s"] < data["elapsed_s"]:
            raise ValueError("unexpected telemetry")
        last = item["elapsed_s"]
    root = build.ROOT if corrected else INITIAL_ROOT
    folder = root / ("interrupted" if interrupted else "results")
    expected = {"corrected": CORRECTED_RECEIPT, "original": RECEIPT, "interrupted": INCOMPLETE}[attempt]
    if raw and (build.hashes(root) != data["binaries"]
                or measure.digest(folder / "receipt.json") != expected
                or len(list(folder.rglob("*.bin"))) != 5566):
        raise ValueError("changed executables, local receipt or output count")
    rows = {f: iter(m["runs"]) for f, m in data["models"].items()}
    for seq, (i, f, n, variant, job) in enumerate(study.schedule()):
        row = next(rows[f], None)
        if not row or (row["seq"], row["round"], row["n"], row["variant"], row["job"]) != (
                seq, i, n, variant, job):
            raise ValueError(f"out-of-order sample {seq}")
        if raw:
            path = folder / f / variant / f"{i}-{n}-{job}.bin"
            if path.read_bytes().hex() != data["models"][f]["payloads"][str(n)]:
                raise ValueError(f"numerical discrepancy for {path}")
    if any(next(it, None) is not None for it in rows.values()):
        raise ValueError("extra samples")
    study.validate_outputs(data)
    if corrected:
        prior_path, partial_path = ARCHIVE / "receipt.json", ARCHIVE / "interrupted/limits.json"
        if measure.digest(prior_path) != RECEIPT or measure.digest(partial_path) != INITIAL_CAP:
            raise ValueError("changed records for the previous launches")
        prior = json.loads(prior_path.read_bytes())
        partial = json.loads(partial_path.read_bytes())
        if data["elapsed_s"] + prior["elapsed_s"] + partial["scope_elapsed_s"] > study.BUDGET:
            raise ValueError("aggregate time budget exceeded")
        for f in study.MODELS:
            if data["models"][f]["payloads"] != prior["models"][f]["payloads"]:
                raise ValueError("numerical outputs differ between revisions")


def analyze(data):
    """Use W04's exact paired ratios and independently verify the order statistics."""
    labels = [f"{v}-{j}" for v in build.VARIANTS for j in study.JOBS]
    matches = {label: [] for label in labels}
    for width in ("2", "3", "4"):
        for left, right in PAIRS:
            matches[left+width].append(right+width)
    for family, sizes in study.MODELS.items():
        rounds = {n: [{} for _ in range(radial.ROUNDS)] for n in sizes}
        samples = []
        for r in data["models"][family]["runs"]:
            if r["round"] > 0:
                name = r["variant"] + "-" + r["job"]
                rounds[r["n"]][r["round"]-1][name] = r["ns"]
                samples.append({**r, "job": name})
        results = {str(n): radial.compare(rounds[n], strategies=labels, matches=matches) for n in sizes}
        c.check_pairs({"runs": samples, "results": results}, matches, sizes=sizes)
        for n in sizes:
            yield family, n, results[str(n)]


def tables(data, timing=False):
    """Write median durations or exact ratio decisions and paired percentage changes."""
    out = csv.writer(sys.stdout, lineterminator="\n")
    if timing:
        out.writerow(["model", "particles", "strategy", "setup_ns", "recurring_ns", "end_ns", "total_ns"])
    else:
        out.writerow(["model", "particles", "workers", "numerator", "denominator",
                      "median_ratio", "upper_ratio", "median_pct", "upper_pct", "within_10pct"])
    for family, n, result in analyze(data):
        if timing:
            for key, values in result["median_ns"].items():
                out.writerow([family, n, key, *values])
            continue
        for w in ("2", "3", "4"):
            for a, b in PAIRS:
                values = result["recurring_ratios"][f"{a}{w}/{b}{w}"]
                ratios = [values[k] for k in ("median", "upper")]
                changes = [f"{float(100*(Fraction(r)-1)):.4f}" for r in ratios]
                out.writerow([family, n, w, a, b, *ratios, *changes, values["pass"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="also verify local binaries and outputs")
    parser.add_argument("--timing", action="store_true", help="print median duration columns")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--original", action="store_true", help="inspect the original sizing rule")
    versions.add_argument("--interrupted", action="store_true",
                          help="inspect the separate first attempt with incomplete launcher accounting")
    args = parser.parse_args()
    if args.interrupted:
        attempt, folder, checksums = "interrupted", ARCHIVE / "interrupted", (INCOMPLETE, INITIAL_CAP)
    elif args.original:
        attempt, folder, checksums = "original", ARCHIVE, (RECEIPT, LIMITS)
    else:
        attempt, folder = "corrected", ARCHIVE / "corrected"
        checksums = CORRECTED_RECEIPT, CORRECTED_LIMITS
    receipt, limits = (folder / name for name in ("receipt.json", "limits.json"))
    if (measure.digest(receipt), measure.digest(limits)) != checksums:
        raise ValueError("archive digest mismatch")
    data = json.loads(receipt.read_bytes())
    verify(data, json.loads(limits.read_bytes()), raw=args.raw, attempt=attempt)
    tables(data, timing=args.timing)
