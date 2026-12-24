"""Verify W04 network archives offline. Optionally compare every local raw file."""
import argparse
from fractions import Fraction
from pathlib import Path
from statistics import median
import struct

from audit import check_resources
from measure import FLAGS, digest
from network import (ARCHIVE, HERE, JOBS, MATCHES, MIXED, RANK, ROUNDS, STEPS,
                     analyze, exchange, freeze, load)

NAMES = {"workers": "Native four-worker CPU", "pool": "Fixed four-worker CPU",
         "cpu-auto": "Required CPU", "direct": "Native direct CPU", "indexed": "Native indexed CPU",
         "cuda": "Native CUDA", "gpu": "Required GPU", "hybrid": "Native mixed",
         "cpu": "Required CPU", "mixed": "Required mixed", "automatic": "Automatic"}
PROVIDERS = {"rayon": "four-worker CPU", MIXED: "mixed", "cuda-particle-rk4": "CUDA", "host": "CPU"}


def check_energy(n, raw, *, radial=False):
    """Recompute the last synchronized energy from the final velocity table."""
    # Use the declared masses and two components in logical order. Reduce each
    # 256-lane block in the same order and then reduce the block results.
    values = struct.unpack(f"<{2*n}d", raw[-16*n:])
    pairs = zip(values[::2], values[1::2], strict=True)
    work = [0.5 * (1.0 + (i % 3)/2 if radial else 1.0) * (a*a+b*b)
            for i, (a, b) in enumerate(pairs)]
    while len(work) > 1:
        sums = []
        for k in range(0, len(work), 256):
            block = work[k:k+256]
            block += [0.0]*(256-len(block))
            while len(block) > 1:
                width = len(block)//2
                block = [x+y for x, y in zip(block[:width], block[width:], strict=True)]
            sums.append(block[0])
        work = sums
    # The network sample also includes every lifetime and the issue counter.
    start = len(raw) - 32*n - (8 if radial else 8*(2+3*n//4))
    if raw[start:start+8] != struct.pack("<d", work[0]):
        raise ValueError("final velocity and kinetic energy disagree")


def check_pairs(data, matches=MATCHES, *, sizes=STEPS):
    """Check the exact ranks and decision again by counting, without sorting."""
    for n in sizes:
        samples = {(r["round"], r["job"]): r["ns"][1]
                   for r in data["runs"] if r["n"] == n and r["round"] > 0}
        summary = data["results"][str(n)]["recurring_ratios"]
        for job, references in matches.items():
            for ref in references:
                row = summary[f"{job}/{ref}"]
                pairs = [(samples[i, job], samples[i, ref]) for i in range(1, ROUNDS+1)]
                for name, rank in (("upper", RANK), ("median", (ROUNDS+1)//2)):
                    ratio = Fraction(row[name])
                    products = [x*ratio.denominator-y*ratio.numerator for x, y in pairs]
                    if not sum(d < 0 for d in products) < rank <= sum(d <= 0 for d in products):
                        raise ValueError(f"wrong rank for {n} {job}/{ref}")
                if row["pass"] != (sum(10*x <= 11*y for x, y in pairs) >= RANK):
                    raise ValueError("wrong decision at the exact cutoff")


def check_files(folder, data):
    if load(folder/"receipt.json") != data:
        raise ValueError(f"archived receipt differs from {folder}")
    if len(list(folder.glob("*.bin"))) != len(data["runs"]):
        raise ValueError("unexpected number of raw payloads")
    for r in data["runs"]:
        path = folder / f"{r['round']}-{r['n']}-{r['job']}.bin"
        if path.read_bytes() != bytes.fromhex(data["payloads"][str(r["n"])]):
            raise ValueError(f"raw payload mismatch {path}")


def audit(raw=None):
    diagnostics = load(HERE/"diagnostics.json")
    limits = load(HERE/"diagnostic-limits.json")
    frozen = load(HERE/"freeze.json")
    data = load(ARCHIVE/"w04-network.json")
    if data["revisions"]["staged-physics"] != "e6d89145b6f65378d44e5102695f430437410c3e":
        raise ValueError("wrong measurement revision")
    if freeze(diagnostics) != frozen:
        raise ValueError("incorrect calibration")
    check_resources(data, load(ARCHIVE/"w04-network-limits.json"))
    for i, (case, limit) in enumerate(zip(diagnostics, limits, strict=True), 1):
        check_resources(case, limit)
        for k in ("flags", "binary_sha256", "lock_sha256", "rustc", "cargo", "cpu", "gpu",
                  "nvrtc", "kernel", "python", "payloads"):
            if case[k] != data[k]:
                raise ValueError(f"changed {k}")
        for package in ("staged-compute", "staged-math"):
            if case["revisions"][package] != data["revisions"][package]:
                raise ValueError(f"changed dependency {package}")
        if raw:
            check_files(raw/f"d{i}", case)
    if raw:
        check_files(raw/"qualification", data)
        if digest(raw/"release/network") != frozen["binary_sha256"]:
            raise ValueError("local executable differs from the frozen build")
    if (data["dirty"] or data["phase"] != "qualification" or not data.get("complete")
            or any(data[k] != frozen[k] for k in ("projection", "binary_sha256", "lock_sha256"))
            or data["flags"] != FLAGS or data["elapsed_s"] > 1530
            or sum(d["elapsed_s"] for d in diagnostics) + data["elapsed_s"] > 1800):
        raise ValueError("unqualified build or incomplete campaign")
    if [r["round"] for r in data["telemetry"]] != [*range(ROUNDS+1), "end"]:
        raise ValueError("missing telemetry")
    if analyze(data) != data["results"]:
        raise ValueError("summaries differ from raw timings")
    for row in data["runs"]:
        if row["job"] in JOBS[:3]:
            n = row["n"]
            if exchange(n, STEPS[n], *row["updates"]) != frozen["boundary_traffic"][str(n)]:
                raise ValueError("unexpected boundary traffic")
    check_pairs(data)
    for n in STEPS:
        check_energy(n, bytes.fromhex(data["payloads"][str(n)]))
    return data


def tables(data):
    times, ratios = [], []
    for n, case in data["results"].items():
        rows = [r for r in data["runs"] if str(r["n"]) == n and r["round"]]
        for job, ns in case["median_ns"].items():
            samples = [r for r in rows if r["job"] == job]
            label = NAMES[job]
            if job in ("automatic", "cpu-auto"):
                label += " → " + PROVIDERS[samples[0]["provider"]]
            recurring = [r["ns"][1] for r in samples]
            drift = 100*(median(recurring[-5:])/median(recurring[:5])-1)
            a, b, c, total = [t/1e6 for t in ns]
            times.append(f"| {n} | {label} | {a:,.4f} | {b:,.3f} | {c:,.4f} | {total:,.3f} | {drift:+.2f}% |")
        for key, result in case["recurring_ratios"].items():
            job, ref = key.split("/")
            md, bound = (float(Fraction(result[k])) for k in ("median", "upper"))
            verdict = "Pass" if result["pass"] else "Unqualified"
            ratios.append(f"| {n} | {NAMES[job]} | {NAMES[ref]} | {md:.5f} | {bound:.5f} | {verdict} |")
    return "\n".join(times), "\n".join(ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="optional build root with d1, d2, d3 and qualification")
    args = parser.parse_args()
    print(*tables(audit(args.raw)), sep="\n\n")
