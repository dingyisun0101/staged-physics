"""Replay the two W04 graph comparisons, optionally checking the local binaries and files."""
import argparse
from pathlib import Path

import network
import radial
from audit import ARCHIVE, check_resources, read
from audit_network import check_energy, check_files, check_pairs, tables
from freeze import freeze
from measure import FLAGS, digest

BUILD = "68b11064c61154b5a982721a31ff7356700cb5c5"
ROOT = ARCHIVE / "w04-graphs"
ENVIRONMENT = ("revisions", "flags", "binary_sha256", "lock_sha256", "rustc", "cargo",
               "cpu", "gpu", "nvrtc", "kernel", "python", "clock_resolution_s")
FAMILIES = {"radial": radial, "network": network}


def verify(family, cases, limits, design, scored, previous):
    """Recreate the fit, schedules, results and independent checks before reporting."""
    protocol = FAMILIES[family]
    mixed = protocol is network
    if len(cases) != (3 if mixed else 1):
        raise ValueError("incorrect diagnostic count")
    if (network.freeze(cases) if mixed else freeze(cases[0])) != design:
        raise ValueError("costs or schedule differ from the excluded diagnostics")
    if (scored["revisions"]["staged-physics"] != BUILD or scored["flags"] != FLAGS
            or scored["phase"] != "qualification" or scored["elapsed_s"] > 1530
            or any(scored[k] != design[k] for k in ("binary_sha256", "lock_sha256", "projection"))):
        raise ValueError("incorrect measurement build or qualification settings")
    if [row["round"] for row in scored["telemetry"]] != [*range(radial.ROUNDS+1), "end"]:
        raise ValueError("incomplete telemetry")

    elapsed = 0
    for record, limit in zip([*cases, scored], limits, strict=True):
        check_resources(record, limit)
        if (not record.get("complete") or record["dirty"] or record.get("failure")
                or record["elapsed_s"] <= 0 or any(record[k] != scored[k] for k in ENVIRONMENT)):
            raise ValueError("incomplete record or build environment changed")
        if record["payloads"] != previous["payloads"]:
            raise ValueError("numerical payload changed since the earlier comparison")
        elapsed += record["elapsed_s"]
    if elapsed > 1800:
        raise ValueError("campaign time limit exceeded")
    if protocol.analyze(scored) != scored["results"]:
        raise ValueError("paired analysis differs from the archived results")
    check_pairs(scored, protocol.MATCHES)
    for n in radial.STEPS:
        check_energy(n, bytes.fromhex(scored["payloads"][str(n)]), radial=not mixed)
    if mixed:
        for row in scored["runs"]:
            if row["job"] in network.JOBS[:3]:
                n = row["n"]
                traffic = network.exchange(n, radial.STEPS[n], *row["updates"])
                if traffic != design["boundary_traffic"][str(n)]:
                    raise ValueError("changed boundary traffic")
    return elapsed


def audit(family, raw=None):
    """Use the tracked archive alone or also require all original local payload files."""
    folder = ROOT / family
    cases = read(folder / "diagnostics.json")
    limits = read(folder / "limits.json")
    design = read(folder / "freeze.json")
    scored = read(folder / "qualification.json")
    previous = read(ARCHIVE / f"w04-{family}.json")
    elapsed = verify(family, cases, limits, design, scored, previous)
    if raw is not None:
        for index, case in enumerate(cases, 1):
            check_files(raw / family / f"d{index}", case)
        check_files(raw / family / "qualification", scored)
        binary = "network" if family == "network" else "w04"
        if digest(raw / "release" / binary) != design["binary_sha256"]:
            raise ValueError("wrong executable")
        if read(raw / family / "freeze.json") != design:
            raise ValueError("wrong local frozen design")
    return scored, elapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="optional original Cargo target directory")
    args = parser.parse_args()
    total = 0
    for family in FAMILIES:
        data, elapsed = audit(family, args.raw)
        total += elapsed
        print(f"{family} · {elapsed:.3f} seconds")
        print(*tables(data), sep="\n\n")
    print(f"Both campaigns · {total:.3f} seconds")
