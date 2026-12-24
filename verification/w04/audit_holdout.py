"""Replay W04 placement at uncalibrated sizes. No device or build required."""
import argparse
from fractions import Fraction
from pathlib import Path

import audit_graphs
import holdout
import network
from audit import ARCHIVE, check_resources, read
from audit_network import NAMES, PROVIDERS, check_files, tables
from measure import FLAGS, digest
from radial import ROUNDS

BUILD = "29b17939567ab5da7891b41ca906d8a08ed931bf"
BINARIES = {
    "radial": "970f430aba35e1aa85ca94fe85bd6e0233df8e7e3976f3ebf6aa9f59e82e1de7",
    "network": "3f5eced53482860e7a9fae7b531d5fc059721c7ffe087b874c53cd1a691ee3ac",
}
ROOT = ARCHIVE / "w04-holdout"


def verify(family, data, limit):
    """Check the input calibration and environment, then derive every result again."""
    original, _ = audit_graphs.audit(family)
    check_resources(data, limit)
    if (data["family"] != family or data["phase"] != "qualification"
            or not data.get("complete") or data.get("failure") or data["dirty"]
            or not 0 < data["elapsed_s"] <= holdout.DEADLINE
            or data["binary_sha256"] != BINARIES[family]
            or data["flags"] != FLAGS or data["projection"] != original["projection"]
            or data["revisions"] != {**original["revisions"], "staged-physics": BUILD}):
        raise ValueError("inconsistent campaign or build")
    for key in ("cpu", "gpu", "nvrtc", "rustc", "cargo", "lock_sha256", "python", "kernel"):
        if data[key] != original[key]:
            raise ValueError(f"calibration environment changed at {key}")
    if [row["round"] for row in data["telemetry"]] != [*range(-1, ROUNDS+1), "end"]:
        raise ValueError("incomplete telemetry")
    if holdout.analyze(data) != data["results"]:
        raise ValueError("paired analysis differs from the archived results")


def audit(family, raw=None):
    folder = ROOT / family
    data = read(folder / "receipt.json")
    verify(family, data, read(folder / "limits.json"))
    if raw is not None:
        check_files(raw / family, data)
        binary = "network" if family == "network" else "w04"
        if digest(raw / "release" / binary) != data["binary_sha256"]:
            raise ValueError("executable differs from the measured build")
    return data


def placements(data):
    """Compare projected and measured recurring times over the same step count."""
    family = data["family"]
    costs = data["projection"]
    cpu, gpu, cf, gf = costs[:4]

    def project(n):
        if family == "network":
            return network.projections(n, costs)
        return [cpu*n*n + cf*1000, gpu*n*n + gf*1000]

    return placement_rows(data, holdout.SIZES, project)


def placement_rows(data, sizes, project):
    native = holdout.strategies(data["family"])[:3]
    for n, steps in sizes.items():
        case = data["results"][str(n)]
        times = case["median_ns"]
        fastest = min(native, key=lambda j: times[j][1])
        choice = next(r["provider"] for r in data["runs"]
                      if r["n"] == n and r["job"] == "automatic" and r["round"] > 0)
        host, device = (ps*steps/1e9 for ps in project(n))
        ratios = case["recurring_ratios"]
        worst = max(Fraction(r["upper"]) for r in ratios.values())
        status = "Pass" if all(r["pass"] for r in ratios.values()) else "Unqualified"
        label = NAMES[fastest].removeprefix("Native ")
        selected = "indexed CPU" if choice == "host" else PROVIDERS[choice]
        yield (f"| {n} | {host:,.2f} | {device:,.2f} | {selected} | {label} | "
               f"{times[fastest][1]/1e6:,.2f} | {times['automatic'][1]/1e6:,.2f} | "
               f"{100*(float(worst)-1):+.2f}% | {status} |")


def transfers(data):
    """Apply frozen prices to the declared bound and to the native update trace."""
    prices = data["projection"][4:]
    for n, steps in holdout.SIZES.items():
        changes, impulses = next(row["updates"] for row in data["runs"]
                                 if row["n"] == n and row["job"] == "hybrid" and row["round"] < 0)
        bound = network.exchange(n, steps, steps, steps)
        trace = network.exchange(n, steps, changes, impulses)
        yield (f"| {n} | {changes} | {impulses} | {network.charge(bound, prices)/1e9:.3f} | "
               f"{network.charge(trace, prices)/1e9:.3f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="optional original Cargo target directory")
    args = parser.parse_args()
    for family in holdout.SEEDS:
        data = audit(family, args.raw)
        print(f"{family} · {data['elapsed_s']:.3f} seconds")
        print(*placements(data), sep="\n")
        print()
        if family == "network":
            print(*transfers(data), sep="\n")
            print()
        scored = [r for r in data["runs"] if r["round"] > 0]
        print(*tables({**data, "runs": scored}), sep="\n\n")
