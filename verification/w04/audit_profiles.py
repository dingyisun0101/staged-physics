"""Reconstruct training and independently replay the fresh W04 profile trials."""
import argparse
from pathlib import Path

import audit_holdout
import measure
import profiles
from audit import ARCHIVE, check_resources, read
from audit_network import check_files, tables
from holdout import DEADLINE
from radial import ROUNDS

ROOT = ARCHIVE / "w04-profile"
REVISIONS = {"staged-compute": "274eccffbcd0ebd500a2a8b11142d29f0ff930bc",
             "staged-math": "0210ca9e37540f38049f4a7f3539b101d3b04deb",
             "staged-physics": "aab10d46e41c1145231cc6d468b1bae486c9f9f2"}
BINARIES = {
    "radial": "da73a06c3315f5474dab3d38d09bd0b483162c5e283b6d58013d1931a9b9c7ce",
    "network": "105960944feac25fbc1b49c3eae7def8c4bb3cd09dde710e1b8c62441609d921",
}


def verify(family, data, limits):
    check_resources(data, limits)
    if (data["family"] != family or data["phase"] != "qualification" or data["dirty"]
            or not data.get("complete") or data.get("failure") or data["revisions"] != REVISIONS
            or data["binary_sha256"] != BINARIES[family] or data["flags"] != measure.FLAGS
            or not 0 < data["elapsed_s"] <= DEADLINE):
        raise ValueError("wrong measurement build or incomplete campaign")
    original = read(audit_holdout.ROOT / family / "receipt.json")
    for key in ("cpu", "gpu", "nvrtc", "rustc", "cargo", "python", "kernel", "clock_resolution_s"):
        if data[key] != original[key]:
            raise ValueError(f"training environment changed at {key}")
    if [r["round"] for r in data["telemetry"]] != [*range(-1, ROUNDS+1), "end"]:
        raise ValueError("missing round telemetry")
    if profiles.analyze(data) != data["results"]:
        raise ValueError("paired analysis disagrees with archived results")


def audit(family, raw=None):
    folder = ROOT / family
    data = read(folder / "receipt.json")
    verify(family, data, read(folder / "limits.json"))
    if raw is not None:
        check_files(raw / family, data)
        binary = "network" if family == "network" else "w04"
        if measure.digest(raw / "release" / binary) != BINARIES[family]:
            raise ValueError("local executable changed")
    return data


def placements(data):
    return audit_holdout.placement_rows(data, profiles.SIZES,
                                        lambda n: profiles.estimate(data["profile"], n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="optional original Cargo target directory")
    args = parser.parse_args()
    for family in profiles.SEEDS:
        data = audit(family, args.raw)
        print(f"{family} · {data['elapsed_s']:.3f} seconds")
        print(*placements(data), sep="\n")
        print()
        scored = [r for r in data["runs"] if r["round"] > 0]
        print(*tables({**data, "runs": scored}), sep="\n\n")
