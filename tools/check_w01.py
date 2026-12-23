#!/usr/bin/env python3
"""Build and check the staged CPU chain against both W01 reference payloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/verification/w01-native.json"
FLAGS = "-Ctarget-cpu=native"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(name, spec, period, binary, oracle):
    with tempfile.TemporaryDirectory() as folder:
        actual = Path(folder) / "staged"
        subprocess.run(["taskset", "-c", "2", binary, name, actual], check=True)
        payload = actual.read_bytes()
        count = 1 + spec["steps"] // period
        size = 8 * (count + 2 * spec["sites"])
        if len(payload) != size:
            raise ValueError(f"{name} expected {size} bytes, received {len(payload)}")
        trace = struct.unpack_from(f"<{count}d", payload)
        if payload[:8 * count] != struct.pack(f"<{count}d", *spec["energy"]):
            raise ValueError(f"{name} energy trace differs from the archived trace")
        digest = hashlib.sha256(payload).hexdigest()
        if digest != spec["reference_sha256"]:
            raise ValueError(f"{name} field data differs from the archived reference")
        if oracle:
            expected = Path(folder) / "reference"
            subprocess.run(["taskset", "-c", "2", oracle, "sample", "oracle", name, expected],
                           check=True)
            if expected.read_bytes() != payload:
                raise ValueError(f"{name} output differs from the fresh reference")
        print(f"{name} matched all {len(payload) // 8} binary64 values", flush=True)
        return {
            "sites": spec["sites"],
            "steps": spec["steps"],
            "energy_count": count,
            "final_field_values": 2 * spec["sites"],
            "max_relative_energy_drift": max(abs(x / trace[0] - 1.0) for x in trace),
            "payload_sha256": digest,
            "matches_archived_digest_and_trace": True,
            "matches_fresh_reference_bytes": True if oracle else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, help="new JSON output path")
    parser.add_argument("--oracle", type=Path, help="also run the independent w01-native solver")
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error("choose a new receipt path")
    if 2 not in os.sched_getaffinity(0):
        parser.error("the W01 protocol requires logical CPU 2")
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "Cargo.toml", "Cargo.lock", "src", "examples",
         "tools/check_w01.py", "docs/verification/w01-native.json"], cwd=ROOT)
    if changes:
        parser.error("commit the implementation and comparison inputs before recording evidence")
    native = json.loads(REFERENCE.read_text())
    target = ROOT / "target"
    subprocess.run(["cargo", "build", "--locked", "--release", "--features", "chain",
                    "--example", "spring_chain", "--target-dir", target],
                   cwd=ROOT, env={**os.environ, "RUSTFLAGS": FLAGS}, check=True)
    binary = target / "release/examples/spring_chain"
    result = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 text=True, cwd=ROOT).strip(),
        "scope": "single CPU thread, correctness only",
        "logical_cpu": 2,
        "cpu": next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo")
                    .read_text().splitlines() if line.startswith("model name")),
        "rustc": subprocess.check_output(["rustc", "-Vv"], text=True, cwd=ROOT).strip(),
        "rustflags": FLAGS,
        "lock_sha256": sha256(ROOT / "Cargo.lock"),
        "executable_sha256": sha256(binary),
        "reference_record_sha256": sha256(REFERENCE),
        "oracle_executable_sha256": sha256(args.oracle) if args.oracle else None,
        "dt": native["dt"],
        "energy_period": native["energy_period"],
        "cases": {name: compare(name, native["cases"][name], native["energy_period"],
                                binary, args.oracle) for name in ("compact", "large")},
    }
    args.receipt.parent.mkdir(exist_ok=True, parents=True)
    with args.receipt.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
