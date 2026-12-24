#!/usr/bin/env python3
"""Run W02 sequentially in a verified grant. See QUALIFICATION.md."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "w01"))
from qualify import (AFFINITY, JOBS, RANK, ROUNDS, analyze, digest, metadata, output, persist)

SEED = 20261224
CASES = ("word", "real", "bath", "bath-word", "rk4", "rk4-word", "baoab", "baoab-word")
N = 131072
BINS = Path("target/w02")


def provider(key, case):
    binary, mode = key.split("-")
    if binary == "native":
        return mode
    if mode in ("cpu1", "cpu4"):
        return {"cpu1": "host", "cpu4": "rayon"}[mode]
    return "cuda-" + ("impulse" if case in ("word", "real") else case.replace("-word", "-impulse"))


def shape(case):
    thermal = case.startswith(("bath", "baoab"))
    chain = case.startswith(("rk4", "baoab"))
    steps = 256 if thermal else 512
    return dict(sites=N, steps=steps, chain=chain, thermal=thermal,
                cut=N // (64 if thermal else 8 if chain else 32),
                clocks=[11 + steps if thermal else 0,
                        23 + steps if case.endswith("word") or case == "real" else 0])


def sample(key, case, path):
    family, mode = key.split("-")
    cmd = ["taskset", "-c", AFFINITY.get(mode, "2"), BINS / family, mode, case, str(N), path]
    done = subprocess.run(cmd, text=True, capture_output=True, timeout=90)
    if done.returncode:
        raise RuntimeError(f"{key} {case} exit {done.returncode} {done.stderr}")
    dispatch = done.stderr.strip()
    if not dispatch.startswith(f"provider={provider(key, case)} "):
        raise ValueError(f"unexpected dispatch for {key} {case} {dispatch}")
    if key in ("native-cuda", "native-mixed") and "CUDA device 0:" not in dispatch:
        raise ValueError("missing GPU record")
    times = list(map(int, done.stdout.split()))
    if len(times) != 4 or min(times) <= 0 or sum(times[:3]) != times[3]:
        raise ValueError(f"invalid timer for {key}")
    row = dict(key=key, times=times, dispatch=dispatch, sha256=digest(path))
    payload = path.read_bytes()
    path.unlink()
    return row, payload


def validate(payload, entry, oracle):
    count = N + (N + 1 + entry["steps"] // 64 if entry["chain"] else 0)
    if (len(payload) != 16 + count * 8 or
            payload[:16] != struct.pack("<QQ", *entry["clocks"])):
        raise ValueError("wrong payload length or clocks")
    if not entry["thermal"] and payload != oracle:
        raise ValueError("deterministic payload mismatch")
    peak = 0.
    for (x,), (ref,) in zip(struct.iter_unpack("<d", payload[16:]),
                           struct.iter_unpack("<d", oracle[16:]), strict=True):
        if not math.isfinite(x) or not math.isfinite(ref):
            raise ValueError("nonfinite result")
        peak = max(peak, abs(x-ref) / (1 + abs(ref)))
    if peak > 2e-11:
        raise ValueError(f"thermal error {peak}")
    return peak


def baseline(key):
    if key == "native-mixed":
        return "native-mixed"
    return "native-cuda" if key.endswith(("cuda", "automatic")) else "native-oracle"


def order(count):
    rng = random.Random(SEED)
    for i in range(count + 1):
        cases = list(CASES)
        rng.shuffle(cases)
        for name in cases:
            jobs = JOBS.copy()
            rng.shuffle(jobs)
            yield i, name, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--diagnose", action="store_true", help="one unscored development block")
    args = parser.parse_args()
    if not args.diagnose and output("git", "status", "--porcelain"):
        parser.error("qualification requires a clean physics checkout")
    if (os.environ.get("RUSTFLAGS") != "-Ctarget-cpu=native" or
            os.environ.get("CARGO_PROFILE_RELEASE_CODEGEN_UNITS") != "1"):
        parser.error("use native instructions and one codegen unit")
    data = metadata(BINS / "native")
    data["native_executable_sha256"] = data.pop("executable_sha256")
    count = 0 if args.diagnose else ROUNDS
    data.update(
        staged_executable_sha256=digest(BINS / "staged"), lock_sha256=digest(ROOT / "Cargo.lock"),
        protocol_sha256=digest(ROOT / "QUALIFICATION.md"), codegen_units=1, affinity=AFFINITY,
        rounds=count, shuffle_seed=SEED, columns=["setup", "recurring", "completion", "total"],
        upper_rank=RANK, coverage=sum(math.comb(ROUNDS, j) for j in range(RANK)) / 2**ROUNDS,
        cases={case: dict(**shape(case), preflight={}, warmup=[], rounds=[]) for case in CASES},
        execution_order=[])
    args.receipt.touch(exist_ok=False)
    persist(data, args.receipt)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "payload"
        for case, entry in data["cases"].items():
            for key in ("native-oracle", "native-cuda", "native-mixed"):
                row, payload = sample(key, case, path)
                if key == "native-oracle":
                    oracle = payload
                row["max_scaled_error"] = validate(payload, entry, oracle)
                entry["preflight"][key] = row
                persist(data, args.receipt)
        for i, case, jobs in order(count):
            entry = data["cases"][case]
            block = entry["warmup"] if not i else []
            if i:
                entry["rounds"].append(block)
            data["execution_order"].append([i, case])
            for key in jobs:
                row, _ = sample(key, case, path)
                block.append(row)
                persist(data, args.receipt)
                if row["sha256"] != entry["preflight"][baseline(key)]["sha256"]:
                    raise ValueError(f"{key} {case} output mismatch {row}")
            if not i:
                ms = {r["key"]: round(r["times"][1]/1e6, 3) for r in block}
                print(case, *[ms[k] for k in JOBS], flush=True)
            else:
                print(i, case, flush=True)
    if count:
        analyze(data)
    data["finished_utc"] = datetime.now(timezone.utc).isoformat()
    persist(data, args.receipt)
    if count and not data["passed"]:
        raise SystemExit("one or more recurring bounds exceeded 1.10")


if __name__ == "__main__":
    main()
