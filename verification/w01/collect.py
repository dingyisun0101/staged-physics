#!/usr/bin/env python3
"""Collect a fixed, sequential W01 native comparison inside tools/limited_run.py."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import ctypes
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import statistics
import struct
import subprocess
from tempfile import TemporaryDirectory

CASES = {"compact": (65_536, 2048), "large": (1_048_576, 512)}
CPUS = {"oracle": "2", "cpu1": "2", "cpu4": "0,2,4,6", "cuda": "2"}
BACKENDS = ("cpu1", "cpu4", "cuda")
ROUNDS = 7
PERIOD = 64


def output(*command):
    """Require successful completion before reading the result."""
    return subprocess.check_output(command, text=True).strip()


def metadata(binary):
    """Record binary provenance without storing host names or workspace paths."""
    model = next(line.split(":", 1)[1].strip() for line in
                 Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    nvrtc = ctypes.CDLL("libnvrtc.so.12")
    major, minor = ctypes.c_int(), ctypes.c_int()
    if nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) != 0:
        raise RuntimeError("NVRTC version lookup failed")
    return {
        "source_commit": output("git", "rev-parse", "HEAD"),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "executable_sha256": sha256(binary.read_bytes()).hexdigest(),
        "lock_sha256": sha256(Path("verification/w01/Cargo.lock").read_bytes()).hexdigest(),
        "rustc": output("rustc", "-Vv"),
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "host": platform.system() + " " + platform.release() + " " + platform.machine(),
        "cpu": model, "affinity": CPUS,
        "gpu": output("nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total",
                      "--format=csv,noheader"),
        "nvrtc": f"CUDA {major.value}.{minor.value}, fmad=false, ftz=false, prec-div=true",
        "precision": "binary64",
        "dt": 1/64, "energy_period": PERIOD, "rounds": ROUNDS,
        "timing_units": "ns", "cases": {},
    }


def invoke(binary, backend, verb, *args):
    """Keep each process in its assigned subset of the parent resource grant."""
    command = ["taskset", "-c", CPUS[backend], binary, verb, backend, *args]
    job = subprocess.run(command, check=True, capture_output=True, text=True)
    if backend == "cuda" and "CUDA device 0:" not in job.stderr:
        raise RuntimeError("Missing device record")
    return job.stdout.strip(), job.stderr.strip()


def capture(binary, backend, name, path):
    """The binary stops its final timer before serializing the host-owned outputs."""
    result, _ = invoke(binary, backend, "sample", name, path)
    setup, recurring, completion, total = map(int, result.split())
    if min(setup, recurring, completion) <= 0 or total != setup + recurring + completion:
        raise ValueError("invalid timing record")
    payload = path.read_bytes()
    path.unlink()
    n, steps = CASES[name]
    if len(payload) != 8 * (2*n + steps//PERIOD + 1):
        raise ValueError("incomplete output")
    return payload, dict(backend=backend, setup=setup, recurring=recurring,
                         completion=completion, total=total, digest=sha256(payload).hexdigest())


def compare(expected, actual, case, backend):
    """Compare every byte independently of the digest saved in the receipt."""
    if expected != actual:
        offset = next(i for i, (x,y) in enumerate(zip(expected, actual)) if x != y)
        raise ValueError(f"{case} {backend} first difference at binary64 value {offset//8}")


def summarize(samples):
    """Descriptive statistics only. Native-only runs cannot estimate staged overhead."""
    result = {}
    for backend in BACKENDS:
        rows = [s for s in samples if s["backend"] == backend]
        if len(rows) != ROUNDS:
            raise ValueError("missing repetitions")
        result[backend] = {
            measure: statistics.median(row[measure] for row in rows)
            for measure in ("setup", "recurring", "completion", "total")
        }
        result[backend]["recurring_range"] = [min(row["recurring"] for row in rows),
                                                max(row["recurring"] for row in rows)]
    return result


def collect(binary, receipt, scratch):
    """Check small cases, then all large outputs, before starting any recorded round."""
    checks = {}
    for backend in BACKENDS:
        check, device = invoke(binary, backend, "verify")
        checks[backend] = {"continuous_errors": check.splitlines(), "device": device.splitlines()}
    receipt["checks"] = checks
    references = {}
    for name, (n, steps) in CASES.items():
        print(f"Validating {name} against whole-array RK4", flush=True)
        expected, oracle = capture(binary, "oracle", name, scratch)
        references[name] = expected
        trace = struct.unpack_from(f"<{steps//PERIOD+1}d", expected)
        drift = max(abs(e/trace[0] - 1) for e in trace)
        if not all(map(math.isfinite, trace)) or drift >= 1e-6:
            raise ValueError("invalid reference energy")
        case = {"sites": n, "steps": steps, "reference_sha256": oracle["digest"],
                "energy": trace, "max_relative_energy_drift": drift, "warmup": [], "samples": []}
        receipt["cases"][name] = case
        for backend in BACKENDS:
            actual, row = capture(binary, backend, name, scratch)
            compare(expected, actual, name, backend)
            case["warmup"].append(row)
        print(f"{name} all full warm-ups matched", flush=True)

    for i in range(ROUNDS):
        shift = i % len(BACKENDS)
        for name, case in receipt["cases"].items():
            for backend in BACKENDS[shift:] + BACKENDS[:shift]:
                actual, row = capture(binary, backend, name, scratch)
                compare(references[name], actual, name, backend)
                case["samples"].append(dict(round=i+1, **row))
        print(f"Completed round {i+1}/{ROUNDS}", flush=True)
    for case in receipt["cases"].values():
        case["medians"] = summarize(case["samples"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh receipt path")
    if output("git", "status", "--porcelain", "--", "verification/w01"):
        parser.error("commit the fixture before collecting a receipt")
    if not {0, 2, 4, 6}.issubset(os.sched_getaffinity(0)):
        parser.error("insufficient CPU grant")
    receipt = metadata(args.binary)
    try:
        with TemporaryDirectory(dir=args.output.parent) as temp:
            collect(args.binary, receipt, Path(temp)/"fields.bin")
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"native command failed: {exc.stderr}") from exc
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    with args.output.open("x") as file:
        json.dump(receipt, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
