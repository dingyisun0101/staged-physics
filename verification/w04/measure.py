"""Collect a diagnostic or the fixed W04 qualification under tools/limited_run.py."""
import argparse
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import tomllib

from freeze import freeze
from radial import JOBS, STEPS, analyze, check_payload, schedule, validate

HERE = Path("verification/w04")
BINARY = Path(os.environ.get("CARGO_TARGET_DIR", "target/w04")) / "release/w04"
FLAGS = {"RUSTFLAGS": "-Ctarget-cpu=native -Cllvm-args=-fp-contract=off",
         "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1", "CUDA_VISIBLE_DEVICES": "0"}


def output(*args):
    return subprocess.check_output(args, text=True, timeout=5).strip()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def metadata(binary=BINARY):
    scope = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    quota, period = map(int, (scope / "cpu.max").read_text().split())
    memory = int((scope / "memory.max").read_text())
    if quota > 9*period or memory > 8*2**30 or 2 not in os.sched_getaffinity(0):
        raise ValueError("incorrect resource envelope")
    if any(os.environ.get(k) != v for k, v in FLAGS.items()):
        raise ValueError("incorrect build flags or device")
    lock = HERE / "Cargo.lock"
    pins = {p["name"]: p["source"].split("#")[1] for p in tomllib.loads(lock.read_text())["package"]
            if p.get("source", "").startswith("git+")}
    major, minor = ctypes.c_int(), ctypes.c_int()
    if ctypes.CDLL("libnvrtc.so.12").nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)):
        raise ValueError("cannot determine NVRTC version")
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "revisions": {**pins, "staged-physics": output("git", "rev-parse", "HEAD")},
        "dirty": bool(output("git", "status", "--porcelain")),
        "binary_sha256": digest(binary), "lock_sha256": digest(lock), "flags": FLAGS,
        "rustc": output("rustc", "-Vv"), "cargo": output("cargo", "-V"),
        "python": platform.python_version(), "kernel": platform.release(),
        "cpu": next(line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")),
        "gpu": output("nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total",
                      "--format=csv,noheader"),
        "nvrtc": f"{major.value}.{minor.value}", "cpu.max": [quota, period], "memory.max": memory,
        "affinity": [2], "clock_resolution_s": time.get_clock_info("monotonic").resolution,
    }


def telemetry():
    fields = "temperature.gpu,clocks.sm,utilization.gpu,power.draw"
    package = next((p.with_name(p.name.replace("_label", "_input"))
                    for p in Path("/sys/class/hwmon").glob("hwmon*/temp*_label")
                    if p.read_text().strip() == "Package id 0"), None)
    frequency = Path("/sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq")
    return {"load_1m": os.getloadavg()[0],
            "cpu_khz": int(frequency.read_text()) if frequency.exists() else None,
            "package_millidegrees": int(package.read_text()) if package else None,
            fields: output("nvidia-smi", "-i", "0", "--query-gpu=" + fields, "--format=csv,noheader")}


def persist(path, data, start):
    data["elapsed_s"] = time.monotonic() - start
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def invoke(key, path, projection, deadline, *, sizes=STEPS):
    index, n, job = key
    args = ["taskset", "-c", "2", BINARY, job, str(n), path, *map(str, projection)]
    provider, *ns = subprocess.check_output(args, text=True, timeout=deadline-time.monotonic()).split()
    payload = path.read_bytes()
    return {"round": index, "n": n, "job": job, "provider": provider,
            "ns": list(map(int, ns)), "sha256": check_payload(n, payload, sizes=sizes)}, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("diagnostic", "qualification"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--diagnostic", type=Path, default=HERE / "diagnostic.json")
    parser.add_argument("--freeze", type=Path, default=HERE / "freeze.json")
    args = parser.parse_args()
    start = time.monotonic()
    qualify = args.phase == "qualification"
    deadline = start + (1530 if qualify else 90)
    folder = args.directory
    folder.mkdir(parents=True, exist_ok=False)
    receipt = folder / "receipt.json"
    data = metadata()
    data.update(phase=args.phase, projection=[2, 1, 0, 0], runs=[], payloads={}, telemetry=[])
    jobs = [(0, n, job) for n in STEPS for job in JOBS]
    if qualify:
        frozen = json.loads(args.freeze.read_text())
        if frozen != freeze(json.loads(args.diagnostic.read_text())):
            raise ValueError("inconsistent diagnostic or frozen design")
        if data["dirty"] or any(data[k] != frozen[k] for k in ("binary_sha256", "lock_sha256")):
            raise ValueError("checkout or executable differs from frozen build")
        data["projection"] = frozen["projection"]
        jobs.extend(schedule())
    persist(receipt, data, start)
    try:
        for key in jobs:
            index, n, job = key
            if not data["telemetry"] or index != data["telemetry"][-1]["round"]:
                data["telemetry"].append({"round": index, **telemetry()})
                print(f"round {index} at {time.monotonic()-start:.2f} s", flush=True)
            row, payload = invoke(key, folder / f"{index}-{n}-{job}.bin", data["projection"], deadline)
            data["runs"].append(row)
            reference = data["payloads"].setdefault(str(n), payload.hex())
            if payload.hex() != reference:
                raise ValueError(f"bit mismatch for {key}")
            validate(row, key, data["projection"], sha256(payload).hexdigest())
            if qualify and row["sha256"] != frozen["payload_sha256"][str(n)]:
                raise ValueError(f"payload differs from preflight for {key}")
            if not qualify:
                print(n, job, row["provider"], row["ns"], flush=True)
            persist(receipt, data, start)
        if qualify:
            data["telemetry"].append({"round": "end", **telemetry()})
            data["results"] = analyze(data)
        if digest(BINARY) != data["binary_sha256"] or time.monotonic() > deadline:
            raise ValueError("executable changed or time limit exceeded")
        data["complete"] = True
    except Exception as error:
        data["failure"] = str(error)
        raise
    finally:
        persist(receipt, data, start)


if __name__ == "__main__":
    main()
