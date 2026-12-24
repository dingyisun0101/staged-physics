"""Collect the W04 CPU diagnostic in a single bounded job, without accelerator queries."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

from build import BASE, HERE, ROOT, VARIANTS, digest

sys.path.insert(0, str(HERE.parent))
import ceiling
import measure
import radial

FLAGS = {**measure.FLAGS, "CUDA_VISIBLE_DEVICES": ""}
CPUS = [2, 4, 6, 8]
SEED = 10422
ROUNDS = 41
BUDGET = 300
JOBS = (*ceiling.NATIVE_POOLS, "exact2", "exact3", *ceiling.SHARED)
FAMILIES = {"radial": "w04", "network": "network"}
CASES = [(family, variant, job) for family in FAMILIES for variant in VARIANTS
         if family == "network" or variant != "timed" for job in JOBS]
FOLDER = ROOT / "results"


def schedule():
    rng = random.Random(SEED)
    for index in range(-1, ROUNDS + 1):
        cases = CASES.copy()
        if index > 0:
            rng.shuffle(cases)
        for case in cases:
            yield index, *case


def references():
    """Compare directly to the frozen W04 clock, observations and final fields."""
    root = Path("docs/verification/w04-ceiling")
    payloads = {}
    for family in FAMILIES:
        data = json.loads((root / family / "receipt.json").read_bytes())
        payloads[family] = bytes.fromhex(data["payloads"]["16"])
        if family == "network":
            events = next(r["events"] for r in data["runs"] if
                          (r["round"], r["n"], r["job"]) == (-1, 16, "direct"))
    return payloads, events


def validate(row, key, refs):
    index, family, variant, job = key
    payloads, events = refs
    native = job in ceiling.NATIVE_POOLS
    width = int(job[-1])
    capacity = 4 if job in ceiling.SHARED else width
    ranked = [] if native else [[width, 1], *[[i, 10*i] for i in range(1, capacity+1) if i != width]]
    if (row["family"] != family or row["variant"] != variant or row["capacity"] != capacity
            or row["workers"] != width or row["ranked"] != ranked
            or row["cpu_ps"] != (None if native else [10, 1])):
        raise ValueError(f"unexpected dispatch for {key}")
    radial.validate_sample(row, (index, 16, job), "native-workers" if native else "rayon",
                           sha256(payloads[family]).hexdigest())
    expected = None
    if family == "network":
        # Only the native driver exposes event counters, the staged default is zeros.
        expected = [0]*6
        if native:
            expected = events if index < 0 else [0]*4 + events[-2:]
    if row["events"] != expected:
        raise ValueError(f"unexpected counts for {key}")
    if variant == "timed":
        ns = row["phase_ns"]
        if (row["calls"] != [128, 512, 512, 128] or len(ns) != 4
                or any(type(t) is not int or t <= 0 for t in ns) or sum(ns) >= row["ns"][1]):
            raise ValueError(f"unexpected phase measurements for {key}")
    elif "phase_ns" in row or "calls" in row:
        raise ValueError(f"unexpected probes for {key}")


def raw_path(key):
    return FOLDER / ("-".join(map(str, key)) + ".bin")


def invoke(key, deadline, refs):
    index, family, variant, job = key
    path = raw_path(key)
    binary = ROOT / variant / FAMILIES[family]
    args = ["taskset", "-c", ",".join(map(str, CPUS)), binary, job, "16", path, "inspect"]
    if job in ceiling.NATIVE_POOLS:
        args += ["0"]*4
    else:
        points = ceiling.profile_for({}, "shared" + job[-1])["points"]
        args += ["ceiling", *(",".join(map(str, point)) for point in points)]
    if family == "network":
        args += ["0", "0", "0", "preflight" if index < 0 else "qualification"]
    lines = subprocess.check_output(args, text=True, timeout=deadline-time.monotonic()).splitlines()
    row = {"round": index, "n": 16, "family": family, "variant": variant, "job": job,
           "sha256": digest(path), "events": None, "cpu_ps": None}
    if variant == "timed":
        phases = lines.pop(0).removeprefix("phases ")
        row["phase_ns"], end = json.JSONDecoder().raw_decode(phases)
        row["calls"] = json.loads(phases[end:])
    first, dispatch, *extra = lines
    row["provider"], *fields = first.split(maxsplit=5)
    row["ns"] = list(map(int, fields[:4]))
    if family == "network":
        row["events"], end = json.JSONDecoder().raw_decode(fields[4])
        if json.loads(fields[4][end:]) != [0]*3:
            raise ValueError("unexpected transfer calibration")
    tag, capacity, selected, ranked = dispatch.split(maxsplit=3)
    row.update(capacity=int(capacity), workers=int(selected), ranked=json.loads(ranked))
    if extra:
        line, = extra
        if not line.startswith("cpu "):
            raise ValueError("unexpected device projection")
        row["cpu_ps"] = json.loads(line[4:])
    if tag != "dispatch" or path.read_bytes() != refs[0][family]:
        raise ValueError(f"missing dispatch or changed numerical output for {key}")
    return row


def binaries():
    return {name: digest(ROOT / name) for name in sorted(
        {f"{variant}/{FAMILIES[family]}" for family, variant, _ in CASES})}


def environment():
    scope = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    quota, period = map(int, (scope / "cpu.max").read_text().split())
    memory = int((scope / "memory.max").read_text())
    lock = digest(HERE.parent / "Cargo.lock")
    hashes = binaries()
    if (quota != 9*period or memory != 8*2**30 or not set(CPUS) <= os.sched_getaffinity(0)
            or measure.output("git", "status", "--porcelain") or lock != ceiling.LOCK
            or any(os.environ.get(k) != v for k, v in FLAGS.items())
            or hashes != json.loads((ROOT / "binaries.json").read_bytes())
            or hashes != json.loads((HERE / "binaries.json").read_bytes())):
        raise ValueError("incorrect scope, build settings, binary or checkout")
    return {"driver": measure.output("git", "rev-parse", "HEAD"), "base": BASE,
            "lock_sha256": lock, "binaries": hashes, "flags": FLAGS, "cpus": CPUS,
            "cpu": next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                        if s.startswith("model name")), "rustc": measure.output("rustc", "-Vv"),
            "python": platform.python_version(), "quota": [quota, period], "memory": memory}


def collect():
    start = time.monotonic()
    refs = references()
    data = {"utc": datetime.now(timezone.utc).isoformat(), **environment(),
            "seed": SEED, "rounds": ROUNDS, "rows": VARIANTS, "runs": [], "telemetry": []}
    FOLDER.mkdir(exist_ok=False)
    receipt = FOLDER / "receipt.json"
    try:
        for key in schedule():
            if not data["telemetry"] or data["telemetry"][-1]["round"] != key[0]:
                measure.persist(receipt, data, start)
                data["telemetry"].append({"round": key[0], "load_1m": os.getloadavg()[0],
                                          "elapsed_s": time.monotonic()-start})
                print(f"Round {key[0]} at {data['elapsed_s']:.2f} s", flush=True)
            row = invoke(key, start + BUDGET, refs)
            data["runs"].append(row)
            validate(row, key, refs)
        if any(data[k] != v for k, v in environment().items()):
            raise ValueError("environment changed")
        data["complete"] = True
    finally:
        measure.persist(receipt, data, start)
    print(f"{len(data['runs'])} outputs checked in {data['elapsed_s']:.2f} s")


if __name__ == "__main__":
    collect()
