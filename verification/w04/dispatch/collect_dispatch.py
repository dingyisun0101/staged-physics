"""Bounded W04 CPU scheduling study using the corrected adaptive reference bytes."""
from collections.abc import Callable
from dataclasses import dataclass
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

from build_dispatch import BASE, BINS, HERE, ROOT, digest, hashes as binaries
import ceiling
import measure
import radial

FLAGS = {**measure.FLAGS, "CUDA_VISIBLE_DEVICES": ""}
CPUS = [2, 4, 6, 8]
SEED = 10424
ROUNDS = 41
BUDGET = 300
JOBS = (*ceiling.NATIVE_POOLS, "exact2", "exact3", *ceiling.SHARED)
NARROW = ("shared2", "shared3", "exact2", "exact3")
SIZES = (16, 28, 60)
REFERENCE = Path("docs/verification/w04-adaptive/corrected/receipt.json")
REFERENCE_HASH = "7529726feeaac2f9da7ff352bcfbed25ca727f52f7c502acd6d1c4ef5de0309d"


def cases(n):
    """Packed covers each multi-region fold. Balancing differs at sixty sites."""
    jobs = [(v, j) for v in ("plain", "trace") for j in JOBS]
    if n > 16:
        jobs.extend(("packed", j) for j in NARROW)
    if n == 60:
        jobs.extend(("balanced", j) for j in NARROW)
    return jobs


@dataclass(frozen=True)
class Design:
    """Vary the binaries and case list while keeping all reference and timing checks."""
    root: Path
    here: Path
    base: str
    binaries: Callable
    seed: int
    cases: Callable

    @property
    def folder(self):
        return self.root / "results"


DEFAULT = Design(ROOT, HERE, BASE, binaries, SEED, cases)


def schedule(design=DEFAULT):
    rng = random.Random(design.seed)
    groups = [(n, f) for n in SIZES for f in BINS]
    for index in range(-1, ROUNDS + 1):
        for n, family in groups if index % 2 else reversed(groups):
            jobs = design.cases(n)
            if index > 0:
                rng.shuffle(jobs)
            for variant, job in jobs:
                yield index, family, n, variant, job


def references(sizes=SIZES):
    """Share the exact clocks, fields, observations and native event references."""
    if digest(REFERENCE) != REFERENCE_HASH:
        raise ValueError("changed reference")
    models = json.loads(REFERENCE.read_bytes())["models"]
    payloads = {(f, n): bytes.fromhex(m["payloads"][str(n)])
                for f, m in models.items() for n in sizes}
    events = {r["n"]: r["events"] for r in models["network"]["runs"]
              if r["round"] == -1 and r["job"] == "direct" and r["n"] in sizes}
    return payloads, events


def validate(row, key, refs):
    index, family, n, variant, job = key
    payloads, events = refs
    native = job in ceiling.NATIVE_POOLS
    width = int(job[-1])
    capacity = 4 if job in ceiling.SHARED else width
    ranked = [] if native else [[width, 1], *[[i, 10*i] for i in range(1, capacity+1) if i != width]]
    if (row["family"] != family or row["variant"] != variant or row["capacity"] != capacity
            or row["workers"] != width or row["ranked"] != ranked
            or row["cpu_ps"] != (None if native else [10, 1])):
        raise ValueError(f"unexpected dispatch for {key}")
    radial.validate_sample(row, (index, n, job), "native-workers" if native else "rayon",
                           sha256(payloads[family, n]).hexdigest())
    expected = None
    if family == "network":
        # Only the native driver exposes event counters, the staged default is zeros.
        expected = [0]*6
        if native:
            expected = events[n] if index < 0 else [0]*4 + events[n][-2:]
    if row["events"] != expected:
        raise ValueError(f"unexpected counts for {key}")
    if Path(variant).name == "trace":
        count = {16: [2, 3, 4], 28: [4, 6, 4], 60: [8, 8, 8]}[n][width-2]
        if row["shape"] != [512, width, count]:
            raise ValueError(f"changed iteration shape for {key}")
        before, span, after, work, longest, spread, full = row["trace_ns"]
        if (any(type(t) is not int or t < 0 for t in row["trace_ns"])
                or not 0 < before + span + after <= row["ns"][1]
                or not 0 < longest <= span or not longest <= work <= width*span
                or not spread <= span <= spread + longest or full > span or full*width > work):
            raise ValueError(f"inconsistent intervals for {key}")
    elif "trace_ns" in row or "shape" in row:
        raise ValueError(f"unexpected trace for {key}")


def raw_path(key, design=DEFAULT):
    return design.folder / ("-".join(map(str, key)).replace("/", "-") + ".bin")


def invoke(key, deadline, refs, design=DEFAULT):
    index, family, n, variant, job = key
    path = raw_path(key, design)
    binary = design.root / variant / BINS[family]
    if job in ceiling.NATIVE_POOLS:
        costs = ["0"]*4
    else:
        points = ceiling.profile_for({}, "shared" + job[-1])["points"]
        costs = ["ceiling", *(",".join(map(str, point)) for point in points)]
    return execute(key, deadline, refs, binary, path, costs, CPUS)


def execute(key, deadline, refs, binary, path, costs, cpus):
    """Run one CPU process, reject device projections and check every output byte."""
    index, family, n, variant, job = key
    args = ["taskset", "-c", ",".join(map(str, cpus)), binary, job, str(n), path, "inspect", *costs]
    if family == "network":
        args += ["0", "0", "0", "preflight" if index < 0 else "qualification"]
    lines = subprocess.check_output(args, text=True, timeout=deadline-time.monotonic()).splitlines()
    row = {"round": index, "n": n, "family": family, "variant": variant, "job": job,
           "sha256": digest(path), "events": None, "cpu_ps": None}
    if Path(variant).name == "trace":
        tag, passes, width, regions, totals = lines.pop(0).split(maxsplit=4)
        if tag != "trace":
            raise ValueError("missing trace")
        row["shape"] = list(map(int, (passes, width, regions)))
        row["trace_ns"] = json.loads(totals)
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
    if tag != "dispatch" or path.read_bytes() != refs[0][family, n]:
        raise ValueError(f"missing dispatch or changed numerical output for {key}")
    return row


def persist(path, data, start):
    """Publish a complete snapshot between rounds, with one line per sample."""
    data["elapsed_s"] = time.monotonic() - start
    partial = path.with_suffix(".partial")
    header = {k: v for k, v in data.items() if k != "runs"}
    with partial.open("w") as out:
        out.write(json.dumps(header)[:-1] + ',\n"runs": [\n')
        out.write(",\n".join(map(json.dumps, data["runs"])))
        out.write("\n]}\n")
    partial.replace(path)


def environment(design=DEFAULT):
    scope = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    quota, period = map(int, (scope / "cpu.max").read_text().split())
    memory = int((scope / "memory.max").read_text())
    lock = digest(HERE.parent / "Cargo.lock")
    hashes = design.binaries()
    if (quota != 9*period or memory != 8*2**30 or not set(CPUS) <= os.sched_getaffinity(0)
            or measure.output("git", "status", "--porcelain") or lock != ceiling.LOCK
            or any(os.environ.get(k) != v for k, v in FLAGS.items())
            or hashes != json.loads((design.root / "binaries.json").read_bytes())
            or hashes != json.loads((design.here / "binaries.json").read_bytes())):
        raise ValueError("incorrect scope, build settings, binary or checkout")
    return {"driver": measure.output("git", "rev-parse", "HEAD"), "base": design.base,
            "lock_sha256": lock, "binaries": hashes, "flags": FLAGS, "cpus": CPUS,
            "cpu": next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                        if s.startswith("model name")), "rustc": measure.output("rustc", "-Vv"),
            "python": platform.python_version(), "quota": [quota, period], "memory": memory}


def collect(design=DEFAULT):
    start = time.monotonic()
    refs = references()
    data = {"utc": datetime.now(timezone.utc).isoformat(), **environment(design),
            "seed": design.seed, "rounds": ROUNDS, "sizes": list(SIZES), "runs": [], "telemetry": []}
    design.folder.mkdir(exist_ok=False)
    receipt = design.folder / "receipt.json"
    try:
        for key in schedule(design):
            if not data["telemetry"] or data["telemetry"][-1]["round"] != key[0]:
                persist(receipt, data, start)
                data["telemetry"].append({"round": key[0], "load_1m": os.getloadavg()[0],
                                          "elapsed_s": time.monotonic()-start})
                print(f"Round {key[0]} at {data['elapsed_s']:.2f} s", flush=True)
            row = invoke(key, start + BUDGET, refs, design)
            data["runs"].append(row)
            validate(row, key, refs)
        if any(data[k] != v for k, v in environment(design).items()):
            raise ValueError("environment changed")
        data["complete"] = True
    finally:
        persist(receipt, data, start)
    print(f"{len(data['runs'])} outputs checked in {data['elapsed_s']:.2f} s")


if __name__ == "__main__":
    collect()
