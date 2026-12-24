"""Compare fixed and adaptive force regions on CPU under one verified five-minute cap."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import build_adaptive as build

sys.path.insert(0, str(build.HERE.parent))
import ceiling as c
import measure
import radial

SIZES = (8, 12, 16, 20, 24, 28, 32, 36, 60, 104)
MODELS = {"radial": sorted((*SIZES, 17, 37)), "network": list(SIZES)}
JOBS = (*c.NATIVE_POOLS, *c.SHARED)
SEED = 10423
BUDGET = 300
FLAGS = {**measure.FLAGS, "CUDA_VISIBLE_DEVICES": ""}
FOLDER = build.ROOT / "results"


def schedule():
    """One direct reference per size, followed by all paired controls in every round."""
    rng = random.Random(SEED)
    groups = sorted((n, f) for f, sizes in MODELS.items() for n in sizes)
    for i in range(-1, radial.ROUNDS+1):
        for n, family in groups if i % 2 else reversed(groups):
            if i == -1:
                yield i, family, n, "fixed", "direct"
            jobs = [(variant, job) for variant in build.VARIANTS for job in JOBS]
            if i > 0:
                rng.shuffle(jobs)
            for variant, job in jobs:
                yield i, family, n, variant, job


def validate_outputs(data):
    """Replay all timings, dispatch reports and numerical references, including new sizes."""
    for family, sizes in MODELS.items():
        model = data["models"][family]
        if model["family"] != family or set(model["payloads"]) != set(map(str, sizes)):
            raise ValueError("wrong model or sizes")
        published = Path("docs/verification/w04-ceiling") / family / "receipt.json"
        original = json.loads(published.read_bytes())["payloads"]
        for n, raw in model["payloads"].items():
            if n in original and raw != original[n]:
                raise ValueError(f"published reference mismatch for {family} at {n}")
        c.parallel.check_inputs(model, sizes, steps=dict.fromkeys(sizes, 128),
                                candidates=c.native, check=c.validate)


def environment():
    """Check placement and build identity without loading or querying an accelerator."""
    scope = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[1].lstrip("/")
    quota, period = map(int, (scope / "cpu.max").read_text().split())
    memory = int((scope / "memory.max").read_text())
    binaries = build.hashes()
    lock = measure.digest(build.HERE.parent / "Cargo.lock")
    if (quota != 9*period or memory != 8*2**30 or not set(c.CPUS) <= os.sched_getaffinity(0)
            or measure.output("git", "status", "--porcelain") or lock != c.LOCK
            or any(os.environ.get(k) != v for k, v in FLAGS.items())
            or binaries != json.loads((build.ROOT / "binaries.json").read_bytes())
            or binaries != json.loads((build.HERE / "binaries.json").read_bytes())):
        raise ValueError("unexpected checkout, scope, flags or binaries")
    return {"driver": measure.output("git", "rev-parse", "HEAD"), "fixed": build.FIXED,
            "adaptive": build.ADAPTIVE, "lock_sha256": lock, "binaries": binaries,
            "flags": FLAGS, "quota": [quota, period], "memory": memory,
            "rustc": measure.output("rustc", "-Vv"), "python": platform.python_version(),
            "cpu": next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                        if s.startswith("model name"))}


def persist(data, start):
    """Keep a complete last-round record on interruption and one line per sample."""
    data["elapsed_s"] = time.monotonic() - start
    partial = FOLDER / "receipt.partial"
    with partial.open("w") as out:
        header = {k: v for k, v in data.items() if k != "models"}
        out.write(json.dumps(header)[:-1] + ',\n"models": {\n')
        for index, (family, model) in enumerate(data["models"].items()):
            if index:
                out.write(",\n")
            out.write(json.dumps(family) + ": ")
            out.write(json.dumps({"family": family, "payloads": model["payloads"]})[:-1])
            out.write(',\n"runs": [\n')
            out.write(",\n".join(map(json.dumps, model["runs"])))
            out.write("\n]}")
        out.write("\n}}\n")
    partial.replace(FOLDER / "receipt.json")


def collect():
    start = time.monotonic()
    env = environment()
    data = {**env, "seed": SEED, "sizes": MODELS, "rounds": radial.ROUNDS, "steps": 128,
            "utc": datetime.now(timezone.utc).isoformat(), "telemetry": [],
            "models": {f: {"family": f, "payloads": {}, "runs": []} for f in MODELS}}
    FOLDER.mkdir(exist_ok=False)
    for family in MODELS:
        for variant in build.VARIANTS:
            (FOLDER / family / variant).mkdir(parents=True)
    try:
        for seq, (i, family, n, variant, job) in enumerate(schedule()):
            if not data["telemetry"] or data["telemetry"][-1]["round"] != i:
                if i == 0:
                    validate_outputs(data)
                persist(data, start)
                print(f"Round {i} at {data['elapsed_s']:.2f} s", flush=True)
                data["telemetry"].append({"round": i, "load_1m": os.getloadavg()[0],
                                          "elapsed_s": time.monotonic()-start})
            model = data["models"][family]
            binary = build.ROOT / variant / build.BINARIES[family]
            c.invoke(model, binary, FOLDER / family / variant, start + BUDGET, (i, n, job))
            model["runs"][-1].update(seq=seq, variant=variant)
        validate_outputs(data)
        if environment() != env:
            raise ValueError("collection environment changed")
        data["complete"] = True
    finally:
        persist(data, start)
    print(f"Verified {sum(len(m['runs']) for m in data['models'].values())} outputs"
          f" in {data['elapsed_s']:.2f} s")


if __name__ == "__main__":
    collect()
