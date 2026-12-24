"""Calibrate the existing CPU executor by pool capacity, then measure Automatic independently."""
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dispatch"))
import collect_dispatch as cpu
import parallel
from profiles import nearest

BASE = "9f1ac5e2d0fdf53f3db87d0824517b969d763be4"
ROOT = Path("target/w04-actual")
FOLDER = ROOT / "results"
TRAIN = (8, 12, 20, 24, 32, 36, 104)
TEST = (8, 12, 16, 20, 24, 28, 32, 36, 60)
SIZES = sorted(set(TRAIN) | set(TEST))
CAPS = (2, 3, 4)
WIDTHS = ("cpu", *cpu.ceiling.SHARED)
SEED = 10426
CALIBRATION = range(-8, -1)
ROUNDS = cpu.radial.ROUNDS
BINS = cpu.BINS


def binaries():
    return {b: cpu.digest(ROOT / "cargo/release" / b) for b in BINS.values()}


def cases(training):
    """The serial staged caller also receives the actual grant and measurements."""
    jobs = [(f"host{cap}", job) for cap in CAPS for job in WIDTHS[:cap]]
    if not training:
        jobs.extend((f"host{cap}", "automatic") for cap in CAPS)
        jobs.extend(("native", job) for job in cpu.ceiling.HOST)
    return jobs


DESIGN = cpu.Design(ROOT, HERE, BASE, binaries, SEED, cases)


def schedule():
    """Separate excluded calibration warm-up and seven fit rounds from all validation."""
    rng = random.Random(SEED)
    for index in range(CALIBRATION.start-1, ROUNDS+1):
        training = index < -1
        groups = [(n, family) for n in (TRAIN if training else TEST) for family in BINS]
        for n, family in groups if index % 2 else reversed(groups):
            jobs = cases(training)
            rng.shuffle(jobs)
            for variant, job in jobs:
                yield index, family, n, variant, job


def fit(rows):
    """Use measured per-step medians only within the exact model and capacity."""
    sample = {}
    for row in rows:
        if row["round"] in CALIBRATION:
            key = row["family"], row["variant"], row["n"], row["job"]
            group = sample.setdefault(key, {})
            if row["round"] in group:
                raise ValueError("duplicate calibration")
            group[row["round"]] = row["ns"][1]
    profiles = {f: {} for f in BINS}
    for family in BINS:
        for cap in CAPS:
            variant = f"host{cap}"
            points = []
            for n in TRAIN:
                point = [n*n]
                for job in WIDTHS[:cap]:
                    times = sample.pop((family, variant, n, job), {})
                    if set(times) != set(CALIBRATION):
                        raise ValueError("missing calibration")
                    point.append(nearest(Fraction(1000 * median(times.values()), 128)))
                points.append(point)
            profiles[family][variant] = points
    if sample:
        raise ValueError("unexpected calibration")
    return profiles


def points_for(family, variant, job, profiles):
    if job == "automatic":
        return profiles[family][variant]
    # Force the requested width without shrinking the pool or changing the shape of the table.
    costs = [1 if j == job else 10*k for k, j in enumerate(WIDTHS[:int(variant[-1])], 1)]
    return [[n*n, *costs] for n in TRAIN]


def affinity(job):
    return [2] if job in ("direct", "indexed") else cpu.CPUS


def validate(row, key, refs, profiles):
    index, family, n, variant, job = key
    if variant == "native":
        capacity = int(job[-1]) if job in cpu.ceiling.NATIVE_POOLS else 0
        selected = max(1, capacity)
        provider = "native-workers" if capacity else "native-"+job
        ranked, costs = [], None
    else:
        capacity = int(variant[-1])
        if job == "automatic":
            points = profiles[family][variant]
            values = parallel.projected({"points": points, "transfer": []}, n)
            ranked = sorted(map(list, enumerate(values, 1)), key=lambda pair: (pair[1], pair[0]))
            costs = [values[0], min(values[1:])]
        else:
            width = WIDTHS.index(job)+1
            ranked = [[width, 1], *[[w, 10*w] for w in range(1, capacity+1) if w != width]]
            costs = [1, 20] if width == 1 else [10, 1]
        selected = ranked[0][0]
        provider = "host" if selected == 1 else "rayon"
    expected = None
    if family == "network":
        expected = [0]*6
        if variant == "native":
            events = refs[1][n]
            expected = events if index < 0 else [0]*4 + events[-2:]
    if (row["family"] != family or row["variant"] != variant or row["capacity"] != capacity
            or row["workers"] != selected or row["ranked"] != ranked or row["cpu_ps"] != costs
            or row["affinity"] != affinity(job) or row["events"] != expected):
        raise ValueError(f"incorrect grant, costs, decision or counters for {key}")
    cpu.radial.validate_sample(row, (index, n, job), provider, sha256(refs[0][family, n]).hexdigest())


def invoke(key, deadline, refs, profiles):
    _, family, _, variant, job = key
    args = ["0"]*4
    if variant != "native":
        points = points_for(family, variant, job, profiles)
        args = [variant, *(",".join(map(str, point)) for point in points)]
    cpus = affinity(job)
    binary = ROOT / "cargo/release" / BINS[family]
    row = cpu.execute(key, deadline, refs, binary, cpu.raw_path(key, DESIGN), args, cpus)
    return {**row, "affinity": cpus}


def collect():
    start = time.monotonic()
    refs = cpu.references(SIZES)
    data = {"utc": datetime.now(timezone.utc).isoformat(), **cpu.environment(DESIGN),
            "seed": SEED, "rounds": ROUNDS, "train": list(TRAIN), "test": list(TEST),
            "runs": [], "telemetry": [], "profiles": {}}
    FOLDER.mkdir(exist_ok=False)
    receipt = FOLDER / "receipt.json"
    frozen = FOLDER / "profiles.json"
    try:
        for key in schedule():
            if not data["telemetry"] or data["telemetry"][-1]["round"] != key[0]:
                if key[0] == -1:
                    data["profiles"] = fit(data["runs"])
                    frozen.write_text(json.dumps(data["profiles"], indent=2)+"\n")
                    data["profile_sha256"] = cpu.digest(frozen)
                cpu.persist(receipt, data, start)
                data["telemetry"].append({"round": key[0], "load_1m": os.getloadavg()[0],
                                          "elapsed_s": time.monotonic()-start})
                print(f"Round {key[0]} at {data['elapsed_s']:.2f} s", flush=True)
            row = invoke(key, start + cpu.BUDGET, refs, data["profiles"])
            data["runs"].append(row)
            validate(row, key, refs, data["profiles"])
        if (any(data[k] != v for k, v in cpu.environment(DESIGN).items())
                or cpu.digest(frozen) != data["profile_sha256"]
                or json.loads(frozen.read_bytes()) != data["profiles"] or fit(data["runs"]) != data["profiles"]
                or time.monotonic() >= start + cpu.BUDGET):
            raise ValueError("changed grant, profile, deadline or environment")
        data["complete"] = True
    finally:
        cpu.persist(receipt, data, start)
    print(f"{len(data['runs'])} outputs checked in {data['elapsed_s']:.2f} s")


if __name__ == "__main__":
    collect()
