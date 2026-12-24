"""W04 serial, four-worker and resident candidates with fixed independent sizes."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time

import holdout
import measure
import network
import profiles
import radial
from audit_network import check_energy, check_pairs

TRAIN = (8, 48, 128, 320, 544)
TEST = (16, 60, 104, 176, 336)
STEPS = dict.fromkeys((*TRAIN, *TEST), 128)
SEEDS = {"radial": 10410, "network": 10411}
LOCK = "fbf868f6503f2d4819125ec3d8ef490a02e8ea9b1b78df18a4bf8789be00e600"
CPUS = [2, 4, 6, 8]
HOST = ("direct", "indexed", "workers")
STAGED = ("pool", "cpu-auto", "automatic")


def native(family):
    return (*HOST, "hybrid" if family == "network" else "cuda")


def matches(family):
    return {"pool": ("workers",), "cpu-auto": HOST, "automatic": native(family)}


def affinity(job):
    return CPUS if job == "workers" or job in STAGED else [2]


def schedule(family):
    candidates = native(family)
    jobs = (*candidates, *STAGED)
    for i in (-4, -3, -2):
        for n in TRAIN:
            for job in candidates[1:]:
                yield i, n, job
    for i in (-1, 0):
        for n in TEST:
            for job in jobs:
                yield i, n, job
    yield from radial.schedule(strategies=jobs, seed=SEEDS[family], sizes=TEST)


def fit(data, *, pools=("workers",)):
    family = data["family"]
    device = native(family)[-1]
    prices = profiles.design(family)["transfer"]
    points = []
    for n in TRAIN:
        sample = [r for r in data["runs"] if r["n"] == n and r["round"] < -1]
        values = []
        for job in ("indexed", *pools, device):
            times = [r["ns"][1] for r in sample if r["job"] == job]
            if len(times) != 3:
                raise ValueError("missing calibration")
            ps = median(times)*1000
            if job == "hybrid":
                changes, impulses = sample[0]["updates"]
                ps -= network.charge(network.exchange(n, STEPS[n], changes, impulses), prices)
            if ps <= 0:
                raise ValueError("nonpositive calibration")
            values.append(profiles.nearest(Fraction(ps, STEPS[n])))
        points.append([n*n, *values])
    return {"points": points, "transfer": prices}


def projected(profile, n):
    """Independent integer-picosecond projections, including mixed traffic once."""
    points = profile["points"]
    for a, b in zip(points, points[1:]):
        if a[0] <= n*n <= b[0]:
            weight = Fraction(n*n-a[0], b[0]-a[0])
            costs = [profiles.nearest(x+(y-x)*weight) for x, y in zip(a[1:], b[1:], strict=True)]
            if profile["transfer"]:
                costs[-1] += network.charge(network.exchange(n, 1, 1, 1), profile["transfer"])
            return costs
    raise ValueError("missing size coverage")


def validate(data, row, key, digest):
    _, n, job = key
    family = data["family"]
    device = host = None
    if job in native(family):
        provider = "native-" + job
    elif job == "pool":
        provider = "rayon"
    else:
        serial, pooled, gpu = projected(data["profile"], n)
        host = [serial, pooled]
        provider = "rayon" if pooled < serial else "host"
        if job == "automatic":
            device = [min(host), gpu]
            if gpu < min(host):
                provider = network.MIXED if family == "network" else "cuda-particle-rk4"
    if (row["cpu_ps"] != host or row["device_ps"] != device or row["affinity"] != affinity(job)):
        raise ValueError(f"planner estimates or grant differ for {key}")
    radial.validate_sample(row, key, provider, digest)


def check_inputs(data, sizes, *, steps=STEPS, candidates=native, check=validate):
    """Recheck complete observations, event counters and native update traces."""
    family = data["family"]
    for n in sizes:
        raw = bytes.fromhex(data["payloads"][str(n)])
        check_energy(n, raw, radial=family == "radial")
        if family == "radial":
            digest = radial.check_payload(n, raw, sizes=steps)
        else:
            digest, issued, live = network.payload(n, raw, sizes=steps)
            rows = [r for r in data["runs"] if r["n"] == n and r["job"] in candidates(family)]
            events = rows[0]["events"]
            formed, retired, survived, contested, changes, impulses = events
            if (min(formed, retired, survived, contested) < 1 or (formed, formed-retired) != (issued, live)
                    or not 0 < impulses <= changes <= steps[n]
                    or any(r["updates"] != events[-2:] or (r["round"] < 0 and r["events"] != events)
                           for r in rows)):
                raise ValueError(f"network activity changed at {n}")
        for r in data["runs"]:
            if r["n"] == n:
                check(data, r, (r["round"], n, r["job"]), digest)


def analyze(data):
    family = data["family"]
    if (data["lock_sha256"] != LOCK or data["profile"] != fit(data) or data["seed"] != SEEDS[family]
            or data["steps"] != {str(n): v for n, v in STEPS.items()}):
        raise ValueError("campaign design changed")
    rounds = {n: [{} for _ in range(radial.ROUNDS)] for n in TEST}
    for row, key in zip(data["runs"], schedule(family), strict=True):
        if (row["round"], row["n"], row["job"]) != key:
            raise ValueError("incorrect run order")
        index, n, job = key
        if index > 0:
            rounds[n][index-1][job] = row["ns"]
    check_inputs(data, STEPS)
    jobs = (*native(family), *STAGED)
    result = {str(n): radial.compare(rows, strategies=jobs, matches=matches(family))
              for n, rows in rounds.items()}
    check_pairs({"runs": data["runs"], "results": result}, matches(family), sizes=TEST)
    return result


def invoke(data, binary, folder, deadline, key):
    index, n, job = key
    path = folder / f"{index}-{n}-{job}.bin"
    cpus = affinity(job)
    args = ["taskset", "-c", ",".join(map(str, cpus)), binary, job, str(n), path]
    profile = data.get("profile")
    if job in ("automatic", "cpu-auto"):
        args += ["joint", *(",".join(map(str, row)) for row in profile["points"])]
    else:
        args += ["0"]*4
    if data["family"] == "network":
        prices = profile["transfer"] if profile else [0]*3
        args += [*map(str, prices), "preflight" if index < 0 else "qualification"]
    output = subprocess.check_output(args, text=True, timeout=deadline-time.monotonic())
    first, *extra = output.splitlines()
    provider, *fields = first.split(maxsplit=5)
    row = {"round": index, "n": n, "job": job, "provider": provider, "affinity": cpus,
           "ns": list(map(int, fields[:4])), "sha256": measure.digest(path),
           "cpu_ps": None, "device_ps": None}
    data["runs"].append(row)
    for line in extra:
        tag = "cpu_ps" if line.startswith("cpu ") else "device_ps"
        if row[tag] is not None:
            raise ValueError("duplicate cost")
        row[tag] = json.loads(line.removeprefix("cpu "))
    if data["family"] == "network" and job in native("network"):
        events, _ = json.JSONDecoder().raw_decode(fields[-1])
        row["updates"] = events[-2:]
        if index < 0:
            row["events"] = events
    raw = path.read_bytes().hex()
    if raw != data["payloads"].setdefault(str(n), raw):
        raise ValueError(f"numerical discrepancy for {key}")
    validate(data, row, key, row["sha256"])


def collect(family, folder):
    start = time.monotonic()
    deadline = start + holdout.DEADLINE
    binary = network.BINARY if family == "network" else measure.BINARY
    data = measure.metadata(binary)
    if data["dirty"] or data["lock_sha256"] != LOCK or not set(CPUS) <= os.sched_getaffinity(0):
        raise ValueError("wrong grant, dependency lock or dirty build")
    folder.mkdir(parents=True, exist_ok=False)
    receipt = folder / "receipt.json"
    data.update(family=family, seed=SEEDS[family], steps={str(n): v for n, v in STEPS.items()},
                runs=[], payloads={}, telemetry=[])
    try:
        for key in schedule(family):
            index = key[0]
            if not data["telemetry"] or data["telemetry"][-1]["round"] != index:
                if index == -1:
                    check_inputs(data, TRAIN)
                    data["profile"] = fit(data)
                    measure.persist(receipt, data, start)
                if index == 0:
                    check_inputs(data, TEST)
                data["telemetry"].append({"round": index, **measure.telemetry()})
                print(f"{family} round {index} at {time.monotonic()-start:.2f} s", flush=True)
            invoke(data, binary, folder, deadline, key)
            measure.persist(receipt, data, start)
        data["telemetry"].append({"round": "end", **measure.telemetry()})
        data["results"] = analyze(data)
        if (measure.digest(binary) != data["binary_sha256"] or time.monotonic() > deadline
                or measure.output("git", "rev-parse", "HEAD") != data["revisions"]["staged-physics"]
                or measure.output("git", "status", "--porcelain")):
            raise ValueError("build changed or deadline exceeded")
        data["complete"] = True
    except Exception as error:
        data["failure"] = str(error)
        raise
    finally:
        measure.persist(receipt, data, start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=SEEDS)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    collect(args.family, args.folder)
