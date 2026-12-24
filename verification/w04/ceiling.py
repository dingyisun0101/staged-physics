"""W04 worker ceiling experiment. Run one model per verified resource scope."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from audit_network import check_pairs
import holdout
import measure
import network
import parallel
import radial

TRAIN, CPUS = parallel.TRAIN, parallel.CPUS
TEST = (16, 60, 104, 176, 336, 512)
STEPS = dict.fromkeys((*TRAIN, *TEST), 128)
SEEDS = {"radial": 10420, "network": 10421}
LOCK = "653cf07e12c624ecbbc0aaab70b730d5392bb312c69392c4ef8bf36144d0339c"
BINARIES = {
    "radial": "821c47456a09d9fd8a4c84afc795eacb5a1c832809e607f9c6103c18885f2f46",
    "network": "6f39da6057d01cd969e02f9f467e1670170ec169bfa8129f3fa2377bd90cf4f5",
}
NATIVE_POOLS = ("workers2", "workers3", "workers4")
SHARED = ("shared2", "shared3", "shared4")
HOST = ("direct", "indexed", *NATIVE_POOLS)
STAGED = (*SHARED, "cpu-auto", "automatic")


def native(family):
    return (*HOST, "hybrid" if family == "network" else "cuda")


def matches(family):
    fixed = {s: (w,) for s, w in zip(SHARED, NATIVE_POOLS, strict=True)}
    return {**fixed, "cpu-auto": HOST, "automatic": native(family)}


def affinity(job):
    return CPUS if job in NATIVE_POOLS or job in STAGED else [2]


def schedule(family):
    jobs = (*native(family), *STAGED)
    for i in (-4, -3, -2):
        for n in TRAIN:
            for job in ("indexed", *SHARED, native(family)[-1]):
                yield i, n, job
    for i in (-1, 0):
        for n in TEST:
            for job in jobs:
                yield i, n, job
    yield from radial.schedule(strategies=jobs, seed=SEEDS[family], sizes=TEST)


def profile_for(data, job):
    """Force one width with other costs high, keeping the pool at four workers."""
    if job not in SHARED:
        return data["profile"]
    costs = [10, 20, 30, 40, 50]
    costs[int(job[-1])-1] = 1
    return {"points": [[n*n, *costs] for n in TRAIN], "transfer": []}


def validate(data, row, key, digest):
    _, n, job = key
    family = data["family"]
    device = host = None
    ranked = []
    capacity = selected = 0
    if job in native(family):
        provider = "native-" + job
        if job in NATIVE_POOLS:
            provider = "native-workers"
            capacity = selected = int(job[-1])
        elif job in HOST:
            selected = 1
    else:
        costs = parallel.projected(profile_for(data, job), n)
        capacity = 4
        ranked = sorted([[k, v] for k, v in enumerate(costs[:-1], 1)],
                        key=lambda pair: (pair[1], pair[0]))
        selected, best = ranked[0]
        host = [costs[0], min(costs[1:-1])]
        provider = "host" if selected == 1 else "rayon"
        if job == "automatic":
            device = [best, costs[-1]]
            if costs[-1] < best:
                selected = 0
                provider = network.MIXED if family == "network" else "cuda-particle-rk4"
    if (row["cpu_ps"] != host or row["device_ps"] != device or row["affinity"] != affinity(job)
            or row["ranked"] != ranked or row["workers"] != selected or row["capacity"] != capacity):
        raise ValueError(f"planner estimates or grant differ for {key}")
    radial.validate_sample(row, key, provider, digest)


def check_inputs(data, sizes):
    parallel.check_inputs(data, sizes, steps=STEPS, candidates=native, check=validate)


def analyze(data):
    family = data["family"]
    if (data["lock_sha256"] != LOCK or data["binary_sha256"] != BINARIES[family]
            or data["profile"] != parallel.fit(data, pools=SHARED)
            or data["seed"] != SEEDS[family] or data["flags"] != measure.FLAGS
            or data["steps"] != {str(n): v for n, v in STEPS.items()}):
        raise ValueError("campaign design or calibration changed")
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
    args = ["taskset", "-c", ",".join(map(str, cpus)), binary, job, str(n), path, "inspect"]
    if job in STAGED:
        points = profile_for(data, job)["points"]
        args += ["ceiling", *(",".join(map(str, row)) for row in points)]
    else:
        args += ["0"]*4
    if data["family"] == "network":
        prices = data["profile"]["transfer"] if "profile" in data else [0]*3
        args += [*map(str, prices), "preflight" if index < 0 else "qualification"]
    output = subprocess.check_output(args, text=True, timeout=deadline-time.monotonic())
    first, dispatch, *extra = output.splitlines()
    provider, *fields = first.split(maxsplit=5)
    tag, capacity, selected, ranked = dispatch.split(maxsplit=3)
    if tag != "dispatch":
        raise ValueError("missing dispatch report")
    row = {"round": index, "n": n, "job": job, "provider": provider, "affinity": cpus,
           "capacity": int(capacity), "workers": int(selected), "ranked": json.loads(ranked),
           "ns": list(map(int, fields[:4])), "sha256": measure.digest(path),
           "cpu_ps": None, "device_ps": None}
    data["runs"].append(row)
    for line in extra:
        field = "cpu_ps" if line.startswith("cpu ") else "device_ps"
        if row[field] is not None:
            raise ValueError("duplicate cost")
        row[field] = json.loads(line.removeprefix("cpu "))
    if data["family"] == "network" and job in native("network"):
        events, _ = json.JSONDecoder().raw_decode(fields[-1])
        row["updates"] = events[-2:]
        if index < 0:
            row["events"] = events
        baseline = next((r for r in data["runs"] if r["n"] == n and "events" in r), None)
        if baseline and (baseline["updates"] != row["updates"]
                         or (index < 0 and baseline["events"] != events)):
            raise ValueError("native event counts differ")
    raw = path.read_bytes().hex()
    if raw != data["payloads"].setdefault(str(n), raw):
        raise ValueError(f"numerical discrepancy for {key}")
    validate(data, row, key, row["sha256"])


def collect(family, folder):
    start = time.monotonic()
    deadline = start + holdout.DEADLINE
    binary = network.BINARY if family == "network" else measure.BINARY
    data = measure.metadata(binary)
    if (data["dirty"] or data["lock_sha256"] != LOCK or not set(CPUS) <= os.sched_getaffinity(0)
            or data["binary_sha256"] != BINARIES[family]):
        raise ValueError("wrong grant, binary, dependency lock or dirty build")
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
                    data["profile"] = parallel.fit(data, pools=SHARED)
                    (folder / "frozen.json").write_text(json.dumps(data["profile"], indent=2)+"\n")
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
                or json.loads((folder / "frozen.json").read_text()) != data["profile"]
                or measure.output("git", "rev-parse", "HEAD") != data["revisions"]["staged-physics"]
                or measure.output("git", "status", "--porcelain")):
            raise ValueError("build or frozen profile changed or deadline exceeded")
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
