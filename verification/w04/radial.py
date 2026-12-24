"""Fixed W04 schedule, output contract and paired inference. No GPU needed for replay."""
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from random import Random
from statistics import median
import struct

STEPS = {64: 512, 512: 128}
JOBS = ("direct", "indexed", "cuda", "cpu", "gpu", "automatic")
MATCHES = {"cpu": JOBS[:2], "gpu": ("cuda",), "automatic": JOBS[:3]}
ROUNDS, RANK, SEED = 19, 14, 10404


def schedule(*, strategies=JOBS, seed=SEED, sizes=STEPS):
    rng = Random(seed)
    for index in range(1, ROUNDS + 1):
        for n in sizes if index % 2 else reversed(sizes):
            jobs = list(strategies)
            rng.shuffle(jobs)
            for job in jobs:
                yield index, n, job


def provider(job, n, projection):
    if job in JOBS[:3]:
        return "native-" + job
    if job == "automatic":
        cpu, gpu, cpu_fixed, gpu_fixed = projection
        job = "gpu" if gpu*n*n + gpu_fixed*1000 < cpu*n*n + cpu_fixed*1000 else "cpu"
    return "host" if job == "cpu" else "cuda-particle-rk4"


def check_payload(n, payload, *, sizes=STEPS):
    steps = sizes[n]
    done, clock, initial, *values = struct.unpack(f"<Q{2+steps//16+4*n}d", payload)
    energy = sum((2+i%3)*((i%7-3)**2 + (i%5-2)**2) for i in range(n)) / 256
    if (done, clock, initial) != (steps, steps/64, energy) or not all(map(isfinite, values)):
        raise ValueError("wrong clock, initial kinetic energy or nonfinite payload")
    return sha256(payload).hexdigest()


def validate(row, key, projection, digest):
    validate_sample(row, key, provider(key[2], key[1], projection), digest)


def validate_sample(row, key, expected, digest):
    if (row["round"], row["n"], row["job"]) != key:
        raise ValueError("incorrect schedule")
    if row["provider"] != expected or row["sha256"] != digest:
        raise ValueError(f"provider or payload mismatch for {key}")
    times = row["ns"]
    if (len(times) != 4 or any(type(t) is not int or t <= 0 for t in times)
            or sum(times[:3]) != times[3]):
        raise ValueError(f"invalid timings for {key}")


def compare(rounds, *, strategies=JOBS, matches=MATCHES):
    if len(rounds) != ROUNDS or any(set(row) != set(strategies) for row in rounds):
        raise ValueError("incomplete paired rounds")
    medians = {job: [median(r[job][k] for r in rounds) for k in range(4)] for job in strategies}
    ratios = {}
    for job, references in matches.items():
        for reference in references:
            paired = sorted(Fraction(r[job][1], r[reference][1]) for r in rounds)
            upper = paired[RANK-1]
            ratios[f"{job}/{reference}"] = {
                "median": str(median(paired)), "upper": str(upper), "pass": upper <= Fraction(11, 10)}
    return {"median_ns": medians, "recurring_ratios": ratios}


def analyze(data):
    results = {n: [{} for _ in range(ROUNDS)] for n in STEPS}
    digests = {n: check_payload(n, bytes.fromhex(data["payloads"][str(n)])) for n in STEPS}
    warmups = [(0, n, job) for n in STEPS for job in JOBS]
    for row, key in zip(data["runs"], [*warmups, *schedule()], strict=True):
        index, n, job = key
        validate(row, key, data["projection"], digests[n])
        if index:
            results[n][index-1][job] = row["ns"]
    return {str(n): compare(rounds) for n, rounds in results.items()}
