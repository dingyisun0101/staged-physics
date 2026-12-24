"""Collect and replay the fixed persistent spring comparison. Run from the physics root."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import struct
import subprocess
import time
from statistics import median

from freeze import fit
from measure import digest, metadata, persist, telemetry
from radial import RANK, ROUNDS, STEPS, compare, schedule

HERE = Path("verification/w04/network")
ARCHIVE = Path("docs/verification")
BINARY = Path(os.environ.get("CARGO_TARGET_DIR", "target/w04-network")) / "release/network"
SEED = 10405
JOBS = ("direct", "indexed", "hybrid", "cpu", "mixed", "automatic")
MATCHES = {"cpu": JOBS[:2], "mixed": ("hybrid",), "automatic": JOBS[:3]}
MIXED = "cuda-rk4-host-connections"
EVENTS = ("formations", "retirements", "surviving_link_steps", "contested_quartets",
          "changed_steps", "impulse_steps")


def jobs(scored):
    yield from ((0, n, job) for n in STEPS for job in JOBS)
    if scored:
        yield from schedule(strategies=JOBS, seed=SEED)


def payload(n, raw, *, sizes=STEPS):
    """Validate the exact little-endian layout including every lifetime snapshot."""
    steps, clock = struct.unpack_from("<Qd", raw)
    if (steps, clock) != (sizes[n], sizes[n]/32):
        raise ValueError("wrong step or time")
    slots = 3*n//4
    sample = struct.Struct(f"<d{slots+1}Q")
    offset = 16
    last = 0
    for i in range(steps//16+1):
        energy, *ids, issued = sample.unpack_from(raw, offset)
        offset += sample.size
        live = [v for v in ids if v]
        if not i and (energy != n*10 or issued != 0):
            raise ValueError("wrong initial conditions")
        if not isfinite(energy) or energy < 0 or issued < last or any(v > issued for v in live):
            raise ValueError("invalid energy or lifetime")
        if len(set(live)) != len(live) or any(
                ids[k] and (ids[k+1] or ids[k+2]) for k in range(0, slots, 3)):
            raise ValueError("duplicate lifetime or incident capacity exceeded")
        last = issued
    if not all(map(isfinite, struct.unpack(f"<{4*n}d", raw[offset:]))):
        raise ValueError("nonfinite position or velocity")
    return sha256(raw).hexdigest(), last, len(live)


def exchange(n, steps, changes, impulses):
    """Boundary-only traffic. Kinetic readbacks stay in the base rate."""
    rows = 4*(n+1+2*(3*n//4))
    return [(16*n+4)*steps + 4*impulses, rows*changes + 16*n*impulses, steps+changes]


def charge(volumes, prices):
    down, up, waits = volumes
    return down*prices[0] + up*prices[1] + waits*prices[2]*1000


def projections(n, costs):
    cpu, gpu, cf, gf, *prices = costs
    return [cpu*n*n+1000*cf, gpu*n*n+1000*gf+charge(exchange(n, 1, 1, 1), prices)]


def expected(job, n, costs):
    if job in JOBS[:3]:
        return "native-" + job
    if job == "automatic":
        cpu, mixed = projections(n, costs)
        return MIXED if mixed < cpu else "host"
    return "host" if job == "cpu" else MIXED


def validate(row, key, costs, fingerprint):
    _, n, job = key
    if (row["round"], row["n"], row["job"]) != key:
        raise ValueError(f"incomplete or reordered sample {key}")
    if row["sha256"] != fingerprint or row["provider"] != expected(job, n, costs):
        raise ValueError(f"wrong payload or provider {key}")
    ns = row["ns"]
    if len(ns) != 4 or any(type(t) is not int or t <= 0 for t in ns) or sum(ns[:3]) != ns[3]:
        raise ValueError(f"bad wall timers {key}")


def verify(data, scored):
    digests = {n: payload(n, bytes.fromhex(data["payloads"][str(n)])) for n in STEPS}
    for row, key in zip(data["runs"], jobs(scored), strict=True):
        validate(row, key, data["projection"], digests[key[1]][0])
    return digests


def analyze(data):
    verify(data, True)
    rounds = {str(n): [{} for _ in range(ROUNDS)] for n in STEPS}
    for row in data["runs"]:
        if row["round"]:
            rounds[str(row["n"])][row["round"]-1][row["job"]] = row["ns"]
    return {n: compare(rows, strategies=JOBS, matches=MATCHES) for n, rows in rounds.items()}


def preflight(data):
    if data["phase"] != "diagnostic" or not data.get("complete") or data["elapsed_s"] > 90:
        raise ValueError("need a completed diagnostic")
    digests = verify(data, False)
    by_size = {n: {r["job"]: r for r in data["runs"] if r["n"] == n} for n in STEPS}
    traffic, rates = {}, []
    for n, case in by_size.items():
        events = case["direct"]["events"]
        if any(case[j]["events"] != events for j in JOBS[:3]):
            raise ValueError("event count disagreement across native paths")
        formed, retired, survived, competed, changes, impulses = [events[k] for k in EVENTS]
        if min(formed, retired, survived, competed) < 1 or not (0 < impulses <= changes <= STEPS[n]):
            raise ValueError("missing competition, formation, survival or breakage")
        if (formed, formed-retired) != digests[n][1:]:
            raise ValueError("issue or retirement count differs from the final state")
        traffic[str(n)] = exchange(n, STEPS[n], changes, impulses)
        down, up, sync = case["hybrid"]["calibration_ns"]
        if min(down, up) <= sync or sync <= 0:
            raise ValueError("transfer calibration is unresolved")
        rates.append([Fraction(1000*(t-sync), 16*n) for t in (down, up)]+[sync])
    return digests, by_size, traffic, rates


def freeze(diagnostics):
    if len(diagnostics)!=3 or sum(d["elapsed_s"] for d in diagnostics)>270:
        raise ValueError("expected three bounded diagnostics")
    checked = [preflight(data) for data in diagnostics]
    data = diagnostics[0]
    digests, baseline, traffic, _ = checked[0]
    for other,(bits, cases, volumes, _) in zip(diagnostics, checked, strict=True):
        if (any(data[k]!=other[k] for k in ("binary_sha256", "lock_sha256", "payloads"))
                or bits!=digests or volumes!=traffic or any(
                    cases[n]["direct"]["events"]!=baseline[n]["direct"]["events"] for n in STEPS)):
            raise ValueError("diagnostics disagree")
    # Median independently per size, direction and policy. Weight both
    # sizes equally for the common rates, independent of their step counts.
    prices = [round(sum((median(check[3][i][j] for check in checked)
                         for i in range(len(STEPS))), Fraction())/len(STEPS)) for j in range(3)]
    times = {"cpu": {}, "mixed": {}}
    for n in STEPS:
        times["cpu"][n] = median(check[1][n]["cpu"]["ns"][1] for check in checked)
        mixed_ns = median(check[1][n]["mixed"]["ns"][1] for check in checked)
        # Remove the native trace's transfer estimate before fitting compute.
        # The planner adds its own conservative upper bound exactly once.
        times["mixed"][n] = mixed_ns - Fraction(charge(traffic[str(n)], prices), 1000)
        if times["mixed"][n] <= 0:
            raise ValueError("transfer estimate exceeds the measured duration")
    cpu, cf = fit(times["cpu"])
    mixed, mf = fit(times["mixed"])
    costs = [cpu, mixed, cf, mf, *prices]
    return {"binary_sha256": data["binary_sha256"], "lock_sha256": data["lock_sha256"],
            "projection": costs, "projected_ps": {str(n): projections(n, costs) for n in STEPS},
            "boundary_traffic": traffic, "per_step_bound": {str(n): exchange(n, 1, 1, 1) for n in STEPS},
            "payload_sha256": {str(n): digests[n][0] for n in STEPS},
            "steps": {str(n): steps for n, steps in STEPS.items()},
            "strategies": list(JOBS), "comparisons": {k: list(v) for k, v in MATCHES.items()},
            "rounds": ROUNDS, "rank": RANK, "seed": SEED}


def invoke(data, key, directory, deadline, *, sizes=STEPS):
    index, n, job = key
    path = directory / f"{index}-{n}-{job}.bin"
    args = ["taskset", "-c", "2", BINARY, job, str(n), path, *map(str, data["projection"]), data["phase"]]
    output = subprocess.check_output(args, text=True, timeout=deadline-time.monotonic())
    provider, *ns, counters = output.strip().split(maxsplit=5)
    events, calibration = json.JSONDecoder().raw_decode(counters)
    raw = path.read_bytes()
    row = {"round": index, "n": n, "job": job, "provider": provider,
           "ns": list(map(int, ns)), "sha256": sha256(raw).hexdigest()}
    data["runs"].append(row)
    if data["phase"] in ("preflight", "diagnostic") and job in JOBS[:3]:
        row["events"] = dict(zip(EVENTS, events, strict=True))
        if job == "hybrid" and data["phase"] == "diagnostic":
            row["calibration_ns"] = json.loads(counters[calibration:])
    if job in JOBS[:3]:
        row["updates"] = events[-2:]
    reference = data["payloads"].setdefault(str(n), raw.hex())
    if raw.hex() != reference:
        raise ValueError(f"bit mismatch {key}")
    validate(row, key, data["projection"], payload(n, raw, sizes=sizes)[0])
    return row


def load(path):
    return json.loads(path.read_text())


def collect(phase, directory, diagnostic, design):
    start = time.monotonic()
    scored = phase == "qualification"
    deadline = start + (1530 if scored else 90)
    directory.mkdir(parents=True, exist_ok=False)
    receipt = directory / "receipt.json"
    data = metadata(BINARY)
    data.update(phase=phase, projection=[100000, 10, 0, 0, 1, 1, 1],
                runs=[], payloads={}, telemetry=[])
    if scored:
        frozen = load(design)
        if frozen != freeze(load(diagnostic)):
            raise ValueError("unexpected preflight or schedule")
        if data["dirty"] or any(data[k] != frozen[k] for k in ("binary_sha256", "lock_sha256")):
            raise ValueError("checkout or executable differs from frozen build")
        data["projection"] = frozen["projection"]
    persist(receipt, data, start)
    try:
        for key in jobs(scored):
            index, n, job = key
            if not data["telemetry"] or index != data["telemetry"][-1]["round"]:
                data["telemetry"].append({"round": index, **telemetry()})
                print(f"round {index} at {time.monotonic()-start:.2f} s", flush=True)
            row = invoke(data, key, directory, deadline)
            if scored:
                if row["sha256"] != frozen["payload_sha256"][str(n)]:
                    raise ValueError("payload differs from the diagnostic")
                if "updates" in row and exchange(n, STEPS[n], *row["updates"]) != frozen["boundary_traffic"][str(n)]:
                    raise ValueError("mismatched change counts")
            else:
                print(n, job, row["provider"], row["ns"], row.get("events", ""), flush=True)
            persist(receipt, data, start)
        if scored:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("diagnostic", "qualification", "freeze"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--diagnostic", type=Path, default=HERE/"diagnostics.json")
    parser.add_argument("--design", type=Path, default=HERE/"freeze.json")
    args = parser.parse_args()
    if args.phase == "freeze":
        result = freeze(load(args.diagnostic))
        with args.destination.open("x") as file:
            print(json.dumps(result, indent=2), file=file)
    else:
        collect(args.phase, args.destination, args.diagnostic, args.design)


if __name__ == "__main__":
    main()
