"""W04 Automatic placement at new sizes using the original graph cost fits unchanged."""
import argparse
from pathlib import Path
import time

import measure
import network
import radial
from audit import ARCHIVE, read
from audit_network import check_energy, check_pairs

SIZES = dict.fromkeys((48, 68, 84, 88, 128, 320, 544), 128)
SEEDS = {"radial": 10406, "network": 10407}
DEADLINE = 1800
FITS = {
    "radial": "50a4f40ef4ace17a2eb30d9ab1b678d7ecdfd61350698ff5b7e34105e787ffe2",
    "network": "f5de73aa9509a89cd2fce44d077507345f5fe7ebec97fe9c1b0fb382c6babd99",
}


def design(family):
    """Read a pinned fit. No timing gathered by this program enters the projection."""
    path = ARCHIVE / "w04-graphs" / family / "freeze.json"
    if measure.digest(path) != FITS[family]:
        raise ValueError("the original calibration has changed")
    frozen = read(path)
    if any(str(n) in frozen["steps"] for n in SIZES):
        raise ValueError("calibration and test sizes overlap")
    return frozen


def protocol(family):
    return {"radial": radial, "network": network}[family]


def strategies(family):
    return (*protocol(family).JOBS[:3], "automatic")


def schedule(family, *, sizes=SIZES, seed=None):
    """Round -1 checks all six paths. Round zero warms the four scored paths."""
    for index, jobs in [(-1, protocol(family).JOBS), (0, strategies(family))]:
        yield from ((index, n, job) for n in sizes for job in jobs)
    seed = SEEDS[family] if seed is None else seed
    yield from radial.schedule(strategies=strategies(family), seed=seed, sizes=sizes)


def check_linear(data, row, key, digest):
    protocol(data["family"]).validate(row, key, data["projection"], digest)


def preflight(data, sizes=SIZES, check=check_linear):
    """Require identical results and meaningful network activity before scoring."""
    family = data["family"]
    checks = [row for row in data["runs"] if row["round"] == -1]
    keys = ((-1, n, job) for n in sizes for job in protocol(family).JOBS)
    digests, updates, events = {}, {}, {}
    for n in sizes:
        raw = bytes.fromhex(data["payloads"][str(n)])
        check_energy(n, raw, radial=family == "radial")
        if family == "radial":
            digests[n] = radial.check_payload(n, raw, sizes=sizes)
            continue
        digests[n], issued, live = network.payload(n, raw, sizes=sizes)
        counts = [r["events"] for r in checks if r["n"] == n and r["job"] in network.JOBS[:3]]
        if len(counts) != 3 or not counts[0] == counts[1] == counts[2]:
            raise ValueError("native event counts disagree")
        formed, retired, survived, contested, changes, impulses = (
            counts[0][name] for name in network.EVENTS)
        if ((issued, live) != (formed, formed-retired)
                or min(formed, retired, survived, contested) < 1
                or not 0 < impulses <= changes <= sizes[n]):
            raise ValueError(f"incomplete network activity at {n}")
        updates[n] = [changes, impulses]
        events[str(n)] = counts[0]
    for row, key in zip(checks, keys, strict=True):
        check(data, row, key, digests[key[1]])
    return digests, updates, events


def validate(data, row, key, digests, updates, check):
    """Validate the timer, provider and exact reference including changed steps."""
    _, n, job = key
    family = data["family"]
    check(data, row, key, digests[n])
    if family == "network" and job in network.JOBS[:3] and row["updates"] != updates[n]:
        raise ValueError("membership or impulse traffic changed")


def analyze(data):
    """Reconstruct every pair from its round, independently of process order."""
    family = data["family"]
    fit = design(family)
    if (data["projection"] != fit["projection"] or data["fit_sha256"] != FITS[family]
            or data["lock_sha256"] != fit["lock_sha256"] or data["seed"] != SEEDS[family]
            or data["steps"] != {str(n): steps for n, steps in SIZES.items()}):
        raise ValueError("holdout design changed")
    return score(data, SIZES, SEEDS[family], check_linear)


def score(data, sizes, seed, check):
    family = data["family"]
    digests, updates, _ = preflight(data, sizes, check)
    rounds = {n: [{} for _ in range(radial.ROUNDS)] for n in sizes}
    for row, key in zip(data["runs"], schedule(family, sizes=sizes, seed=seed), strict=True):
        validate(data, row, key, digests, updates, check)
        index, n, job = key
        if index > 0:
            rounds[n][index-1][job] = row["ns"]
    jobs = strategies(family)
    matches = {"automatic": jobs[:3]}
    result = {str(n): radial.compare(rows, strategies=jobs, matches=matches)
              for n, rows in rounds.items()}
    check_pairs({"results": result, "runs": data["runs"]}, matches, sizes=sizes)
    return result


def collect(family, folder):
    """One time-limited sequential campaign. Persist failures and never append samples."""
    start = time.monotonic()
    binary = network.BINARY if family == "network" else measure.BINARY
    fit = design(family)
    data = measure.metadata(binary)
    if data["dirty"] or data["lock_sha256"] != fit["lock_sha256"]:
        raise ValueError("need clean checkout and the calibrated dependencies")
    data.update(family=family, seed=SEEDS[family], fit_sha256=FITS[family],
                steps={str(n): steps for n, steps in SIZES.items()},
                projection=fit["projection"], phase="preflight", runs=[], payloads={}, telemetry=[])
    run(folder, data, start, SIZES, invoke_linear, check_linear, analyze)


def invoke_linear(data, key, folder, deadline):
    index, n, job = key
    if data["family"] == "network":
        return network.invoke(data, key, folder, deadline, sizes=SIZES)
    path = folder / f"{index}-{n}-{job}.bin"
    row, raw = measure.invoke(key, path, data["projection"], deadline, sizes=SIZES)
    data["runs"].append(row)
    if raw.hex() != data["payloads"].setdefault(str(n), raw.hex()):
        raise ValueError(f"bit mismatch for {key}")
    return row


def run(folder, data, start, sizes, invoke, check, analyze):
    family = data["family"]
    binary = network.BINARY if family == "network" else measure.BINARY
    deadline = start + DEADLINE
    folder.mkdir(parents=True, exist_ok=False)
    receipt = folder / "receipt.json"
    measure.persist(receipt, data, start)
    try:
        for key in schedule(family, sizes=sizes, seed=data["seed"]):
            index = key[0]
            if index == 0 and data["phase"] == "preflight":
                digests, updates, _ = preflight(data, sizes, check)
                data["phase"] = "qualification"
            if not data["telemetry"] or index != data["telemetry"][-1]["round"]:
                data["telemetry"].append({"round": index, **measure.telemetry()})
                print(f"{family} round {index} at {time.monotonic()-start:.2f} s", flush=True)
            row = invoke(data, key, folder, deadline)
            if index >= 0:
                validate(data, row, key, digests, updates, check)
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
