"""Replay the closed W04 CPU calibration and selection panel without executing any model."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys

import collect_actual as run
from collect_actual import cpu

ARCHIVE = Path("docs/verification/w04-actual")
DRIVER = "efe4ffa0678bb866cb34cccb13d1f0cedaa6efa4"
RECEIPT = "d5c3c2ac1b608dfb91af28846d3357f70df4cc6cb86a7fc153e381d16ab19249"
LIMITS = "e04edbb0db0b86cb38602b1a1902d0f04ce6710d3fb41c6be2b9d3ccef969474"


def check(data, limits, profiles, raw=False):
    if (not data["complete"] or data["driver"] != DRIVER or data["base"] != run.BASE
            or not 0 < data["elapsed_s"] <= cpu.BUDGET or data["rounds"] != run.ROUNDS
            or data["train"] != list(run.TRAIN) or data["test"] != list(run.TEST)
            or data["seed"] != run.SEED or data["flags"] != cpu.FLAGS
            or data["lock_sha256"] != cpu.ceiling.LOCK or data["cpus"] != cpu.CPUS
            or data["binaries"] != json.loads((run.HERE / "binaries.json").read_bytes())
            or data["profiles"] != profiles or profiles != run.fit(data["runs"])):
        raise ValueError("incomplete or changed panel, grant, build or fit")
    quota, period = data["quota"]
    if (quota != 9*period or limits["verified"]["cpu.max"] != data["quota"]
            or data["memory"] != 8*2**30 or limits["verified"]["memory.max"] != data["memory"]
            or limits["exit_code"] != 0 or int(limits["usage"]["memory.peak"]) > data["memory"]
            or not set(cpu.CPUS) <= set(limits["allowed_cpus"])):
        raise ValueError("unexpected resource limits")
    last = 0
    for i, row in zip(range(run.CALIBRATION.start-1, run.ROUNDS+1), data["telemetry"], strict=True):
        if row["round"] != i or not last < row["elapsed_s"] < data["elapsed_s"]:
            raise ValueError("invalid round telemetry")
        last = row["elapsed_s"]
    if raw and (run.binaries() != data["binaries"]
                or cpu.digest(run.FOLDER / "receipt.json") != RECEIPT
                or cpu.digest(run.FOLDER / "profiles.json") != data["profile_sha256"]
                or set(run.FOLDER.glob("*.bin")) != {cpu.raw_path(k, run.DESIGN) for k in run.schedule()}):
        raise ValueError("local binaries or evidence changed")
    refs = cpu.references(run.SIZES)
    cases = {(f, n, v, j): [] for f in run.BINS for n in run.TEST for v, j in run.cases(False)}
    for key, row in zip(run.schedule(), data["runs"], strict=True):
        run.validate(row, key, refs, profiles)
        if raw and cpu.raw_path(key, run.DESIGN).read_bytes() != refs[0][key[1], key[2]]:
            raise ValueError(f"changed raw bytes for {key}")
        if key[0] > 0:
            cases[key[1:]].append(row)
    return cases


def replay(raw=False):
    receipt, limits, frozen = (ARCHIVE / name for name in ("receipt.json", "limits.json", "profiles.json"))
    if cpu.digest(receipt) != RECEIPT or cpu.digest(limits) != LIMITS:
        raise ValueError("changed archive")
    data = json.loads(receipt.read_bytes())
    if cpu.digest(frozen) != data["profile_sha256"]:
        raise ValueError("changed frozen profiles")
    profiles = json.loads(frozen.read_bytes())
    return profiles, check(data, json.loads(limits.read_bytes()), profiles, raw)


def borrowed(profiles, n, cap):
    """Offline comparison using exact pools for parallel columns and the actual serial column."""
    def projected(width):
        return run.parallel.projected({"points": profiles[f"host{width}"], "transfer": []}, n)

    costs = [projected(cap)[0], *[projected(w)[w-1] for w in range(2, cap+1)]]
    return min(range(1, cap+1), key=lambda w: costs[w-1])


def compare(cases, f, n, cap):
    variant = f"host{cap}"
    native = cpu.ceiling.HOST[:cap+1]
    staged = run.WIDTHS[:cap]
    controls = {**{job: cases[f, n, "native", job] for job in native},
                **{job: cases[f, n, variant, job] for job in (*staged, "automatic")}}
    rounds = [{j: rows[i]["ns"] for j, rows in controls.items()} for i in range(run.ROUNDS)]
    result = cpu.radial.compare(rounds, strategies=controls, matches={"automatic": (*native, *staged)})
    return native, staged, result["median_ns"], result["recurring_ratios"]


def timing(out, cases):
    out.writerow(["model", "n", "grant", "job", "workers", "setup_ns", "recurring_ns",
                  "end_ns", "total_ns", "recurring_min_ns", "recurring_max_ns"])
    for k, rows in cases.items():
        cols = list(zip(*(r["ns"] for r in rows), strict=True))
        out.writerow([*k, rows[0]["workers"], *map(median, cols), min(cols[1]), max(cols[1])])


def summarize(out, cases, profiles, ratios):
    if ratios:
        out.writerow(["model", "n", "capacity", "holdout", "selected", "control", "reference",
                      "median_ratio", "upper_ratio", "median_pct", "upper_pct", "pass"])
    else:
        out.writerow(["model", "n", "capacity", "holdout", "selected", "borrowed", "best_staged",
                      "best_native", "automatic_ns", "selected_forced_ns", "borrowed_forced_ns",
                      "best_staged_ns", "best_native_ns", "pass_staged", "pass_native"])
    for f in run.BINS:
        for n in run.TEST:
            for cap in run.CAPS:
                selected = cases[f, n, f"host{cap}", "automatic"][0]["workers"]
                key = [f, n, cap, n not in run.TRAIN, selected]
                native, staged, times, pairs = compare(cases, f, n, cap)
                if ratios:
                    for job in (*native, *staged):
                        pair = pairs["automatic/"+job]
                        pct = [f"{float(100*(Fraction(pair[k])-1)):.5f}" for k in ("median", "upper")]
                        out.writerow([*key, "native" if job in native else "staged", job,
                                      pair["median"], pair["upper"], *pct, pair["pass"]])
                else:
                    def recurring(job):
                        return times[job][1]

                    def passed(jobs):
                        return all(pairs["automatic/"+j]["pass"] for j in jobs)

                    alt = borrowed(profiles[f], n, cap)
                    host = min(staged, key=recurring)
                    fastest = min(native, key=recurring)
                    out.writerow([*key, alt, staged.index(host)+1, fastest, recurring("automatic"),
                                  recurring(staged[selected-1]), recurring(staged[alt-1]),
                                  recurring(host), recurring(fastest), passed(staged), passed(native)])


def widths(out, cases):
    """Post-run diagnostic only. Reuse the native controls for each forced staged choice."""
    out.writerow(["model", "n", "capacity", "workers", "selected", "projected_ps",
                  "median_ns", "worst_median_pct", "limiting_reference", "worst_upper_pct", "pass"])
    for f in run.BINS:
        for n in run.TEST:
            for cap in run.CAPS:
                variant = f"host{cap}"
                decision = cases[f, n, variant, "automatic"][0]
                estimates = dict(decision["ranked"])
                native = cpu.ceiling.HOST[:cap+1]
                for width, job in enumerate(run.WIDTHS[:cap], 1):
                    rows = cases[f, n, variant, job]
                    rounds = [{job: row["ns"], **{j: cases[f, n, "native", j][i]["ns"] for j in native}}
                              for i, row in enumerate(rows)]
                    result = cpu.radial.compare(rounds, strategies=(job, *native), matches={job: native})
                    pairs = result["recurring_ratios"]
                    worst = max(Fraction(p["median"]) for p in pairs.values())
                    upper, ref = max((Fraction(pairs[f"{job}/{j}"]["upper"]), j) for j in native)
                    out.writerow([f, n, cap, width, width == decision["workers"], estimates[width],
                                  result["median_ns"][job][1], f"{float(100*(worst-1)):.5f}", ref,
                                  f"{float(100*(upper-1)):.5f}", upper <= Fraction(11, 10)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="store_true", help="verify local binaries and all raw outputs")
    parser.add_argument("--table", choices=("timing", "decisions", "ratios", "widths"), default="decisions")
    args = parser.parse_args()
    profiles, cases = replay(args.raw)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.table == "timing":
        timing(writer, cases)
    elif args.table == "widths":
        widths(writer, cases)
    else:
        summarize(writer, cases, profiles, args.table == "ratios")
