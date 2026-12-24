"""Replay worker selection and all W04 paired bounds offline."""
import argparse
from fractions import Fraction
from pathlib import Path
from statistics import median

from audit import ARCHIVE, read, check_resources
from audit_network import check_files
import ceiling as c
import holdout
import measure
import network
import radial

ROOT = ARCHIVE / "w04-ceiling"
REVISIONS = {"staged-compute": "8c8c99534577ce9be3923e9b950b81ab81a58158",
             "staged-math": "4ebcf8abeec0cd601b5ce8f8b25952c04c9c6faf",
             "staged-physics": "b0e88d27a7f4470b4ac65a5aa563157b10b545ee"}
LABELS = {"direct": "Direct", "indexed": "Indexed", "cuda": "CUDA", "hybrid": "Mixed",
          "cpu-auto": "Required CPU", "automatic": "Automatic",
          **{job: "Native " + job[-1] for job in c.NATIVE_POOLS},
          **{job: "Shared " + job[-1] for job in c.SHARED}}


def verify(family, data, limits, frozen):
    """Validate resources, recompute calibration, and match the earlier numerical records."""
    check_resources(data, limits)
    if (data["family"] != family or data["dirty"] or data.get("failure")
            or not data.get("complete") or data["revisions"] != REVISIONS
            or not set(c.CPUS) <= set(limits["allowed_cpus"]) or data["profile"] != frozen
            or not 0 < data["elapsed_s"] <= holdout.DEADLINE):
        raise ValueError("invalid resource grant, build or frozen costs")
    if [r["round"] for r in data["telemetry"]] != [*range(-4, radial.ROUNDS+1), "end"]:
        raise ValueError("incomplete telemetry")
    if c.analyze(data) != data["results"]:
        raise ValueError("incorrect summary or paired decision")
    prior = read(ARCHIVE / "w04-parallel" / family / "receipt.json")["payloads"]
    graphs = read(ARCHIVE / "w04-graphs" / family / "qualification.json")["payloads"]
    if data["payloads"] != {**prior, "512": graphs["512"]}:
        raise ValueError("payload changed from the previous native reference")


def audit(family, raw=None):
    folder = ROOT / family
    data = read(folder / "receipt.json")
    verify(family, data, read(folder / "limits.json"), read(folder / "frozen.json"))
    if raw is not None:
        check_files(raw / family, data)
        binary = "network" if family == "network" else "w04"
        if measure.digest(raw / "release" / binary) != c.BINARIES[family]:
            raise ValueError("wrong executable")
        for path in ("receipt.json", "frozen.json"):
            if (folder / path).read_bytes() != (raw / family / path).read_bytes():
                raise ValueError("archive differs from raw records")
    return data


def placed(row):
    if row["provider"] == network.MIXED:
        return "Mixed"
    if row["provider"] == "cuda-particle-rk4":
        return "CUDA"
    return "Indexed" if row["workers"] == 1 else f"Pool {row['workers']}"


def samples(data, n):
    """Return sample sequences in paired round order, excluding all setup rounds."""
    jobs = (*c.native(data["family"]), *c.STAGED)
    rows = [r for r in data["runs"] if r["n"] == n and r["round"] > 0]
    return {j: [r for r in rows if r["job"] == j] for j in jobs}


def over(series, key):
    """Round numbers and exact paired durations outside the 10 percent threshold."""
    job, ref = key.split("/")
    for x, y in zip(series[job], series[ref], strict=True):
        a, b = x["ns"][1], y["ns"][1]
        if 10*a > 11*b:
            yield x["round"], a, b


def outliers(data):
    for n in c.TEST:
        series = samples(data, n)
        for key in data["results"][str(n)]["recurring_ratios"]:
            for i, a, b in over(series, key):
                yield f"{data['family']},{n},{key},{i},{a},{b},{a/b:.6f}"


def sections(data):
    """Rebuild the report from raw receipts with one row per original comparison."""
    family = data["family"]
    summaries, estimates, timings, comparisons = [], [], [], []
    for n in c.TEST:
        series = samples(data, n)
        case = data["results"][str(n)]
        times = case["median_ns"]
        ratios = case["recurring_ratios"]
        best = min(c.native(family), key=lambda j: times[j][1])
        cpu = placed(series["cpu-auto"][0])
        auto = placed(series["automatic"][0])
        bounds = []
        for job in c.STAGED:
            upper = max(Fraction(r["upper"]) for k, r in ratios.items() if k.split("/")[0] == job)
            bounds.append(f"{float(upper-1)*100:+.2f}%")
        passed = sum(r["pass"] for r in ratios.values())
        summaries.append(f"| {n} | {cpu} | {auto} | {LABELS[best]} | {times[best][1]/1e6:,.3f} | "
                         f"{times['automatic'][1]/1e6:,.3f} | {' | '.join(bounds)} | {passed}/14 |")
        costs = c.parallel.projected(data["profile"], n)
        estimates.append(f"| {n} | " + " | ".join(f"{t*128/1e9:,.3f}" for t in costs) + " |")
        for job, (a, b, d, total) in times.items():
            durations = [row["ns"][1] for row in series[job]]
            drift = 100*(median(durations[-5:])/median(durations[:5])-1)
            label = LABELS[job]
            if job in ("cpu-auto", "automatic"):
                label += " → " + placed(series[job][0])
            timings.append(f"| {n} | {label} | {a/1e6:,.4f} | {b/1e6:,.3f} | {d/1e6:,.4f} | "
                           f"{total/1e6:,.3f} | {drift:+.2f}% |")
        for key, row in ratios.items():
            job, ref = key.split("/")
            md, upper = (float(Fraction(row[k])) for k in ("median", "upper"))
            verdict = "Pass" if row["pass"] else "**Unqualified**"
            count = len(list(over(series, key)))
            comparisons.append(f"| {n} | {LABELS[job]} | {LABELS[ref]} | {md:.5f} | "
                               f"{upper:.5f} | {count} | {verdict} |")
    return tuple("\n".join(rows) for rows in (summaries, estimates, timings, comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="optional original target directory")
    parser.add_argument("--outliers", action="store_true", help="print individual ratios over 1.10")
    args = parser.parse_args()
    if args.outliers:
        print("family,particles,comparison,round,staged_ns,native_ns,ratio")
    for model in c.SEEDS:
        record = audit(model, args.raw)
        if args.outliers:
            print(*outliers(record), sep="\n")
        else:
            print(f"{model} · {record['elapsed_s']:.3f} seconds")
            print(*sections(record), sep="\n\n")
