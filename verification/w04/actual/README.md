# W04 · Calibrate Automatic at the actual CPU pool capacity

The [dispatch comparison](../../../docs/W04-EXPLICIT-RESULTS.md) retained the current executor. This experiment measures how well the planner selects a worker count in an existing pool. The [original worker panel](../WORKER-CEILING.md) calibrated parallel paths in a four-thread pool and used an indexed native serial baseline. Here each pool capacity has its own complete staged measurements, including the serial caller. The model, adaptive regions, Rust library interfaces and planner stay unchanged.

## Measurements

Use [the radial](../src/staged.rs) and [persistent spring](../network/staged.rs) W04 workloads. Each invocation runs 128 RK4 steps with nine observations. Use recurring time including joins, observations and any network updates. Record setup including pool creation, completion and total time separately. Start a fresh process for each case. Fix affinity to logical CPUs 2, 4, 6 and 8 for all staged selections and native pools. As in the worker panel, pin the native serial controls to CPU 2. The grant limits the pool thread count. This study does not impose a separate affinity mask per worker count.

The [verification driver](../src/cost.rs) accepts `host2`, `host3` or `host4`. Each row contains the item count (particles squared), serial cost and the costs for every width from two to the named capacity. Each cost is in picoseconds per step. The driver grants real CPU profiles only and leaves device execution unavailable. Verify the largest ranked count against the declared grant, then independently check every estimate, selection, provider and size. Keep CUDA hidden. This cannot qualify combined CPU and accelerator selection.

1. For each model and each capacity measure the caller (`cpu`) and all eligible parallel widths (`shared2` through `shared4`) with `Required(Cpu)`. Use synthetic costs to force the desired width in the intended pool. Warm up once, then use seven complete rounds at 8, 12, 20, 24, 32, 36 and 104 particles. The upper endpoint brackets 60.
2. Take each median recurring duration in ns, multiply by 1,000 and divide by 128, rounding to nearest integer with ties up. Write and hash the six resulting profiles **before** the first validation process. Interpolate in squared particle count, round once and break ties toward fewer workers. The independent replay checks the Rust estimates.
3. Validate at 8, 12, **16**, 20, 24, **28**, 32, 36 and **60** particles. The three bold sizes are absent from this fit. The other six use fresh runs at calibration sizes. All sizes appeared in earlier studies. For each model and size run nine forced staged controls, `Automatic` for each capacity and five native controls (direct, indexed and standalone Rayon pools of two, three and four). Exclude a full preflight and warm-up. Keep all 19 subsequent paired rounds.
4. In the [collector](collect_actual.py) alternate group order and shuffle jobs within each group using Python 3.13 seed 10426. Limit the entire collection including calibration to 300 seconds with the existing nine CPU equivalent and 8 GiB outer limits. Expect 1,008 calibration and 6,426 validation processes. Stop on any mismatch in the [reference bytes](../../../docs/verification/w04-adaptive/corrected/receipt.json), native network counts, dispatch, resource or [binary identity](binaries.json). Retain all data. No refitting or extension after scoring.

## Scoring

Compare actual Automatic recurring time to each native CPU method eligible under the given ceiling. These 216 paired comparisons evaluate competitiveness. Separately compare Automatic with every eligible forced staged width in the same pool (162 comparisons) to assess selection. For both panels use the [worker panel rule](../radial.py). Take the 10th and 14th sorted ratios as median and one-sided upper bound. Require every applicable upper bound at most 1.10 before rounding. Under independent continuous sampling the individual upper bound has 96.82% coverage. Timing drift can correlate rounds. There is no simultaneous guarantee. Report holdouts separately and retain every miss. A missed upper bound does not prove a regression.

As a diagnostic, predict the width that would result from borrowing each parallel width's calibration from its own exact-sized pool, keeping the serial estimate from the actual grant. Report any changes and check the selected alternatives against the medians of the forced controls. This is an offline prediction. Only the actual-capacity profiles run through Automatic. These experimental profiles supply evidence for this build and host only.

## Reproduction

Use a clean checkout of the measurement revision, Rust 1.100.1, Python 3.13 and the cached locked dependencies. Build and test outside the collection window. Use a new target directory and the recorded build environment.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/w04-actual/cargo"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=""
python3 tools/limited_run.py --record target/domains/actual-build.json -- cargo build --locked --offline --release --manifest-path verification/w04/Cargo.toml --bins
(cd "$CARGO_TARGET_DIR/release" && sha256sum w04 network)
cp verification/w04/actual/binaries.json target/w04-actual/binaries.json
python3 tools/limited_run.py --record target/domains/actual-check.json -- python3 -B -m unittest discover -s verification/w04/actual
python3 tools/limited_run.py --record target/domains/actual-run.json -- timeout 300s python3 -B verification/w04/actual/collect_actual.py
```

The collector checks both running executable hashes against the manifest before and after the experiment.

## Replay

See the [measured results](../../../docs/W04-ACTUAL-RESULTS.md). Rebuild the tables with Python 3.13 from the physics root. Use `--raw` on the original measurement host to verify the binary identities, original receipt, frozen tables and 7,434 output files. The widths table is an exploratory comparison of each forced choice against every eligible native control. It does not refit or score a replacement policy.

```bash
set -e
for table in decisions ratios timing widths; do
    python3 -B verification/w04/actual/audit_actual.py --table "$table" | cmp - "docs/verification/w04-actual/$table.csv"
done
```
