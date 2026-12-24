# W04 · CPU diagnostic at 16 particles

The [worker ceiling study](../../../docs/W04-WORKER-CEILING-RESULTS.md) missed eight comparisons at this size. This separate experiment asks how much recurring time changes with pool capacity, force partition size and network work. It leaves the scored panel and its fitted profiles frozen. There is no new qualification criterion.

## Controls

Use the original two models, 128 steps, eight batches and the initial and eight subsequent synchronized observations. Compare only within each model. Each new process uses the same four physical cores (logical CPUs 2, 4, 6 and 8), with one job at a time. Disable CUDA visibility. Reuse the original driver dependencies with no device selection, accelerator query or calibration. The [snapshot builder](build.py) extracts [the measured source](https://github.com/dingyisun0101/staged-physics/tree/036392e64b6ad9a52a0eef6f2e719e5290bbc35d) under the build directory. It changes only the controls and probes below. The [executable hashes](binaries.json) pin these seven local builds.

- For each model, run native pools of two, three and four threads. Run staged plans selecting two, three or four workers in the same four-thread grant, plus two and three with the ceiling lowered to the selected width. Use the original synthetic CPU costs to force each selection. Inspect the candidate list, selected width and provider. The two narrower grants filter out costs above their ceiling. No policy is fitted or ranked using the diagnostic timings.
- In both engines use eight rows per force region as the baseline. Compare four and sixteen rows against eight under each grant. The four-row case creates four regions. Under the shared ceiling, limits of two and three both group these into two folds. At eight rows all three shared limits have two regions. At sixteen rows the staged kernel runs one region directly inside the outer batch and the native iterator has only one chunk. All cases retain row ownership and partner order.
- Separately [instrument](probe.rs) the eight-row network in both engines. Measure wall time on the calling thread for state and live connection ordering (128), geometric force including joined work (512), live spring force (512), and the boundary including selection and impulse application (128). Native includes its row transfer in the geometric span. Staged includes the second state check and reconstruction of live rows in the boundary span. The unmeasured remainder includes RK4, state copies, publication, observations, outer scheduling and probe overhead. Compare each instrumented total against its uninstrumented counterpart.

## Collection and analysis

Allow one CPU collection up to 300 seconds, including preflight and warm-up. Run all 56 cases once for preflight and once for warm-up, then 41 paired rounds with all cases shuffled in each round by Python's random generator seeded with 10422. Retain all 2,408 records and raw files. Check every serialized output byte against the published 16-particle reference for its model. Check full native event counts in preflight and native update and impulse counts thereafter. Staged reports IDs and the lifetime counter through the observations. Its six unused event fields stay zero. Stop on a mismatch or expiry. No adaptive stopping, exclusions or extensions.

Within a round subtract recurring time B from A and separately compute 100 × (A/B − 1). Report medians across rounds. Primary comparisons are shared minus exact at fixed width, exact minus native at matched width, shared versus native two and matched four, and each partition change at fixed job. Inspect the network spans and residuals in the same pairs. Report descriptive intervals from the 14th and 28th sorted paired differences. For independent continuous draws their individual median coverage is 1 − 2 × Pr(Binomial(41, 0.5) ≤ 13). Timing drift may correlate rounds. These intervals carry no simultaneous guarantee. Report setup and completion separately.

## Reproduction

Use the original host and cached locked dependencies from a clean checkout with Python 3.13 and Rust 1.100.1. Start with a fresh diagnostic directory. An executable identity mismatch stops collection. Run from the physics repository root.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/w04-small/cargo"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=""
python3 tools/limited_run.py --record target/domains/small-rebuild.json -- python3 -B verification/w04/small/build.py
python3 tools/limited_run.py --record target/domains/small-check.json -- python3 -B -m unittest discover -s verification/w04/small
python3 tools/limited_run.py --record target/domains/small-run.json -- timeout 300s python3 -B verification/w04/small/run.py
```

## Offline replay

The [results](../../../docs/W04-SMALL-RESULTS.md) and [complete tables](../../../docs/verification/w04-small/tables.md) cover the frozen collection. Verify the archive from the repository root. Add `--raw` to the replay on the measurement host to check all local executables, the original receipt and every numerical file.

```bash
python3 -B verification/w04/small/audit_small.py | diff -u docs/verification/w04-small/tables.md -
```
