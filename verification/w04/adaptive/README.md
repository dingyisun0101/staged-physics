# W04 · Adaptive CPU force regions

## Question

Does reducing the region size when too few rows are available for the selected workers improve the original 16-particle workload without slowing uneven or larger fields? The [earlier diagnostic](../../../docs/W04-SMALL-RESULTS.md) found improvements with four workers and showed the cost of a two-worker limit inside a four-thread pool. Test the shared executor unchanged. No new calibration or automatic placement is part of this CPU experiment.

## Correction after the first collection

The [first version](https://github.com/dingyisun0101/staged-physics/tree/606481326968a74c23bfd2b82e28da7c65e76309/verification/w04/adaptive) changed the split above eight rows. It showed a [regression at 12 network particles](../../../docs/W04-ADAPTIVE-RESULTS.md). Keep the original eight-row size below sixteen in both engines. Rerun the same 22 cases once to check the correction under the same controls, including any effects of recompilation. Use the same 19 rounds and analyze this revision separately. Check the upper bound versus fixed staged at 12 against the same 10% threshold, and retain the original checks at every size. This check is on the sizes used to diagnose the issue and cannot establish performance on unseen inputs.

The first launch had incomplete resource accounting. Its scope took 79.475 seconds. A clean repeat of the first version took 78.03 seconds. Cap the correction at 120 seconds so the aggregate remains within 300 seconds. The driver, seed, inputs and scoring rule are unchanged. Reproduce the first build from its pinned revision and [hashes](initial-binaries.json).

## Matched implementations

Use the same W04 inputs, laws, RK4 equations, order of contributions and nine synchronized observations over 128 steps in both builds. Preserve both completed steps and physical time. Run each strategy in its own process. The [builder](build_adaptive.py) uses the [adaptive sources](https://github.com/dingyisun0101/staged-physics/tree/4e2ef8ce4b92cf81f29b284fa41c7ef54101e1ec) throughout, restoring only the staged radial kernel and the independent native worker implementation from the [fixed revision](https://github.com/dingyisun0101/staged-physics/tree/d838a17d2891effc3c56ffdd35b896a7b284f7c2) for the control. This keeps input handling identical for the new sizes. Pin the [four binary hashes](binaries.json) before timing.

The fixed implementation uses eight rows. The adaptive implementation keeps eight for fields with fewer than sixteen rows and fields exceeding sixteen rows per selected worker. Otherwise target one region per worker with a minimum of four rows, or two regions per worker when the share exceeds eight. Round up to whole rows and allow a short tail. The native driver computes its size independently during pool setup. The staged kernel obtains the selected width at execution. Account for each cost where it occurs.

## Collection

- Run both models at 8, 12, 16, 20, 24, 28, 32, 36, 60 and 104 particles. Include 17 and 37 for radial motion. Network slots require full quartets. Cover the original miss, partial regions, both sides of the sizing boundaries and two controls where all widths keep eight rows.
- In each case preflight the original direct CPU calculation on logical CPU 2. Compare each serialized output byte against it. Cross-check the previous published payload wherever sizes overlap. Verify finite fields, clocks, energy from the final velocities, network lifetimes and native event counts. Fail on any mismatch, changed provider, cost, capacity, selected width or resource violation.
- Compare independent Rayon pools of two, three and four threads with staged CPU plans selecting each corresponding width in a single four-thread grant. Force each selection with the [worker ceiling costs](../ceiling.py) and verify dispatch. Both variants use logical CPUs 2, 4, 6 and 8 on separate physical cores. Run sequentially with CUDA hidden. No accelerator queries or device work.
- Exclude a full preflight and one warm-up. For 19 scored rounds alternate ascending and descending size order and shuffle all twelve variant and strategy combinations within each model and size using Python 3.13 and seed 10423. This gives 22 direct references and 5,544 pooled processes. Preserve all observations, including outliers. Cap this corrective collection at 120 seconds including preflight and warm-up. Stop on expiry. No extension, refitting or post hoc exclusions.

## Analysis

Use the [original paired rule](../WORKER-CEILING.md) on recurring time. Report the tenth ordered ratio as the median and the fourteenth as the one-sided upper bound. The latter has 96.82% per-comparison coverage for independent continuous draws. Drift can correlate rounds. The bounds have no simultaneous guarantee. Use exact ratios before rounding. Report setup, completion and total time separately.

For each of 66 model, size and worker combinations, compare adaptive staged with fixed staged and with **both** matching native references. Also report fixed staged versus fixed native and adaptive native versus fixed native. The target is an upper bound of at most 1.10 against each native reference. Use the same 10% ceiling to flag regressions against fixed staged. At 16 particles, check whether the four-worker adaptive gain is reproducible with an upper bound below 1.00 versus fixed staged in both models. Report failures at every width. These controls cannot qualify Automatic, a device crossover or a recalibrated profile.

## Reproduction

Use a clean checkout on the measurement host, cached locked dependencies, Python 3.13 and Rust 1.100.1. Start with a fresh diagnostic directory. Run from the physics repository root.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/w04-guard/cargo"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=""
python3 tools/limited_run.py --record target/domains/guard-build.json -- python3 -B verification/w04/adaptive/build_adaptive.py
python3 tools/limited_run.py --record target/domains/guard-check.json -- python3 -B -m unittest discover -s verification/w04/adaptive
python3 tools/limited_run.py --record target/domains/guard-run.json -- timeout 120s python3 -B verification/w04/adaptive/collect_adaptive.py
```

## Offline replay

The [results](../../../docs/W04-ADAPTIVE-RESULTS.md) retain the original and corrected measurements separately. Use the default replay for the correction. Add `--original` for the first sizing rule or `--interrupted` to inspect the attempt with incomplete launcher accounting. The optional `--raw` checks every local output file, the original receipt and all four executables on the measurement host.

```bash
set -eo pipefail
python3 -B verification/w04/adaptive/audit_adaptive.py | diff -u docs/verification/w04-adaptive/corrected/comparisons.csv -
python3 -B verification/w04/adaptive/audit_adaptive.py --timing | diff -u docs/verification/w04-adaptive/corrected/timings.csv -
python3 -B verification/w04/adaptive/audit_adaptive.py --original | diff -u docs/verification/w04-adaptive/comparisons.csv -
python3 -B verification/w04/adaptive/audit_adaptive.py --original --timing | diff -u docs/verification/w04-adaptive/timings.csv -
```
