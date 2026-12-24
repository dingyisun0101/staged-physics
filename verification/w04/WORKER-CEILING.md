# W04 · Worker ceiling comparison

**Status** · Completed on the [frozen revision](https://github.com/dingyisun0101/staged-physics/tree/b0e88d27a7f4470b4ac65a5aa563157b10b545ee/verification/w04). The [results](../../docs/W04-WORKER-CEILING-RESULTS.md) include the eight unqualified comparisons at 16 particles and [offline replay](../../docs/W04-WORKER-CEILING-RESULTS.md#verification-and-replay). The [worker ceiling tests](https://github.com/dingyisun0101/staged-compute/blob/8c8c99534577ce9be3923e9b950b81ab81a58158/tests/worker_ceiling.rs) and [particle tests](../../tests/spring_network.rs) use synthetic costs. The [four-worker timing study](../../docs/W04-PARALLEL-RESULTS.md) predates this planner.

## Question and resources

Does preparation choose a competitive worker count or accelerator strategy for the complete recurring workload? Keep the [previous setup](PARALLEL.md) with one visible RTX 4090 and a ceiling of four CPU workers. Use logical CPUs 2, 4, 6 and 8 on separate cores for pooled work and the planning policies. Pin single-thread native drivers to CPU 2. Running two, three and four workers on the same set of cores avoids introducing simultaneous multithreading as a second variable.

Run radial motion and persistent springs sequentially. Limit each family to 1,800 seconds, nine CPU equivalents and 8 GiB RAM. Use 128 steps with an initial observation and another after each 16 steps. Include dispatch, joins, observations and boundary exchanges in recurring time. Record setup including pool creation, completion and total separately.

## Fixed procedure

1. Freeze the driver, dependency versions, build flags, resource record, seeds, outputs and checks before scoring. Use the same input laws and graph implementations as the [four-worker protocol](PARALLEL.md). Record the pool capacity, ranked CPU estimates, selected worker count and actual provider separately. A provider name alone cannot identify the worker count.
2. Calibrate at 8, 48, 128, 320 and 544 particles with three excluded rounds. Use one native indexed serial reference and native CUDA or native mixed execution. Measure each of two, three and four active workers in the shared four-worker pool. For these isolated measurements, use `Required(Cpu)` and synthetic rankings to select each count. Check the actual count before executing. This preserves grouping of adjacent regions when fewer workers than the pool capacity are active.
3. Use the median complete recurring time per path. Retain one common serial curve. Apply the earlier network exchange prices and rounding rules. Freeze the measured curves before validation. Check the exact projections, including the charge for worst-case mixed exchange once, with independent integer arithmetic.
4. Validate at 16, 60, 104, 176, 336 and 512 particles. The first five sizes repeat the earlier panel. The last one tests a larger case within calibration coverage. At each size run six native paths and five staged paths. Use native direct CPU, indexed CPU, standalone Rayon pools of two, three and four workers, and CUDA or mixed execution. Use the three individually selected shared-pool widths, `Required(Cpu)` and `Automatic` on the staged side. Only the last two choose freely from measured estimates.
5. Exclude a full preflight and warm-up, then score exactly 19 paired rounds. Alternate ascending and descending sizes. Shuffle paths at each size using seeds 10420 for radial motion and 10421 for the network. Require bitwise matching payloads, consistent connection activity, valid clocks and finite observations. Stop and preserve evidence on any numerical, scheduling, provider, estimate or resource discrepancy.
6. Compare each selected width against the matching standalone pool. Compare `Required(Cpu)` against all five native CPU paths and `Automatic` against all six native paths. These are 14 comparisons per case, 168 across both models. Use the 10th ordered ratio as the paired median and the 14th as the one-sided upper bound. Under independent continuous sampling this gives 96.82% coverage per comparison. Require every applicable bound to be at most 1.10 before rounding. Report all failures, outliers and the lowest native recurring median separately. No extension or refitting after seeing scores.

## Frozen collection

Run the [collector](ceiling.py) from a clean checkout of the measured revision. Use Python 3.13, Rust 1.100.1, CUDA device 0 and NVRTC 12.4. The collector checks the dependency lock and both executable identities against the frozen build. It writes separate fresh folders under the build root. Each model uses 75 excluded calibration processes, 66 preflight checks, 66 warm-ups and 1,254 scored processes. The ranked rows are pairs of worker count and picoseconds per step. Zero selected workers denotes a resident provider. The shared capacity comes from the validated largest granted count, and native pool capacity comes from Rayon.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/worker-panel"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=0
python3 tools/limited_run.py --record target/domains/ceiling-driver.json -- cargo build --locked --offline --release --manifest-path verification/w04/Cargo.toml --bins
for family in radial network
do
    python3 tools/limited_run.py --record "target/domains/panel-$family.json" -- python3 -B verification/w04/ceiling.py "$family" "$CARGO_TARGET_DIR/$family"
done
```
