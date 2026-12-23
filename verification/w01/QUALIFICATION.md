# W01 backend and planner qualification

Use the [native protocol](README.md) for initial states, observation cadence, fixed binary64 arithmetic, reduction tree and grants. Freeze the two sizes, h = 1/64, coupling 1, unit mass and unit tether. There are no random inputs. Require identical payloads, including all observed energies and both final fields. Test the staged CPU and actual GPU on small cases, uneven tiles, replay and failed updates first. Compare complete outputs against the archived independent solver digests before retaining timing samples. Any wrong provider, failed execution, invalid timing, incomplete data or numerical disagreement stops the comparison. Preserve partial results.

## Grants and comparisons

Each invocation starts with host data. Pin a single CPU or GPU caller to logical CPU 2. Pin the four-worker, combined and split cases to 0,2,4,6. The GPU is CUDA device 0. Use the bounded job wrapper, one job at a time. The GPU-only grant permits host orchestration and required output handling. The combined grant admits both devices.

| Staged request | Eligible native comparators |
| --- | --- |
| CPU, one thread | CPU, one thread |
| CPU, four-worker capacity | CPU, one thread and CPU, four workers |
| GPU | CUDA |
| Automatic, four-worker capacity and GPU | CPU, one thread and CPU, four workers and CUDA and mixed |

The mixed candidate gives a quarter of the sites to four CPU workers and the remainder to CUDA. This split approximates the relative sustained rates in the native record. For 64 RK4 steps, exchange halos of 128 sites per side, including both fields. The split is aligned to the 256-term tree. Count redundant halo work, transfers, reductions, dispatch, validation and synchronization in recurring time. This is a finite set of explicit strategies. Do not infer optimality over arbitrary partitions or hardware.

## Fixed plan

Use release builds with native CPU instructions and one code generation unit, no fast math. Report setup through initial energy, recurring wall time through all scheduled scalar readbacks, and completion through final host fields and teardown separately in ns. Only recurring time enters acceptance. Serialization and independent checking occur outside those timers.

Development checks use at most three diagnostic complete runs per case and implementation per revision. Exclude them from qualification. After freezing both executables, run one full warm-up and 19 complete fresh-process rounds per case. Each round is one randomized block containing all eight implementations exactly once. Use a deterministic shuffle with seed 20261223 and alternate the first case by round. Match each staged time with the corresponding native time in the same block. Retain all samples and report individual ratios without trimming. Stop after 19 rounds. Do not extend a run because of its results.

For independent rounds, estimate the population median paired time ratio. Sort the 19 ratios. Use the 14th smallest as a distribution-free one-sided upper bound. The binomial lower-tail coverage at probability 1/2 is 1 − 16664 / 524288, about 96.82%, conservatively above 95%. Test the bound with exact integer cross-products against 11/10, separately for every case and every eligible comparator. A failed or missing comparison keeps the corresponding gate open. These are per-comparison bounds. Thermal or background-load dependence can reduce coverage. Report medians and preserve order and raw values for audit. Requalification requires a documented change and a fresh fixed run.

## Reproduction

Use the Linux environment in the [native protocol](README.md). Start from the physics root with the required NVRTC libraries available on the library search path and the pinned dependencies cached. Keep the resource records and choose new output paths for a fresh run. The following [collector](qualify.py) records the actual provider, affinity, full output digest and all four timing columns for every warm-up and measured invocation.

```sh
export RUSTFLAGS=-Ctarget-cpu=native CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
python3 tools/limited_run.py --record target/build.json -- cargo build --release --locked --all-features --example spring_chain
python3 tools/limited_run.py --record target/reference.json -- cargo build --release --locked --manifest-path verification/w01/Cargo.toml --features cuda --target-dir target/step5/native
python3 tools/limited_run.py --record target/checks.json -- taskset -c 0,2,4,6 cargo test --release --locked --all-features --test chain -- --include-ignored --test-threads=1
python3 tools/limited_run.py --record target/paired-job.json -- python3 verification/w01/qualify.py target/step5/native/release/w01-native target/release/examples/spring_chain target/paired.json
```
