# Running W02

W02 exercises standalone velocity updates and complete spring-chain steps. The [frozen design](QUALIFICATION.md) gives the input formulas, eligibility rules, physical parameters, comparison tolerances and timing decision. The [results](../../docs/W02-RESULTS.md) apply to the recorded revisions and machine.

## Build and run

Use the physics repository root on Linux with the pinned dependencies, Rust and Cargo, Python 3, taskset, a user systemd session, CUDA device 0, nvidia-smi and CUDA 12.4 NVRTC with its builtins on the library path. The fixed affinities require CPUs 0, 2, 4 and 6. Follow the project resource limit. Run only one bounded job at a time. Start with a clean worktree at the receipt's source commit. Fetch the locked dependencies before using offline mode on a new host.

```sh
export RUSTFLAGS=-Ctarget-cpu=native CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
manifest=verification/w02/Cargo.toml
out=target/w02
python3 tools/limited_run.py --record target/domains/w02-fetch.json -- \
  cargo fetch --locked --manifest-path "$manifest"
python3 tools/limited_run.py --record target/domains/w02-build.json -- \
  cargo build --release --locked --offline --manifest-path "$manifest" --target-dir "$out/build"
cp "$out/build/release/w02" "$out/native"
python3 tools/limited_run.py --record target/domains/w02-build-staged.json -- \
  cargo build --release --locked --offline --manifest-path "$manifest" --target-dir "$out/build" --features staged
cp "$out/build/release/w02" "$out/staged"
python3 tools/limited_run.py --record target/domains/w02-qualification.json -- \
  python3 -B verification/w02/measure.py "$out/receipt.json"
```

Use a fresh receipt path. The collector stops for invalid outputs and preserves progress. A completed run exits unsuccessfully if any performance bound exceeds 1.10. Use `--diagnose` only for an unscored development check. Allow a full run to finish even if some samples look slow. All warm-ups and reference invocations remain in the receipt.

The default build uses Rust, Rayon and cudarc. The `staged` build uses the pinned three-library stack. Both share the initial state, observation schedule, timer boundaries and output format. Each executable accepts a mode, case name, site count and a fresh payload path. The native binary supports `oracle`, `cpu1`, `cpu4`, `cuda` and `mixed`. The staged binary supports `cpu1`, `cpu4`, `cuda` and `automatic`. The automatic plan receives fixed projection inputs. It must compete with every eligible native strategy.

## Check archived evidence

From the checkout that includes the [verifier](../../tools/check_w02.py), run the following without a GPU or Rust build.

```sh
python3 tools/check_w02.py
python3 tools/check_w02.py --require-pass
python3 tools/test_check_w02.py
```

Use `--tables` to regenerate the two detailed results tables. The first invocation checks receipt integrity and prints missed bounds. The second additionally fails on any unmet performance gate. The third compares the archived tables with a fresh rendering and checks twelve deliberately corrupted records in memory. Supply another completed JSON path as a positional argument to audit a reproduction with the same lockfile and protocol.

The preflight stores the maximum absolute error divided by one plus the absolute reference value. Each digest covers the two little-endian u64 clocks, followed by little-endian binary64 energies, positions and velocities. Inactive clocks are zero. Isolated cases omit energies and positions. Scheduled chain energies include the initial observation. The verifier checks stored errors, digest agreement, assignments, execution order, timer identities, medians, exact fractions and verdicts. Reproducing the underlying values requires rerunning the binaries. The archive stores digests in place of full field dumps.
