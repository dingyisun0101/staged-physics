# W04 · Automatic placement at uncalibrated particle counts

The [recorded results](../../docs/W04-HOLDOUT-RESULTS.md) include every paired comparison and [offline replay instructions](../../docs/W04-HOLDOUT-RESULTS.md#replay).

## Question

Does the existing two-point projection select a path within 10% of each eligible native strategy during sustained work at new sizes? Use the [CUDA graph protocol](GRAPH-PERFORMANCE.md) with the archived [radial](../../docs/verification/w04-graphs/radial/freeze.json) and [network](../../docs/verification/w04-graphs/network/freeze.json) costs fitted at 64 and 512 particles. The [collector](holdout.py) pins both files by SHA-256 and checks the dependency lock. Keep those estimates fixed throughout both campaigns. No test times or event counts enter placement.

Use 48, 68, 84, 88, 128, 320 and 544 particles in each model. The endpoints probe extrapolation. Among complete quartets, the projections first favor CUDA at 68 for radial motion and mixed execution at 88 for the network. The shared set samples both sides of each switch and two larger interior sizes. Each process takes 128 RK4 steps with the existing initial conditions and step lengths. Observe initially and every 16 steps. Preserve the [radial](RADIAL-PERFORMANCE.md) and [spring network](NETWORK-PERFORMANCE.md) payload and residency contracts.

## Fixed procedure

1. Run each family separately, sequentially on logical CPU 2 and CUDA device 0. Allow 1,800 seconds per family including preflight and warm-up, under nine CPU equivalents and 8 GiB RAM. Use a clean checkout, locked release build, one code generation unit and disabled contraction.
2. In round −1 run native direct CPU, native indexed CPU, native CUDA (mixed for the network), required CPU, required CUDA (mixed for the network) and Automatic at each size. Require byte equality against the first native payload at that size and check the final kinetic energy from the velocity table. Require agreement on network formation, retirement, survival, competition and update counts, with all four events present. Exclude this round from inference.
3. In round 0 warm each native strategy and Automatic once per size. Exclude those times. In rounds 1 through 19 launch each of these four paths once per size in fresh processes. Alternate ascending and descending size order, starting ascending. Shuffle paths within each size with Python Random seeds 10406 for radial motion and 10407 for the network. Each family has 42 preflight, 28 warm-up and 532 scored executions.
4. Time setup through initial observation, recurring work through the eighth synchronized batch and completion through final readback and teardown. Include selection, transfers, synchronization and observations in recurring work whenever repeated. Exclude process startup and file writing. Record all three intervals and their sum. Check the provider, exact bytes and native network update counts throughout. Stop on inconsistent results, changes to the executable or checkout, or resource violations. Preserve partial receipts. Never extend scoring or discard slow samples.
5. For each size and each native path, divide Automatic recurring time by native recurring time in the same round. Use the 10th and 14th ordered ratios as median and one-sided upper bound. Under independent continuous sampling, coverage for the median is 96.82% per comparison. The bounds give no simultaneous guarantee. All three exact upper bounds must be at most 1.10 to qualify a size. Report the native path with the lowest recurring median separately as a descriptive check of the placement decision. This test covers two specific models and one resource allocation.

## Reproduction

Start at the physics root of the [measured revision](https://github.com/dingyisun0101/staged-physics/tree/29b17939567ab5da7891b41ca906d8a08ed931bf) with NVRTC 12.4 available and the locked dependencies cached. Use a new build directory for a repeat. The collector refuses existing run directories.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/w04-holdout"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=0
python3 tools/limited_run.py --record "$CARGO_TARGET_DIR/build.json" -- cargo build --locked --offline --release --manifest-path verification/w04/Cargo.toml --bins
for family in radial network
do
    python3 tools/limited_run.py --record "$CARGO_TARGET_DIR/$family.json" -- python3 -B verification/w04/holdout.py "$family" "$CARGO_TARGET_DIR/$family"
done
```
