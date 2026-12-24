# W04 · Validation of multi-point cost profiles

The [results and offline replay](../../docs/W04-PROFILE-RESULTS.md) include all 60 paired comparisons and the separate setup and completion times.

## Calibration

Use the [previous seven-size comparison](../../docs/W04-HOLDOUT-RESULTS.md) solely for training. Keep that campaign and its conclusion intact. The [profile builder](profiles.py) verifies the archived receipts and their hashes and reconstructs the two committed tables for [radial motion](profiles/radial.json) and [persistent springs](profiles/network.json). Each point contains the provider's work items ($n^2$), indexed CPU picoseconds per step and resident picoseconds per step. Divide each native median recurring duration by 128 steps and round to whole picoseconds with halves upward.

For the network, first deduct the cost of the observed traffic at the original transfer rates from the native mixed median. This includes a download and wait every step and the actual changed and impulse steps. At preparation the planner adds the declared worst-case traffic exactly once. Keep the original prices fixed at 2,357 ps per downloaded byte, 2,201 ps per uploaded byte and 185 ns per synchronization. No model needs a device trial during preparation.

The [compute planner](https://github.com/dingyisun0101/staged-compute/blob/274eccffbcd0ebd500a2a8b11142d29f0ff930bc/src/profile.rs) interpolates in the declared item count. The [Rust harness](src/cost.rs) receives the entire table and prints the prepared plan's costs after timing. Python independently interpolates using rational arithmetic and checks both the reported picoseconds and selected provider. Validate the exact end points and intermediate original knots separately. No checks on training data contribute to the validation statistics.

## Fixed validation protocol

Test **56, 76, 92, 96, 100, 108, 112, 120, 192 and 352 particles** for each family. These sizes are disjoint from both the 64 and 512 particle calibration and all seven previous comparison sizes. They include six sizes in the earlier 88 to 128 particle interval where the fastest provider changed. The remaining sizes check smaller inputs and two larger interpolation intervals. Check only interpolation. No extrapolation or refitting is permitted.

Use the [previous procedure](HOLDOUT.md) with 128 steps, observations every 16 steps, the same input rules and the same three native strategies. Run in fresh processes on logical CPU 2 and CUDA device 0 with a ceiling of nine CPU equivalents and 8 GiB of host memory. Run the two families sequentially with a limit of 1,800 seconds each. Stop and preserve the partial receipt on a wrong provider, cost, numerical payload, update count, changed binary or checkout, failed run or resource violation.

1. Check all six paths at each size in round −1. Require identical payloads and complete network activity before scoring. Exclude this round and a full round 0 warm-up of the four scored paths per size.
2. Run 19 paired rounds of Automatic and native direct CPU, native indexed CPU and native CUDA or mixed execution. Alternate ascending and descending size order, starting ascending. Shuffle the four paths at each size with Python Random seeds 10408 and 10409 for radial motion and the network respectively. Per family this gives 60 preflight, 40 warm-up and 760 scored processes.
3. Report setup including profile construction and interpolation, recurring time including synchronized observations and transfers, completion and total separately. Exclude command-line parsing and serialization. Require all three one-sided upper bounds on the paired median recurring ratio to be at most 1.10 at each size. Use the 10th and 14th ordered ratios for the median and upper bound. Under independent continuous sampling this gives 96.82% one-sided coverage per comparison. Retain every sample and do not extend the campaign. Report agreement with the fastest native median separately.

## Reproduction

Start from a clean checkout of the [measured physics revision](https://github.com/dingyisun0101/staged-physics/tree/aab10d46e41c1145231cc6d468b1bae486c9f9f2) with NVRTC 12.4 and cached locked dependencies. Use a new target directory. Each collector rejects existing output directories and checks the frozen costs and training environment before running.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/w04-profile"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=0
python3 tools/limited_run.py --record "$CARGO_TARGET_DIR/build.json" -- cargo build --locked --offline --release --manifest-path verification/w04/Cargo.toml --bins
for family in radial network
do
    python3 tools/limited_run.py --record "$CARGO_TARGET_DIR/$family.json" -- python3 -B verification/w04/profiles.py "$family" "$CARGO_TARGET_DIR/$family"
done
```
