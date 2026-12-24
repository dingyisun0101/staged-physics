# W04 · Serial CPU, pooled CPU and accelerator placement

The [four-worker report](../../docs/W04-PARALLEL-RESULTS.md) contains the results and [audit instructions](../../docs/W04-PARALLEL-RESULTS.md#replaying-the-evidence). The [measured revision](https://github.com/dingyisun0101/staged-physics/tree/9c55f721ba35caf2951b7ab81155abebf03943ae) fixes the protocol and executable sources before collection.

## Work and grant

Use the [radial](RADIAL-PERFORMANCE.md) and [persistent spring](NETWORK-PERFORMANCE.md) inputs and [CUDA graph drivers](GRAPH-PERFORMANCE.md). Run 128 steps per process with initial observations and synchronized observations every 16 steps. Use a locked release build, native CPU instructions, one code generation unit and disabled contraction. Run one bounded job at a time with nine CPU equivalents and 8 GiB RAM as ceilings. Each family has 1,800 seconds including calibration. Keep all receipts and stop on a build, resource, numerical, schedule, provider, projection or execution failure.

Pin single-thread native CPU and native CUDA or mixed drivers to logical CPU 2. Allow logical CPUs 2, 4, 6 and 8 on four different cores for either four-worker implementation and both planning policies. The pool has four workers and the caller waits. A selected serial or resident path under either policy uses its caller within the four-core mask. Device 0 is the only visible GPU. Keep pool creation and planning in setup. Include pool dispatch, joins, transfers, network selection and every repeated observation in recurring time. Record final readback and teardown separately. Exclude argument parsing and file writing.

The [native pool](src/workers.rs) independently schedules Rayon work over chunks of eight force rows using the [math incident traversal](https://github.com/dingyisun0101/staged-math/blob/65c82f357545bfbc6176f28c2eb0b0e8bcea3326/src/neighbors.rs). It stores checked totals in a reusable row table and adds them to the standalone force sum. Staged execution uses the same traversal, writing directly into disjoint force rows. The [radial](src/cpu.rs) and [network](network/cpu.rs) native CPU drivers use the standalone RK4 API. After the geometric pass, the network adds live springs in lifetime order. It updates membership and impulses at every endpoint.

## Fixed procedure

1. Calibrate separately at 8, 48, 128, 320 and 544 particles. At each size use the median of three excluded runs each of native indexed CPU, native four-worker CPU and native CUDA or mixed execution. Check bitwise agreement across runs, kinetic energy from final velocity and network activity before freezing. Reuse the [original transfer prices](profiles/network.json) and remove the charge for observed exchange from the mixed median. Convert to whole picoseconds per step with halves upward. Store work items ($n^2$), serial, pooled and resident costs in that order. Freeze and persist the table before checking any validation input.
2. Validate at 16, 60, 104, 176 and 336 particles. Run native direct CPU, native indexed CPU, native four-worker CPU, native CUDA or mixed, staged fixed four-worker CPU, staged `Required(Cpu)` with the two host choices, and staged `Automatic` with all three placement choices. Check all seven in round −1 and exclude a second complete round 0 as warm-up. Fresh processes must match the first native payload for their size. Require native network agreement on formations, retirements, surviving links, competition, membership updates and impulses. Verify the two host estimates, joint CPU and resident estimates where applicable and actual provider with an independent rational calculation.
3. Score exactly 19 paired rounds with alternating ascending and descending sizes, starting ascending. Shuffle the seven paths at each size using Python Random seeds 10410 and 10411 respectively. Each family runs 45 calibration, 35 preflight, 35 warm-up and 665 scored processes.
4. Compare the fixed pool with native workers, CPU choice with all three native CPU strategies and Automatic with all four native strategies. Pair recurring durations by round. For each of the eight comparisons per case take the 10th ordered ratio as the median and the 14th as the one-sided upper bound. Coverage is 96.82% individually under independent continuous sampling. All applicable bounds must be at most 1.10 before rounding. Retain all samples, with no extension or refitting.

## Reproduction

Use a clean checkout of the measured revision with NVRTC 12.4 and the locked dependencies cached. The [collector](parallel.py) requires fresh output directories.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/w04-parallel"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=0
python3 tools/limited_run.py --record "$CARGO_TARGET_DIR/build.json" -- cargo build --locked --offline --release --manifest-path verification/w04/Cargo.toml --bins
for family in radial network
do
    python3 tools/limited_run.py --record "$CARGO_TARGET_DIR/$family.json" -- python3 -B verification/w04/parallel.py "$family" "$CARGO_TARGET_DIR/$family"
done
```
