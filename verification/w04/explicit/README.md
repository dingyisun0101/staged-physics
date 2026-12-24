# W04 · Explicit dispatch inside one CPU pool

The [dispatch study](../../../docs/W04-DISPATCH-RESULTS.md) found incomplete overlap in narrower plans. Test whether changing the scheduling of the same groups improves the time to run 128 RK4 steps. Leave production code, pool capacity, public interfaces, costs, callback boundaries, arithmetic order, observation points and the retry contract unchanged.

## Implementations

The [builder](build_explicit.py) extracts [physics](https://github.com/dingyisun0101/staged-physics/tree/989a4c12d3e73d31d6afcecf8351174ba15b1045) and [compute](https://github.com/dingyisun0101/staged-compute/tree/8c8c99534577ce9be3923e9b950b81ab81a58158) under `target/w04-explicit`. It substitutes the same local compute path for every build, retains the math revision, and checks each substitution. The staged drivers use the [same grant controls](../small/build.py). Only a multi-region pass with fewer selected workers than pool threads takes the new path.

- **Current** uses the pinned parallel iterator and folds. The [original layout](../dispatch/README.md) applies to all builds.
- **Join** splits the [indexed producer](explicit.rs) at group boundaries. A [binary tree of joins](join.rs) exposes one leaf per group to Rayon. Threads can steal work. The first logical error wins after both branches join. The dispatcher adds no heap table.
- **Targeted** assigns consecutive producer groups to [distinct worker indices](targeted.rs) starting at the caller, wrapping around the pool. Each slot transfers one disjoint producer through a mutex released before callbacks begin. A broadcast visits and joins every thread. Only selected owners run callbacks. The earliest failing group supplies the error. Slot allocation, synchronization and broadcast allocation recur on every pass. This tests a safe public Rayon mechanism. It does not isolate individual scheduling costs.

Both candidates use the same ceiling division as current. Fewer groups than workers may suffice. Neither candidate cancels higher groups on a lower failure. Writes stay private until the existing join and publication checks succeed. Before building any measurement executable, run release tests for [concurrent callers, tails and failure order](checks.rs), [targeted ownership](assignment.rs), the compute library, partitions and worker ceilings, then Clippy with warnings denied.

## Frozen comparison

Use the [shared collector](../dispatch/collect_dispatch.py) with the [explicit case list](collect_explicit.py) and [twelve executable hashes](binaries.json). Use four allowed logical CPUs (2, 4, 6, 8), no device execution, one process at a time, and the pre-existing CPU and memory limits. At 16, 28 and 60 particles for both radial motion and persistent springs, pair the following 20 invocations per group.

- Current, join and targeted select two, three or four workers inside the four-thread pool. The four-worker controls retain the full-width code path.
- Current also uses exact staged pools of two and three and independent native pools of two, three and four. At 28 and 60 particles exact staged can split regions more freely. The shared-to-exact comparison includes that effect.
- Each implementation traces the two narrower selections separately. Use the [same interval probe](../dispatch/probe.rs) for all 512 force passes. Report full concurrency as a fraction of the first-start to last-end span. This wall-clock measure can include preemption. Use plain times for decisions.

Alternate group order, shuffle cases within scored groups with Python 3.13 seed 10425 and keep all pairs. Allow 300 seconds for one preflight, one warm-up and 41 scored rounds, 5,160 processes total. Reject any disagreement with the [corrected bytes](../../../docs/verification/w04-adaptive/corrected/receipt.json), native counts, expected plan, ranks, capacities, clocks or trace invariants. Stop on mismatch or timeout.

Score recurring time separately from setup and completion. Within each round compute the ratio of recurring times and their difference, then sort each series independently. Report ranks 21, 14 and 28 as median and descriptive interval. For independent continuous sampling this interval has 97.25% individual median coverage. Rounds may correlate. There is no simultaneous coverage guarantee.

For a candidate to merit broader testing, require the 28th paired ratio to be below 1 for **both** narrower 60-particle network cases versus current and at most 1.10 for **all 18** plain shared comparisons versus current, including full-width controls. Check with exact ratios. Report the same 10% bound versus matching native for context. This is a screening rule for this experiment only. No production adoption, recalibration or suite qualification follows from this screen alone.

## Reproduction

Use clean sibling repositories with the pinned objects, cached locked dependencies, Rust 1.100.1 and Python 3.13. From the physics root use a fresh target on the measurement host. Compile and test outside the collection budget.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/w04-explicit/cargo"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=""
python3 tools/limited_run.py --record target/domains/explicit-build.json -- python3 -B verification/w04/explicit/build_explicit.py
python3 tools/limited_run.py --record target/domains/explicit-check.json -- python3 -B -m unittest discover -s verification/w04/explicit
python3 tools/limited_run.py --record target/domains/explicit-run.json -- timeout 300s python3 -B verification/w04/explicit/collect_explicit.py
```

## Replay

From the physics root, regenerate the [archived comparisons](../../../docs/W04-EXPLICIT-RESULTS.md) with Python 3.13. Add `--raw` on the original host to verify the local receipt, every numerical file and all executable hashes. All durations in the tables use nanoseconds. In `intervals.csv` the differences are candidate minus current and changes in `full_pct` are percentage points.

```bash
set -e
for table in timing recurring trace intervals; do
  python3 -B verification/w04/explicit/audit_explicit.py --table "$table" | cmp - "docs/verification/w04-explicit/$table.csv"
done
```

The optional post-run inspection requires the original x86-64 binaries and GNU objdump with Rust symbol demangling. It counts static instruction sites and separate callback symbols. Run `python3 -B verification/w04/explicit/inspect_radial.py` and compare with [radial-code.csv](../../../docs/verification/w04-explicit/radial-code.csv).
