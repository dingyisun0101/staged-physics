# W04 · CPU dispatch and join diagnostic

The [adaptive check](../../../docs/W04-ADAPTIVE-RESULTS.md) found large costs for narrower plans and variation at 28 and 60 particles. Separate the effects of physical pool size, region grouping and balance without changing the shared executor. Use both models at 16, 28 and 60 particles for 128 RK4 steps and nine observations. The [builder](build_dispatch.py) extracts [the pinned source](https://github.com/dingyisun0101/staged-physics/tree/87ee8c849717bf42c552427de9e4bff139ee19b9) to an isolated build directory and checks all edit sites. Only these diagnostic copies change.

## Controls

In the plain build compare independent native pools of two, three and four threads to staged selections of two, three and four in a single four-thread pool. Also lower the staged ceiling to match the selected count of two or three. Retain the synthetic ranking costs, four allowed cores, row order and exact network decisions. The [CPU dispatcher](https://github.com/dingyisun0101/staged-compute/blob/8c8c99534577ce9be3923e9b950b81ab81a58158/src/transition.rs#L95-L126) folds consecutive regions together only when the selected width is below the pool size and there are more regions than selected workers.

| Sites | Width | Plain region rows | Shared jobs in rows | Packed jobs in rows | Balanced jobs in rows |
| ---: | ---: | ---: | --- | --- | --- |
| 16 | 2 | 8 | 8, 8 | | |
| 16 | 3 | 6 | 6, 6, 4 | | |
| 28 | 2 | 7 | 14, 14 | 14, 14 | |
| 28 | 3 | 5 | 10, 10, 8 | 10, 10, 8 | |
| 60 | 2 | 8 | 32, 28 | 32, 28 | 30, 30 |
| 60 | 3 | 8 | 24, 24, 12 | 24, 24, 12 | 20, 20, 20 |

- At 16, both staged pool capacities submit the same callbacks. Compare shared minus exact here for capacity effects.
- At 28 and 60, replace each shared fold with one contiguous callback covering the same rows in the packed build. Compare packed minus plain within the shared pool. Compare shared minus exact using packed on both sides to hold callback boundaries fixed. Exact plain can split the original regions freely, so its difference from shared plain combines grouping and capacity.
- At 60 use a balanced build with one equal region per selected worker. Compare balanced minus packed within each capacity. This changes which rows run together. It does not guarantee equal work. Compare each alternative to the unmodified native implementation at that width for context. The native implementation may also benefit from changes to its own region layout.
- Keep four-worker plain and trace controls at every size. Hold the same choices for native and staged code in the trace build.

## Interval measurements

The [probe](probe.rs) brackets the parallel iterator in both drivers for 512 passes. It records callbacks in distinct padded slots and reduces the records after all timing. The native row transfer, state preparation and RK4 work lie outside the iterator. For each pass, split the elapsed wall time into entry to first callback, first start to last callback end, and last end to iterator return. These three disjoint intervals include clock overhead. The middle span can include scheduling, preemption, idle gaps and load imbalance. Work stealing and synchronization may overlap useful work. The two outer intervals measure only the exposed time at the edges.

The seven counters sum the three intervals, all callback durations, longest callback duration per pass, spread of callback starts, and time with all selected workers concurrently inside callbacks. Compute overlap by sweeping intervals with ends before starts at ties. The overlap fraction divides the last counter by the sum of the middle spans. It is a wall-clock concurrency measure. It cannot establish CPU utilization. Interpret start spread only when there is one region per worker. Compare traced recurring times to plain to assess perturbation. Use uninstrumented pairs for performance.

## Collection and comparisons

Run one CPU process at a time on logical CPUs 2, 4, 6 and 8 with CUDA hidden. Pin the [eight executables](binaries.json) before collecting. Use one complete preflight, one warm-up and 41 paired rounds. Alternate group order and shuffle the variants within each model and size in scored rounds using Python 3.13 and seed 10424. There are 120 cases per round and 5,160 invocations in total. Stop after 300 seconds including preflight and warm-up or on any mismatch. Check all serialized bytes against [the corrected references](../../../docs/verification/w04-adaptive/corrected/receipt.json), native event counts, selected plans, ranks, capacity, clocks and trace invariants. Retain all samples with no fitting, extensions or trimming.

Report median paired differences in microseconds and relative changes in recurring time, 100 × (A / B − 1). Use the 14th and 28th sorted paired differences as descriptive intervals with 97.25% individual median coverage for independent continuous samples. Drift can correlate rounds. There is no simultaneous coverage guarantee. Report one-time setup and completion separately. This diagnostic cannot qualify a new provider, scheduler or placement policy.

## Reproduction

Use a clean checkout on the measurement host with a fresh build directory, Rust 1.100.1, Python 3.13 and cached locked dependencies. Run from the physics repository root.

```bash
set -e
export CARGO_TARGET_DIR="$PWD/target/w04-dispatch/cargo"
export RUSTFLAGS="-Ctarget-cpu=native -Cllvm-args=-fp-contract=off"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CUDA_VISIBLE_DEVICES=""
python3 tools/limited_run.py --record target/domains/dispatch-build.json -- python3 -B verification/w04/dispatch/build_dispatch.py
python3 tools/limited_run.py --record target/domains/dispatch-check.json -- python3 -B -m unittest discover -s verification/w04/dispatch
python3 tools/limited_run.py --record target/domains/dispatch-run.json -- timeout 300s python3 -B verification/w04/dispatch/collect_dispatch.py
```

## Replay

Reproduce the four tables in the [results](../../../docs/W04-DISPATCH-RESULTS.md) without launching any model. On the original host add `--raw` to check the binary hashes, receipt and numerical files as well. Each timing column uses nanoseconds unless marked as a percentage. The interval comparisons use percentage points for the change in full overlap.

```bash
set -eo pipefail
for table in recurring timing trace intervals
do
    python3 -B verification/w04/dispatch/audit_dispatch.py --table "$table" | diff -u "docs/verification/w04-dispatch/$table.csv" -
done
```
