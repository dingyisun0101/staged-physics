# W01 backend and planner results

**All 16 comparisons passed the 1.10 recurring-time limit.** The largest one-sided upper bound was 1.08834 for the large chain with four CPU workers. Automatic placement selected CUDA in every run. The fastest native median recurring time came from CUDA on the compact chain and the mixed implementation on the large chain.

The [frozen protocol](../verification/w01/QUALIFICATION.md) covers 65,536 sites for 2,048 steps and 1,048,576 sites for 512 steps. Each process started with the same deterministic host inputs. Every 64 steps the caller received a scalar energy. Both final fields returned to the host. The 16 warm-ups and 304 measured processes all matched the [independent discrete solver's archived digests](verification/w01-native.json). The [raw record](verification/w01-paired.json) includes every timing, provider, order, output digest, resource record and external consumer dependency graph. Recheck it without a GPU using `python3 tools/check_w01_qualification.py`.

## Full workload costs

Values are milliseconds. Each column reports the median of 19 fresh processes. The total uses the sum within each individual process, so the displayed medians need not add up. The recurring column includes all steps, dispatch, validation, synchronization and required energy observations. One-time planning, compilation, allocation, initial inputs and energy are in setup. Final fields and teardown are in completion.

| Case | Implementation | Setup | Recurring | Completion | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| compact | native cpu1 | 0.344 | 239.958 | 0.050 | 240.378 |
| compact | native cpu4 | 0.490 | 84.227 | 0.051 | 84.865 |
| compact | native cuda | 115.104 | 29.626 | 48.673 | 194.470 |
| compact | native mixed | 118.776 | 36.480 | 48.497 | 205.343 |
| compact | staged cpu1 | 0.686 | 222.185 | 0.358 | 223.233 |
| compact | staged cpu4 | 0.803 | 80.809 | 0.354 | 82.237 |
| compact | staged cuda | 122.130 | 26.403 | 47.889 | 198.035 |
| compact | staged automatic | 115.106 | 26.197 | 47.806 | 191.995 |
| large | native cpu1 | 5.401 | 979.180 | 0.435 | 984.897 |
| large | native cpu4 | 5.128 | 288.432 | 0.621 | 293.970 |
| large | native cuda | 119.123 | 107.353 | 52.846 | 284.052 |
| large | native mixed | 124.377 | 89.360 | 52.625 | 269.046 |
| large | staged cpu1 | 10.986 | 925.456 | 5.690 | 941.930 |
| large | staged cpu4 | 11.154 | 303.354 | 5.648 | 319.757 |
| large | staged cuda | 127.865 | 63.722 | 52.848 | 248.061 |
| large | staged automatic | 123.639 | 62.945 | 53.043 | 241.515 |

For a single compact run, four staged CPU workers finished sooner overall than automatic placement. The GPU's one-time costs dominated that short workload. With the plan and run already initialized, the automatically selected GPU had the lower recurring cost. On the large chain it also finished sooner overall. The selection model here targets sustained work at a fixed observation cadence.

## Paired timing bounds

Each ratio divides staged recurring time by native recurring time in the same randomized round. The reported paired median can differ from a ratio of the two standalone medians. The upper bound is the 14th smallest of 19 paired ratios, with 96.82% one-sided coverage under independent rounds. Each bound is compared to the ceiling before rounding. Host contention and thermal dependence can affect interval coverage. The intervals apply individually.

| Case | Staged request | Native strategy | Paired median | Upper bound |
| --- | --- | --- | ---: | ---: |
| compact | cpu1 | cpu1 | 0.92970 | 0.95070 |
| compact | cpu4 | cpu1 | 0.32644 | 0.38527 |
| compact | cpu4 | cpu4 | 0.97220 | 1.04563 |
| compact | cuda | cuda | 0.89119 | 0.89205 |
| compact | automatic | cpu1 | 0.10674 | 0.11015 |
| compact | automatic | cpu4 | 0.30353 | 0.32551 |
| compact | automatic | cuda | 0.89119 | 0.89219 |
| compact | automatic | mixed | 0.70950 | 0.73269 |
| large | cpu1 | cpu1 | 0.94133 | 0.96035 |
| large | cpu4 | cpu1 | 0.31457 | 0.32699 |
| large | cpu4 | cpu4 | 0.96524 | 1.08834 |
| large | cuda | cuda | 0.58895 | 0.62762 |
| large | automatic | cpu1 | 0.06405 | 0.06598 |
| large | automatic | cpu4 | 0.22187 | 0.22919 |
| large | automatic | cuda | 0.58119 | 0.59983 |
| large | automatic | mixed | 0.68881 | 0.72983 |

## Scope and implementation

The [tested physics revision](https://github.com/dingyisun0101/staged-physics/tree/ab192e0cdcc7ca9cd03b75e78b1d2d23f725d137) pins [math](https://github.com/dingyisun0101/staged-math/tree/83c50e93e856a25ebf1ca638c973868d08fcd370) and [compute](https://github.com/dingyisun0101/staged-compute/tree/4e31b90ceefbdbeb11aa2edc6463733e0fa0b13e). It ran with Rust 1.100.1, native CPU instructions, an i9-13900KF and one RTX 4090 with driver 580.196.07 and CUDA 12.4 NVRTC. Six consumers each declared one direct library from Git. The minimal math build resolved only math. The physics consumer with both backend features exercised the host and CUDA paths. The [hardware tests](../tests/chain.rs) also check odd and partial batches, failed updates, checkpoint recovery, dimensional parameters and the independent solver across tile boundaries.

The [example](../examples/spring_chain.rs) supplies a projection calibrated from the earlier native protocol. Compute chooses between host and resident device implementations for the paired transition and energy reduction. The [mixed native candidate](../verification/w01/src/mixed.rs) overlaps four CPU workers and one CUDA graph, exchanging halos and merging energy terms in the specified order. It is a comparator. The staged planner currently places this block entirely on one device. These results cover the declared strategies, machine, numerical configuration and observation schedule. They do not establish optimality over arbitrary splits, other hardware, stochastic simulations or other workloads.
