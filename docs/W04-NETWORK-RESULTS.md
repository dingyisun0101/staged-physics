# W04 · Persistent spring network performance

This comparison predates particle graph capture. See the [matched CUDA graph results](W04-GRAPH-RESULTS.md) for the later measurements.

**All 12 recurring comparisons passed the 10% limit.** Automatic chose the strategy with the lowest native median recurring time at both sizes. Its one-sided upper bound on median overhead was **0.65%** against indexed CPU at 64 particles and **0.04%** against native mixed execution at 512. The largest bound across all comparisons was **0.81%** for required mixed execution at 512.

The fastest native strategy at each size stays fastest when setup and completion count. At 64 particles, Automatic took 207 ms of recurring work on the CPU. Required mixed execution took 309 ms of recurring work plus 236 ms of setup. At 512 particles, Automatic took 1,197 ms of recurring work with mixed execution, compared with 3,100 ms for native indexed CPU. Including setup and completion, the median automatic run took 1,481 ms.

## Interpretation

One release binary runs all six strategies on the [fixed spring network](../verification/w04/NETWORK-PERFORMANCE.md#fixed-model). The 64-particle workload executes 512 steps. The 512-particle workload executes 128. Each fresh process starts from host data. Setup includes constructing the input, preparation, compilation, allocation and the initial observations. Recurring work covers every RK4 stage, search, solve, impulse, transfer, synchronization and the observations at 16-step intervals. Completion includes reading both final fields and the clock and releasing resources. Process launch and file output are outside these timers.

The native CPU implementations call standalone RK4 with direct or indexed radial search. The staged CPU implementation uses the index for this geometry. Native mixed execution drives the CUDA kernels and a native selector directly. The staged paths use the public [spring network](PARTICLES.md#persistent-spring-networks). Both mixed paths retain motion on CUDA and resolve membership on the host. Pure GPU execution cannot meet the exact selection requirement with these providers. Shared arithmetic makes the comparisons useful for measuring execution overhead. Agreement alone cannot establish physical accuracy.

## Median wall times

Times are medians across 19 fresh runs, in milliseconds. Total is measured per process before taking its median. Drift compares the last five scored recurring times with the first five using their medians.

| Particles | Path | Setup | Recurring | Completion | Total | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Native direct CPU | 0.0130 | 355.301 | 0.0013 | 355.314 | -0.16% |
| 64 | Native indexed CPU | 0.0149 | 205.674 | 0.0011 | 205.692 | +0.14% |
| 64 | Native mixed | 234.7542 | 310.226 | 44.3028 | 589.414 | +0.17% |
| 64 | Required CPU | 0.0468 | 206.939 | 0.0037 | 206.987 | -0.08% |
| 64 | Required mixed | 236.1165 | 309.108 | 44.0635 | 589.085 | +0.03% |
| 64 | Automatic → CPU | 0.0479 | 207.007 | 0.0037 | 207.046 | +0.08% |
| 512 | Native direct CPU | 0.0492 | 5,390.697 | 0.0016 | 5,390.748 | -0.31% |
| 512 | Native indexed CPU | 0.0497 | 3,099.990 | 0.0018 | 3,100.039 | -0.18% |
| 512 | Native mixed | 273.2801 | 1,204.136 | 44.1252 | 1,526.142 | -0.48% |
| 512 | Required CPU | 0.0961 | 3,113.053 | 0.0099 | 3,113.159 | -0.24% |
| 512 | Required mixed | 243.3745 | 1,197.602 | 44.2680 | 1,482.948 | -0.07% |
| 512 | Automatic → mixed | 241.6211 | 1,196.728 | 44.3367 | 1,480.771 | +1.32% |

## Recurring comparisons

Ratios are staged time divided by native time in the same round. Values below one favor the staged path. The 10th ordered ratio is the median. The 14th gives a conservative one-sided 95% upper confidence bound on the median, with 96.82% coverage for independent continuous samples. Each upper bound must be at most 1.10 by exact integer comparison before rounding. These are individual intervals and the comparisons share some measurements.

| Particles | Staged | Reference | Median | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 64 | Required CPU | Native direct CPU | 0.58232 | 0.58337 | Pass |
| 64 | Required CPU | Native indexed CPU | 1.00532 | 1.00670 | Pass |
| 64 | Required mixed | Native mixed | 1.00007 | 1.00035 | Pass |
| 64 | Automatic | Native direct CPU | 0.58318 | 0.58369 | Pass |
| 64 | Automatic | Native indexed CPU | 1.00566 | 1.00645 | Pass |
| 64 | Automatic | Native mixed | 0.66832 | 0.66911 | Pass |
| 512 | Required CPU | Native direct CPU | 0.57793 | 0.57833 | Pass |
| 512 | Required CPU | Native indexed CPU | 1.00484 | 1.00605 | Pass |
| 512 | Required mixed | Native mixed | 0.99985 | 1.00805 | Pass |
| 512 | Automatic | Native direct CPU | 0.22235 | 0.22388 | Pass |
| 512 | Automatic | Native indexed CPU | 0.38711 | 0.38901 | Pass |
| 512 | Automatic | Native mixed | 0.99952 | 1.00035 | Pass |

## State and transfers

Each size has one byte-identical payload across its six paths. The 36 diagnostic, 12 warm-up and 228 scored invocations all matched. Each payload contains the initial and scheduled kinetic energies, all connection IDs and the issue counter at those same boundaries, and the final positions, velocities, time and completed step count. The smaller case has 33 observations and the larger one has nine. The offline audit also reproduced the final energy bits directly from the final velocities. Intermediate RK4 stages and the full membership history between observations are outside that comparison.

The [diagnostics](../verification/w04/NETWORK-PERFORMANCE.md#preflight-and-frozen-inputs) count contested quartet-steps with all three proposals eligible. Only the two outer links can both be accepted. Surviving link-steps count each retained lifetime at each boundary. Every membership update in these runs also applied nonzero impulses.

| Particles | Contested quartet-steps | Formed | Retired | Surviving link-steps | Final active | Changed steps |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 9 | 106 | 104 | 923 | 2 | 161 of 512 |
| 512 | 68 | 244 | 232 | 2,124 | 12 | 83 of 128 |

The planner budgets a membership change and an impulse at every boundary. Actual change counts in the native runs give the following logical traffic for a full mixed run. Both implementations download positions and status every step. On updates they upload adjacency, upload the impulse array and check a second status word. Stable steps skip these uploads and the second wait. The counts below exclude setup, kinetic observations and final readback. They are computed from array sizes and recorded native update counts. Hardware bus traffic and per-step staged transfers were not independently instrumented.

| Particles | Download bytes | Upload bytes | Explicit waits | Planned maximum bytes down / up per step |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 526,980 | 268,548 | 673 | 1,032 / 1,668 |
| 512 | 1,049,420 | 1,105,228 | 211 | 8,200 / 13,316 |

## Conditions and scope

The measurement used logical CPU 2 on an Intel Core i9-13900KF and device zero on an RTX 4090 with driver 580.196.07 and NVRTC 12.4. Each strategy ran alone within the campaign. The release build used Rust 1.100.1, native CPU targeting, one code generation unit and disabled floating-point contraction. The kernel enforced a quota of nine CPU equivalents and an 8 GiB memory limit. The qualification scope recorded 71.0 MiB peak host memory and zero CPU quota throttling events. The three diagnostics took 59.07 seconds and qualification including warm-ups took 373.35 seconds, for 432.42 seconds of the 1,800-second budget.

The system reported 1 ns monotonic clock resolution. The shortest recorded interval was 777 ns. Treat very short setup and completion times as descriptive. At the 21 sampling points around the rounds, CPU package temperature ranged from 53 to 56 °C, GPU temperature from 35 to 43 °C and one-minute system load from 1.53 to 2.32. These snapshots cannot rule out contention or thermal changes during a run. The largest change between early and late recurring medians was an increase of 1.32% for Automatic at 512. Alternating sizes and randomizing strategy order within rounds reduce order effects. Correlation between rounds can affect confidence coverage. All scored samples are included.

The [frozen revision](https://github.com/dingyisun0101/staged-physics/tree/e6d89145b6f65378d44e5102695f430437410c3e) pins [math](https://github.com/dingyisun0101/staged-math/tree/59292010a77433bbd45609b73d740f7d6fd0e06c) and [compute](https://github.com/dingyisun0101/staged-compute/tree/9df1574d1555e2c7c3d92f057d537aaf143d773d). The [raw receipt](verification/w04-network.json) gives the exact fractions, order, timings, providers, outputs, executable identity and environmental samples. The [resource record](verification/w04-network-limits.json) omits only the local command and scope identity. Follow the [replay instructions](../verification/w04/NETWORK-PERFORMANCE.md#reproduction) for verification.

The two sizes used a fixed candidate list, one incident site per particle and deterministic thresholds. The three excluded diagnostics calibrated placement for these exact sizes. Fresh scored runs check those choices. Unseen sizes, variable candidate storage, multi-worker CPU execution and a fully resident selector remain unqualified.
