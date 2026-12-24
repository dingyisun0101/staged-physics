# W04 · Worker ceiling results

**160 of 168 paired comparisons passed.** All eight misses occurred at 16 particles, so the worker ceiling remains unqualified across the complete panel. All 140 comparisons at 60, 104, 176, 336 and 512 particles met the 10% limit on median recurring overhead. Automatic selected the strategy with the lowest native recurring median in ten of twelve cases. Its largest upper bound across the ten larger cases was 8.38% for radial motion at 60 particles.

| Model | Shared pools | Required CPU | Automatic | Total |
| --- | ---: | ---: | ---: | ---: |
| Radial motion | 18/18 | 29/30 | 35/36 | 82/84 |
| Persistent springs | 16/18 | 28/30 | 34/36 | 78/84 |
| Both | 34/36 | 57/60 | 69/72 | 160/168 |

The 16-particle misses concern recurring work. At that size, Automatic took 2.177 ms for radial motion and 2.384 ms for persistent springs, excluding setup of 0.112 and 0.113 ms respectively. Two native workers completed the same recurring work in 1.998 and 2.004 ms. The [two-region limit](#why-the-shared-worker-count-matters) explains why changing the configured width alone gives little control at this size.

## Reading the results

Both models used [the frozen driver and scoring rules](https://github.com/dingyisun0101/staged-physics/tree/b0e88d27a7f4470b4ac65a5aa563157b10b545ee/verification/w04). Each row covers 128 steps and eight repeated synchronized observations. Times are recurring medians in milliseconds. The native time is the lowest recurring median across the six native strategies. The first two choice columns show what the staged planner selected. A pool number is the concurrent worker limit. The native pools have that many threads. Each staged process grants a single four-thread pool and bounds concurrent work within it.

Each **upper** column reports the largest one-sided upper bound on median recurring overhead against that policy's references. A negative value favors staged execution. Each shared width has one native pool reference of the same width. Required CPU has five references, including direct and indexed serial execution. Automatic adds CUDA for radial motion or mixed CUDA and host execution for persistent springs. Pass counts cover all 14 comparisons per row. Decisions use exact ratios before rounding.

### Radial motion

| Particles | Required CPU | Automatic | Fastest native | Native ms | Automatic ms | Shared 2 upper | Shared 3 upper | Shared 4 upper | CPU upper | Auto upper | Passed |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Pool 3 | Pool 3 | Native 2 | 1.998 | 2.177 | +9.88% | +6.45% | +1.93% | +11.00% | +10.40% | 12/14 |
| 60 | Pool 4 | Pool 4 | Native 4 | 13.395 | 13.203 | -4.61% | -7.10% | +1.03% | +0.39% | +8.38% | 14/14 |
| 104 | Pool 4 | Pool 4 | Native 4 | 45.070 | 45.422 | -9.43% | -1.60% | +1.09% | +0.98% | +0.98% | 14/14 |
| 176 | Pool 4 | Pool 4 | Native 4 | 116.144 | 116.232 | +1.47% | -4.59% | +0.37% | +0.50% | +2.76% | 14/14 |
| 336 | Pool 4 | Pool 4 | Native 4 | 433.177 | 403.237 | +4.25% | -4.88% | +0.40% | +0.80% | +0.15% | 14/14 |
| 512 | Pool 4 | Pool 4 | Native 4 | 923.125 | 928.125 | -4.08% | -4.88% | +6.07% | +0.08% | +3.07% | 14/14 |

At 16 particles the fastest native median was 1.998 ms with two workers. Required CPU and Automatic both selected three workers. Their paired median overheads against native two-worker execution were 9.92% and 8.95%. The corresponding upper bounds were 11.003% and 10.404%. Seven and six of the 19 individual ratios exceeded 1.10, respectively. Both comparisons remain unqualified. The individually selected two-worker path passed against its matching reference with a 9.88% upper bound.

With 512 particles, Automatic chose four workers and took 928.125 ms. Native four-worker execution took 923.125 ms and native CUDA took 1,124.417 ms. The largest Automatic upper bound at that size was 3.07%.

### Persistent springs

| Particles | Required CPU | Automatic | Fastest native | Native ms | Automatic ms | Shared 2 upper | Shared 3 upper | Shared 4 upper | CPU upper | Auto upper | Passed |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Pool 4 | Pool 4 | Native 2 | 2.004 | 2.384 | +19.82% | +14.39% | +6.19% | +21.07% | +19.89% | 8/14 |
| 60 | Pool 4 | Pool 4 | Native 4 | 21.350 | 21.374 | +4.80% | +6.82% | +0.30% | +0.58% | +0.37% | 14/14 |
| 104 | Pool 4 | Pool 4 | Native 4 | 72.301 | 72.437 | -0.71% | +3.92% | +0.84% | +1.19% | +0.79% | 14/14 |
| 176 | Pool 4 | Pool 4 | Native 4 | 188.085 | 186.140 | +0.23% | +2.90% | +0.56% | -0.21% | -0.11% | 14/14 |
| 336 | Pool 4 | Pool 4 | Native 4 | 585.118 | 581.726 | +1.23% | -3.33% | -0.75% | -0.55% | -0.46% | 14/14 |
| 512 | Pool 4 | Mixed | Mixed | 1,206.466 | 1,205.894 | +1.20% | -1.23% | +0.05% | -0.35% | +0.38% | 14/14 |

At 16 particles both policies selected four workers. The shared two-worker and three-worker paths missed the limit against their respective native pools. Both policies missed against native two and native three. The largest bound was 21.07% for Required CPU against native two. Automatic's paired median overhead against native two was 18.85%, with a 19.89% upper bound. All 19 of those ratios exceeded 1.10.

At 512 particles the planner selected mixed execution. Native mixed execution had the lowest recurring median at 1,206.466 ms, ahead of native four-worker CPU at 1,247.978 ms. The choice saved about 29.6 ms of recurring work relative to staged Required CPU, based on the difference between medians. Including setup and completion reversed the median total-time ordering for a 128-step run.

| Policy at 512 particles | Setup ms | Recurring ms | Completion ms | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Required CPU, four workers | 0.1900 | 1,235.533 | 0.0154 | 1,235.732 |
| Automatic, mixed | 278.5431 | 1,205.894 | 44.6169 | 1,529.714 |

The recurring ranking changed between 336 and 512 particles in the network. These samples do not locate an exact crossover or establish a break-even run length for a different observation schedule.

## Why the shared worker count matters

The [radial kernel](https://github.com/dingyisun0101/staged-physics/blob/b0e88d27a7f4470b4ac65a5aa563157b10b545ee/src/radial.rs#L61-L94) divides the force table into groups of eight rows. At 16 particles only two groups exist per RK4 force pass. The [partition dispatcher](https://github.com/dingyisun0101/staged-compute/blob/8c8c99534577ce9be3923e9b950b81ab81a58158/src/transition.rs#L95-L126) groups regions further only when there are more regions than the selected limit and that limit is below the pool capacity. At this size the limits two, three and four all send the same two regions to the shared four-thread pool.

For 16 radial particles the three shared widths had recurring medians of 2.195, 2.191 and 2.185 ms. The forecast for three workers was 1.542 ms, based on interpolation between 8 and 48 particles. Those calibration inputs have one and six regions. A lower limit by itself cannot turn the shared executor into the native two-thread pool. The measurements combine differences in scheduling, force accumulation, input checks and execution overhead. They cannot isolate the cost of any one difference.

For 16 network particles the shared two-, three- and four-worker medians were 2.380, 2.397 and 2.402 ms. Even the individually selected shared two-worker path had an 18.77% paired median overhead against the native two-thread pool. The shared path and the independent driver both include exact host connection decisions. A useful follow-up would isolate scheduling and network work on the small input while holding the data, force order and observation schedule fixed. The recorded results retain the original frozen estimates and all 19 rounds.

## Projection and calibration

The collector measured five paths at each of 8, 48, 128, 320 and 544 particles. These were native indexed CPU, each of the three staged widths in the shared pool and native CUDA or mixed execution. For each width, synthetic costs under `Required(Cpu)` selected that width only for its isolated measurements. The ranked policies used measured medians from three calibration runs per path at each size. Each model's table was frozen before its preflight.

The planner interpolated picoseconds per step against $n^2$ using whole-number rounding with halves upward. The network calibration removed the price of observed exchange before fitting. Preparation then charged the worst-case step exchange once at 2,357 ps per downloaded byte, 2,201 ps per uploaded byte and 185 ns per synchronization. The projections below scale each prepared estimate to 128 steps. They exclude setup and completion.

### Projected radial costs

| Particles | Indexed ms | Pool 2 ms | Pool 3 ms | Pool 4 ms | CUDA ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2.688 | 1.865 | 1.542 | 1.681 | 12.332 |
| 60 | 37.360 | 20.451 | 15.082 | 14.906 | 62.760 |
| 104 | 114.861 | 62.793 | 47.614 | 38.208 | 124.398 |
| 176 | 335.562 | 187.880 | 136.790 | 106.258 | 260.814 |
| 336 | 1,239.235 | 707.664 | 494.221 | 390.068 | 722.956 |
| 512 | 2,890.259 | 1,666.570 | 1,117.080 | 940.743 | 1,110.016 |

### Projected network costs

| Particles | Indexed ms | Pool 2 ms | Pool 3 ms | Pool 4 ms | Mixed ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2.820 | 2.096 | 1.710 | 1.704 | 13.659 |
| 60 | 43.371 | 35.228 | 27.429 | 22.849 | 68.545 |
| 104 | 136.678 | 121.495 | 95.358 | 65.699 | 136.314 |
| 176 | 388.976 | 332.249 | 252.988 | 174.184 | 286.160 |
| 336 | 1,392.389 | 1,125.996 | 828.372 | 588.858 | 791.301 |
| 512 | 3,111.368 | 2,377.036 | 1,686.991 | 1,235.877 | 1,190.966 |

## Sampling and limitations

The [collection protocol](../verification/w04/WORKER-CEILING.md) used Rust 1.100.1, one release code generation unit, native CPU instructions and disabled contraction. The Intel Core i9-13900KF host exposed one RTX 4090 with driver 580.196.07 and NVRTC 12.4. The single-thread native paths used logical CPU 2. The pools and planning policies used logical CPUs 2, 4, 6 and 8 on four physical cores. The [native driver](../verification/w04/src/workers.rs) verified each pool size. The [staged driver](../verification/w04/src/cost.rs) checked the grant and selected concurrency before execution. Resource limits were nine CPU equivalents and 8 GiB RAM. Each model ran separately with a limit of 1,800 seconds.

Each model used 75 calibration, 66 preflight, 66 warm-up and 1,254 scored processes. Each scored round ran all eleven paths at every size. Particle counts alternated between ascending and descending order, with path order shuffled using seeds 10420 and 10421. The first five validation sizes repeat the [four-worker study](W04-PARALLEL-RESULTS.md). The 512-particle case is inside the measured range and separate from the five calibration sizes. These comparisons describe one machine and grant. Comparisons between studies are unpaired.

Each ratio divides the staged recurring time by its reference in the same round. The 10th and 14th ordered ratios give the median and upper bound. The one-sided coverage of 96.82% applies individually under continuous independent sampling. Shared samples and changing conditions limit interpretation. There is no simultaneous coverage guarantee for the full panel. Individual runs may exceed the 10% target even when the median meets the criterion.

The radial campaign took 745.65 seconds and the network campaign 935.34 seconds. Neither resource record reported CPU quota throttling or out-of-memory events. Radial drift ranged from −1.87% to +39.92%, with the largest increase for three shared workers at 60 particles. Network drift ranged from −1.19% to +7.76%. Of 3,192 individual paired ratios, 208 exceeded 1.10, comprising 78 radial and 130 network pairs. The largest were 1.6063 for Required CPU against two native workers at 16 radial particles in round 7, and 1.5838 for four shared against four native workers at 104 network particles in round 18. The [individual exceedances](verification/w04-ceiling/outliers.csv) include exact durations and round numbers.

Setup includes input creation, pool creation or device setup, planning where applicable and the initial observation. Recurring time includes RK4, joins, observation, transfers and network decisions. Completion covers final readback and teardown. Totals use the median of complete elapsed times. Argument parsing and file serialization are excluded. Drift is the percentage change from the first five to the last five recurring times by median.

## Verification and replay

All 2,922 raw payloads matched the native reference for the corresponding model and size bit for bit. The 22 reference payloads also matched the [earlier pool receipts](verification/w04-parallel) and [512-particle graph receipts](verification/w04-graphs). Collection checked clocks and bitwise agreement. The audit checked clocks, observed energies, final fields, final kinetic energy recomputed from velocity, network membership and issue counters. Native network preflight activity matched across implementations, including formation, retirement, survival, competition, updates and impulses.

The [radial](verification/w04-ceiling/radial) and [network](verification/w04-ceiling/network) archives each contain the original receipt, the frozen costs and the scope record with the local command and cgroup path omitted. The [audit](../verification/w04/audit_ceiling.py) independently reconstructs the schedule, profiles, cost projections, actual placement and paired decisions. It checks the exact ranks by counting comparisons against each recorded fraction. Run from the physics repository with Python 3.13.

```sh
python3 -B verification/w04/audit_ceiling.py
python3 -B verification/w04/audit_ceiling.py --outliers
python3 -B -m unittest discover -s verification/w04
```

Add `--raw target/worker-panel` to the audit to check all original payloads, byte-identical receipts, frozen files and executable digests on the measurement machine. The [collection instructions](../verification/w04/WORKER-CEILING.md#frozen-collection) use fresh output directories.

## Radial timings and comparisons

| Particles | Path | Setup ms | Recurring ms | Completion ms | Total ms | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Direct | 0.0024 | 4.494 | 0.0002 | 4.498 | -0.19% |
| 16 | Indexed | 0.0046 | 2.497 | 0.0002 | 2.502 | +0.52% |
| 16 | Native 2 | 0.0435 | 1.998 | 0.0005 | 2.043 | +31.13% |
| 16 | Native 3 | 0.0606 | 2.105 | 0.0010 | 2.166 | +14.90% |
| 16 | Native 4 | 0.0759 | 2.187 | 0.0009 | 2.263 | +9.88% |
| 16 | CUDA | 212.5360 | 18.596 | 46.1143 | 274.585 | +0.02% |
| 16 | Shared 2 | 0.1016 | 2.195 | 0.0048 | 2.290 | +13.60% |
| 16 | Shared 3 | 0.1149 | 2.191 | 0.0054 | 2.312 | +17.21% |
| 16 | Shared 4 | 0.0916 | 2.185 | 0.0051 | 2.284 | +15.11% |
| 16 | Required CPU → Pool 3 | 0.1065 | 2.189 | 0.0038 | 2.303 | +19.35% |
| 16 | Automatic → Pool 3 | 0.1116 | 2.177 | 0.0037 | 2.303 | +8.25% |
| 60 | Direct | 0.0053 | 66.048 | 0.0003 | 66.052 | +0.13% |
| 60 | Indexed | 0.0070 | 36.687 | 0.0003 | 36.695 | -0.21% |
| 60 | Native 2 | 0.0488 | 24.144 | 0.0052 | 24.192 | +6.52% |
| 60 | Native 3 | 0.0647 | 18.855 | 0.0010 | 18.924 | +2.21% |
| 60 | Native 4 | 0.0818 | 13.395 | 0.0018 | 13.477 | +37.33% |
| 60 | CUDA | 210.0885 | 69.150 | 46.4664 | 326.279 | +0.01% |
| 60 | Shared 2 | 0.1156 | 20.772 | 0.0077 | 20.885 | +0.75% |
| 60 | Shared 3 | 0.1170 | 16.698 | 0.0052 | 16.798 | +39.92% |
| 60 | Shared 4 | 0.1145 | 13.241 | 0.0047 | 13.354 | +26.27% |
| 60 | Required CPU → Pool 4 | 0.1143 | 13.262 | 0.0041 | 13.355 | +24.02% |
| 60 | Automatic → Pool 4 | 0.1112 | 13.203 | 0.0043 | 13.320 | +23.48% |
| 104 | Direct | 0.0064 | 200.371 | 0.0007 | 200.377 | +0.67% |
| 104 | Indexed | 0.0081 | 114.368 | 0.0005 | 114.377 | +0.03% |
| 104 | Native 2 | 0.0509 | 74.808 | 0.0074 | 74.876 | +0.92% |
| 104 | Native 3 | 0.0741 | 56.048 | 0.0019 | 56.132 | +1.06% |
| 104 | Native 4 | 0.0848 | 45.070 | 0.0014 | 45.147 | +20.32% |
| 104 | CUDA | 212.7536 | 138.939 | 45.9347 | 398.087 | +0.39% |
| 104 | Shared 2 | 0.1225 | 66.517 | 0.0118 | 66.650 | +12.69% |
| 104 | Shared 3 | 0.1289 | 51.292 | 0.0077 | 51.477 | +7.27% |
| 104 | Shared 4 | 0.1260 | 45.413 | 0.0066 | 45.532 | +3.81% |
| 104 | Required CPU → Pool 4 | 0.1224 | 45.293 | 0.0075 | 45.417 | +2.09% |
| 104 | Automatic → Pool 4 | 0.1221 | 45.422 | 0.0073 | 45.568 | +4.92% |
| 176 | Direct | 0.0090 | 574.733 | 0.0007 | 574.743 | +0.61% |
| 176 | Indexed | 0.0117 | 335.243 | 0.0006 | 335.256 | +0.40% |
| 176 | Native 2 | 0.0531 | 204.952 | 0.0043 | 205.007 | +5.62% |
| 176 | Native 3 | 0.0767 | 158.330 | 0.0084 | 158.426 | +1.54% |
| 176 | Native 4 | 0.0907 | 116.144 | 0.0018 | 116.223 | +21.00% |
| 176 | CUDA | 243.3349 | 306.525 | 44.3311 | 597.884 | -1.87% |
| 176 | Shared 2 | 0.1340 | 192.811 | 0.0138 | 192.936 | +12.55% |
| 176 | Shared 3 | 0.1291 | 139.423 | 0.0139 | 139.561 | +26.02% |
| 176 | Shared 4 | 0.1355 | 113.958 | 0.0090 | 114.093 | +21.47% |
| 176 | Required CPU → Pool 4 | 0.1274 | 114.936 | 0.0108 | 115.056 | +2.35% |
| 176 | Automatic → Pool 4 | 0.1304 | 116.232 | 0.0095 | 116.364 | +24.86% |
| 336 | Direct | 0.0158 | 2,097.343 | 0.0010 | 2,097.361 | +0.07% |
| 336 | Indexed | 0.0194 | 1,243.605 | 0.0008 | 1,243.625 | +0.02% |
| 336 | Native 2 | 0.0631 | 756.582 | 0.0079 | 756.646 | +4.59% |
| 336 | Native 3 | 0.0828 | 548.114 | 0.0031 | 548.212 | -1.09% |
| 336 | Native 4 | 0.1077 | 433.177 | 0.0021 | 433.280 | +21.65% |
| 336 | CUDA | 254.1043 | 735.603 | 44.8322 | 1,032.917 | +0.25% |
| 336 | Shared 2 | 0.1374 | 727.464 | 0.0179 | 727.652 | +10.08% |
| 336 | Shared 3 | 0.1454 | 483.714 | 0.0138 | 483.879 | +13.02% |
| 336 | Shared 4 | 0.1429 | 405.261 | 0.0129 | 405.405 | +4.90% |
| 336 | Required CPU → Pool 4 | 0.1510 | 434.879 | 0.0128 | 435.043 | +15.79% |
| 336 | Automatic → Pool 4 | 0.1342 | 403.237 | 0.0127 | 403.395 | +4.83% |
| 512 | Direct | 0.0221 | 4,873.425 | 0.0010 | 4,873.448 | -0.00% |
| 512 | Indexed | 0.0275 | 2,884.233 | 0.0009 | 2,884.263 | -0.09% |
| 512 | Native 2 | 0.0749 | 1,767.812 | 0.0078 | 1,767.897 | +0.13% |
| 512 | Native 3 | 0.0947 | 1,267.950 | 0.0096 | 1,268.076 | +3.84% |
| 512 | Native 4 | 0.1183 | 923.125 | 0.0023 | 923.249 | +1.52% |
| 512 | CUDA | 259.1909 | 1,124.417 | 44.7040 | 1,425.345 | -0.16% |
| 512 | Shared 2 | 0.1559 | 1,643.868 | 0.0273 | 1,644.048 | +4.39% |
| 512 | Shared 3 | 0.1521 | 1,143.474 | 0.0256 | 1,143.622 | +6.00% |
| 512 | Shared 4 | 0.1545 | 957.910 | 0.0199 | 958.104 | +7.77% |
| 512 | Required CPU → Pool 4 | 0.1607 | 894.348 | 0.0218 | 894.504 | +6.25% |
| 512 | Automatic → Pool 4 | 0.1498 | 928.125 | 0.0239 | 928.368 | +3.59% |

| Particles | Policy | Native reference | Median ratio | Upper bound | Above 1.10 of 19 | Result |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 16 | Shared 2 | Native 2 | 1.09519 | 1.09881 | 5 | Pass |
| 16 | Shared 3 | Native 3 | 1.04572 | 1.06448 | 1 | Pass |
| 16 | Shared 4 | Native 4 | 0.99798 | 1.01934 | 0 | Pass |
| 16 | Required CPU | Direct | 0.48596 | 0.50747 | 0 | Pass |
| 16 | Required CPU | Indexed | 0.87115 | 0.88260 | 1 | Pass |
| 16 | Required CPU | Native 2 | 1.09924 | 1.11003 | 7 | **Unqualified** |
| 16 | Required CPU | Native 3 | 1.04994 | 1.06921 | 3 | Pass |
| 16 | Required CPU | Native 4 | 1.00779 | 1.02836 | 1 | Pass |
| 16 | Automatic | Direct | 0.48485 | 0.48928 | 0 | Pass |
| 16 | Automatic | Indexed | 0.87136 | 0.88290 | 0 | Pass |
| 16 | Automatic | Native 2 | 1.08954 | 1.10404 | 6 | **Unqualified** |
| 16 | Automatic | Native 3 | 1.03405 | 1.06366 | 2 | Pass |
| 16 | Automatic | Native 4 | 1.00244 | 1.00471 | 2 | Pass |
| 16 | Automatic | CUDA | 0.12459 | 0.12632 | 0 | Pass |
| 60 | Shared 2 | Native 2 | 0.86034 | 0.95386 | 0 | Pass |
| 60 | Shared 3 | Native 3 | 0.88357 | 0.92899 | 2 | Pass |
| 60 | Shared 4 | Native 4 | 1.00361 | 1.01026 | 4 | Pass |
| 60 | Required CPU | Direct | 0.19972 | 0.23199 | 0 | Pass |
| 60 | Required CPU | Indexed | 0.35933 | 0.42563 | 0 | Pass |
| 60 | Required CPU | Native 2 | 0.55264 | 0.55808 | 0 | Pass |
| 60 | Required CPU | Native 3 | 0.70132 | 0.81126 | 1 | Pass |
| 60 | Required CPU | Native 4 | 0.99403 | 1.00392 | 3 | Pass |
| 60 | Automatic | Direct | 0.20031 | 0.22094 | 0 | Pass |
| 60 | Automatic | Indexed | 0.35990 | 0.42402 | 0 | Pass |
| 60 | Automatic | Native 2 | 0.54818 | 0.58503 | 0 | Pass |
| 60 | Automatic | Native 3 | 0.70061 | 0.73451 | 0 | Pass |
| 60 | Automatic | Native 4 | 0.99970 | 1.08376 | 5 | Pass |
| 60 | Automatic | CUDA | 0.20308 | 0.24364 | 0 | Pass |
| 104 | Shared 2 | Native 2 | 0.89453 | 0.90570 | 1 | Pass |
| 104 | Shared 3 | Native 3 | 0.92036 | 0.98396 | 3 | Pass |
| 104 | Shared 4 | Native 4 | 1.00422 | 1.01091 | 0 | Pass |
| 104 | Required CPU | Direct | 0.22489 | 0.23795 | 0 | Pass |
| 104 | Required CPU | Indexed | 0.39489 | 0.41765 | 0 | Pass |
| 104 | Required CPU | Native 2 | 0.60536 | 0.60991 | 0 | Pass |
| 104 | Required CPU | Native 3 | 0.80747 | 0.84636 | 0 | Pass |
| 104 | Required CPU | Native 4 | 1.00273 | 1.00977 | 3 | Pass |
| 104 | Automatic | Direct | 0.22675 | 0.23203 | 0 | Pass |
| 104 | Automatic | Indexed | 0.39660 | 0.41024 | 0 | Pass |
| 104 | Automatic | Native 2 | 0.61161 | 0.61918 | 0 | Pass |
| 104 | Automatic | Native 3 | 0.81315 | 0.82177 | 0 | Pass |
| 104 | Automatic | Native 4 | 1.00597 | 1.00983 | 0 | Pass |
| 104 | Automatic | CUDA | 0.34140 | 0.35285 | 0 | Pass |
| 176 | Shared 2 | Native 2 | 0.93684 | 1.01467 | 1 | Pass |
| 176 | Shared 3 | Native 3 | 0.89452 | 0.95407 | 3 | Pass |
| 176 | Shared 4 | Native 4 | 1.00170 | 1.00372 | 2 | Pass |
| 176 | Required CPU | Direct | 0.19963 | 0.20318 | 0 | Pass |
| 176 | Required CPU | Indexed | 0.34304 | 0.38593 | 0 | Pass |
| 176 | Required CPU | Native 2 | 0.56132 | 0.60146 | 0 | Pass |
| 176 | Required CPU | Native 3 | 0.72988 | 0.79867 | 1 | Pass |
| 176 | Required CPU | Native 4 | 1.00089 | 1.00498 | 0 | Pass |
| 176 | Automatic | Direct | 0.19997 | 0.22740 | 0 | Pass |
| 176 | Automatic | Indexed | 0.34671 | 0.39030 | 0 | Pass |
| 176 | Automatic | Native 2 | 0.55855 | 0.60100 | 0 | Pass |
| 176 | Automatic | Native 3 | 0.73616 | 0.80157 | 0 | Pass |
| 176 | Automatic | Native 4 | 1.00429 | 1.02762 | 0 | Pass |
| 176 | Automatic | CUDA | 0.38569 | 0.42512 | 0 | Pass |
| 336 | Shared 2 | Native 2 | 0.96508 | 1.04246 | 1 | Pass |
| 336 | Shared 3 | Native 3 | 0.88157 | 0.95119 | 1 | Pass |
| 336 | Shared 4 | Native 4 | 0.99645 | 1.00400 | 1 | Pass |
| 336 | Required CPU | Direct | 0.20725 | 0.21974 | 0 | Pass |
| 336 | Required CPU | Indexed | 0.32138 | 0.37005 | 0 | Pass |
| 336 | Required CPU | Native 2 | 0.57009 | 0.61247 | 0 | Pass |
| 336 | Required CPU | Native 3 | 0.77148 | 0.85495 | 0 | Pass |
| 336 | Required CPU | Native 4 | 1.00196 | 1.00802 | 2 | Pass |
| 336 | Automatic | Direct | 0.19231 | 0.20196 | 0 | Pass |
| 336 | Automatic | Indexed | 0.32149 | 0.33611 | 0 | Pass |
| 336 | Automatic | Native 2 | 0.53041 | 0.55747 | 0 | Pass |
| 336 | Automatic | Native 3 | 0.73829 | 0.77681 | 0 | Pass |
| 336 | Automatic | Native 4 | 0.98752 | 1.00149 | 1 | Pass |
| 336 | Automatic | CUDA | 0.54723 | 0.57866 | 0 | Pass |
| 512 | Shared 2 | Native 2 | 0.93123 | 0.95921 | 0 | Pass |
| 512 | Shared 3 | Native 3 | 0.92940 | 0.95119 | 3 | Pass |
| 512 | Shared 4 | Native 4 | 1.00767 | 1.06065 | 4 | Pass |
| 512 | Required CPU | Direct | 0.18352 | 0.19420 | 0 | Pass |
| 512 | Required CPU | Indexed | 0.31028 | 0.33112 | 0 | Pass |
| 512 | Required CPU | Native 2 | 0.50694 | 0.54108 | 0 | Pass |
| 512 | Required CPU | Native 3 | 0.73228 | 0.73925 | 0 | Pass |
| 512 | Required CPU | Native 4 | 0.99684 | 1.00083 | 2 | Pass |
| 512 | Automatic | Direct | 0.19041 | 0.19599 | 0 | Pass |
| 512 | Automatic | Indexed | 0.32247 | 0.33172 | 0 | Pass |
| 512 | Automatic | Native 2 | 0.52425 | 0.54398 | 0 | Pass |
| 512 | Automatic | Native 3 | 0.74057 | 0.77103 | 0 | Pass |
| 512 | Automatic | Native 4 | 1.00542 | 1.03074 | 4 | Pass |
| 512 | Automatic | CUDA | 0.82414 | 0.85078 | 2 | Pass |

## Network timings and comparisons

| Particles | Path | Setup ms | Recurring ms | Completion ms | Total ms | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Direct | 0.0094 | 4.770 | 0.0006 | 4.781 | -1.19% |
| 16 | Indexed | 0.0098 | 2.705 | 0.0006 | 2.715 | +0.11% |
| 16 | Native 2 | 0.0562 | 2.004 | 0.0013 | 2.061 | +1.10% |
| 16 | Native 3 | 0.0706 | 2.110 | 0.0018 | 2.188 | -0.86% |
| 16 | Native 4 | 0.0780 | 2.276 | 0.0028 | 2.357 | +0.41% |
| 16 | Mixed | 233.6916 | 18.439 | 46.2515 | 299.802 | +0.24% |
| 16 | Shared 2 | 0.1096 | 2.380 | 0.0075 | 2.505 | +0.84% |
| 16 | Shared 3 | 0.1181 | 2.397 | 0.0077 | 2.523 | +0.14% |
| 16 | Shared 4 | 0.1089 | 2.402 | 0.0080 | 2.520 | +1.59% |
| 16 | Required CPU → Pool 4 | 0.1123 | 2.386 | 0.0077 | 2.523 | -0.17% |
| 16 | Automatic → Pool 4 | 0.1131 | 2.384 | 0.0078 | 2.502 | -0.82% |
| 60 | Direct | 0.0146 | 72.756 | 0.0013 | 72.770 | -0.16% |
| 60 | Indexed | 0.0154 | 42.871 | 0.0011 | 42.886 | -0.11% |
| 60 | Native 2 | 0.0565 | 32.799 | 0.0115 | 32.859 | -0.62% |
| 60 | Native 3 | 0.0778 | 27.614 | 0.0133 | 27.698 | +1.08% |
| 60 | Native 4 | 0.0931 | 21.350 | 0.0053 | 21.436 | -0.17% |
| 60 | Mixed | 237.9118 | 69.661 | 46.2720 | 355.532 | +7.76% |
| 60 | Shared 2 | 0.1251 | 34.090 | 0.0118 | 34.229 | -0.28% |
| 60 | Shared 3 | 0.1233 | 28.878 | 0.0100 | 28.993 | -0.83% |
| 60 | Shared 4 | 0.1239 | 21.346 | 0.0102 | 21.483 | +0.17% |
| 60 | Required CPU → Pool 4 | 0.1188 | 21.364 | 0.0097 | 21.486 | -0.34% |
| 60 | Automatic → Pool 4 | 0.1170 | 21.374 | 0.0104 | 21.502 | +0.67% |
| 104 | Direct | 0.0205 | 233.308 | 0.0014 | 233.329 | -0.37% |
| 104 | Indexed | 0.0211 | 136.712 | 0.0012 | 136.733 | -0.09% |
| 104 | Native 2 | 0.0660 | 125.545 | 0.0108 | 125.619 | -0.86% |
| 104 | Native 3 | 0.0887 | 94.067 | 0.0034 | 94.155 | -0.10% |
| 104 | Native 4 | 0.1049 | 72.301 | 0.0053 | 72.401 | +0.87% |
| 104 | Mixed | 240.2889 | 150.334 | 46.2086 | 435.020 | +1.04% |
| 104 | Shared 2 | 0.1424 | 123.784 | 0.0133 | 123.927 | +0.22% |
| 104 | Shared 3 | 0.1407 | 96.971 | 0.0108 | 97.138 | +0.78% |
| 104 | Shared 4 | 0.1392 | 72.696 | 0.0096 | 72.849 | +6.24% |
| 104 | Required CPU → Pool 4 | 0.1404 | 72.465 | 0.0092 | 72.632 | +0.16% |
| 104 | Automatic → Pool 4 | 0.1354 | 72.437 | 0.0092 | 72.569 | +0.13% |
| 176 | Direct | 0.0283 | 674.847 | 0.0014 | 674.881 | -0.30% |
| 176 | Indexed | 0.0293 | 392.989 | 0.0013 | 393.019 | -0.29% |
| 176 | Native 2 | 0.0768 | 346.418 | 0.0115 | 346.496 | -0.69% |
| 176 | Native 3 | 0.0987 | 255.951 | 0.0035 | 256.051 | +0.47% |
| 176 | Native 4 | 0.1239 | 188.085 | 0.0046 | 188.216 | -0.29% |
| 176 | Mixed | 275.3669 | 331.843 | 44.7283 | 650.476 | +0.99% |
| 176 | Shared 2 | 0.1547 | 345.471 | 0.0136 | 345.645 | -0.69% |
| 176 | Shared 3 | 0.1564 | 260.877 | 0.0122 | 261.106 | +0.15% |
| 176 | Shared 4 | 0.1581 | 186.087 | 0.0110 | 186.261 | +0.07% |
| 176 | Required CPU → Pool 4 | 0.1541 | 186.442 | 0.0111 | 186.612 | +0.17% |
| 176 | Automatic → Pool 4 | 0.1546 | 186.140 | 0.0111 | 186.296 | -0.06% |
| 336 | Direct | 0.0407 | 2,385.655 | 0.0018 | 2,385.697 | -0.08% |
| 336 | Indexed | 0.0435 | 1,397.566 | 0.0017 | 1,397.614 | -0.12% |
| 336 | Native 2 | 0.0919 | 1,122.362 | 0.0082 | 1,122.482 | +0.03% |
| 336 | Native 3 | 0.1209 | 832.395 | 0.0055 | 832.517 | +0.37% |
| 336 | Native 4 | 0.1319 | 585.118 | 0.0050 | 585.248 | +1.42% |
| 336 | Mixed | 278.9053 | 800.149 | 44.5179 | 1,126.652 | -0.30% |
| 336 | Shared 2 | 0.1716 | 1,130.066 | 0.0175 | 1,130.241 | -0.39% |
| 336 | Shared 3 | 0.1825 | 794.407 | 0.0143 | 794.606 | -0.19% |
| 336 | Shared 4 | 0.1724 | 581.267 | 0.0142 | 581.447 | +0.79% |
| 336 | Required CPU → Pool 4 | 0.1772 | 581.391 | 0.0147 | 581.594 | +0.06% |
| 336 | Automatic → Pool 4 | 0.1787 | 581.726 | 0.0139 | 581.910 | +0.05% |
| 512 | Direct | 0.0527 | 5,393.398 | 0.0018 | 5,393.459 | -0.40% |
| 512 | Indexed | 0.0553 | 3,126.072 | 0.0019 | 3,126.118 | -0.11% |
| 512 | Native 2 | 0.1091 | 2,368.463 | 0.0076 | 2,368.578 | -0.22% |
| 512 | Native 3 | 0.1276 | 1,764.683 | 0.0076 | 1,765.526 | -0.76% |
| 512 | Native 4 | 0.1433 | 1,247.978 | 0.0058 | 1,248.109 | +0.52% |
| 512 | Mixed | 277.9207 | 1,206.466 | 44.9837 | 1,531.075 | +0.23% |
| 512 | Shared 2 | 0.1982 | 2,391.793 | 0.0192 | 2,391.994 | -0.19% |
| 512 | Shared 3 | 0.1877 | 1,720.684 | 0.0161 | 1,720.876 | -0.24% |
| 512 | Shared 4 | 0.1947 | 1,240.884 | 0.0153 | 1,241.100 | +0.05% |
| 512 | Required CPU → Pool 4 | 0.1900 | 1,235.533 | 0.0154 | 1,235.732 | -0.15% |
| 512 | Automatic → Mixed | 278.5431 | 1,205.894 | 44.6169 | 1,529.714 | -0.63% |

| Particles | Policy | Native reference | Median ratio | Upper bound | Above 1.10 of 19 | Result |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 16 | Shared 2 | Native 2 | 1.18773 | 1.19820 | 19 | **Unqualified** |
| 16 | Shared 3 | Native 3 | 1.13289 | 1.14391 | 19 | **Unqualified** |
| 16 | Shared 4 | Native 4 | 1.05865 | 1.06190 | 1 | Pass |
| 16 | Required CPU | Direct | 0.50094 | 0.50588 | 0 | Pass |
| 16 | Required CPU | Indexed | 0.88366 | 0.89273 | 0 | Pass |
| 16 | Required CPU | Native 2 | 1.19754 | 1.21070 | 19 | **Unqualified** |
| 16 | Required CPU | Native 3 | 1.13959 | 1.14387 | 18 | **Unqualified** |
| 16 | Required CPU | Native 4 | 1.05186 | 1.06326 | 0 | Pass |
| 16 | Automatic | Direct | 0.49716 | 0.50293 | 0 | Pass |
| 16 | Automatic | Indexed | 0.88215 | 0.88568 | 0 | Pass |
| 16 | Automatic | Native 2 | 1.18848 | 1.19886 | 19 | **Unqualified** |
| 16 | Automatic | Native 3 | 1.12181 | 1.14304 | 19 | **Unqualified** |
| 16 | Automatic | Native 4 | 1.04722 | 1.05853 | 0 | Pass |
| 16 | Automatic | Mixed | 0.12791 | 0.12984 | 0 | Pass |
| 60 | Shared 2 | Native 2 | 1.03873 | 1.04796 | 1 | Pass |
| 60 | Shared 3 | Native 3 | 1.04190 | 1.06816 | 3 | Pass |
| 60 | Shared 4 | Native 4 | 0.99939 | 1.00304 | 1 | Pass |
| 60 | Required CPU | Direct | 0.29319 | 0.29516 | 0 | Pass |
| 60 | Required CPU | Indexed | 0.49813 | 0.50029 | 0 | Pass |
| 60 | Required CPU | Native 2 | 0.64977 | 0.65499 | 0 | Pass |
| 60 | Required CPU | Native 3 | 0.77655 | 0.77890 | 0 | Pass |
| 60 | Required CPU | Native 4 | 1.00153 | 1.00582 | 1 | Pass |
| 60 | Automatic | Direct | 0.29390 | 0.29529 | 0 | Pass |
| 60 | Automatic | Indexed | 0.49772 | 0.50083 | 0 | Pass |
| 60 | Automatic | Native 2 | 0.65124 | 0.65699 | 0 | Pass |
| 60 | Automatic | Native 3 | 0.77455 | 0.77826 | 0 | Pass |
| 60 | Automatic | Native 4 | 0.99924 | 1.00371 | 1 | Pass |
| 60 | Automatic | Mixed | 0.30628 | 0.30776 | 0 | Pass |
| 104 | Shared 2 | Native 2 | 0.98716 | 0.99293 | 1 | Pass |
| 104 | Shared 3 | Native 3 | 1.03028 | 1.03925 | 2 | Pass |
| 104 | Shared 4 | Native 4 | 1.00501 | 1.00837 | 1 | Pass |
| 104 | Required CPU | Direct | 0.30983 | 0.31183 | 0 | Pass |
| 104 | Required CPU | Indexed | 0.52957 | 0.53250 | 0 | Pass |
| 104 | Required CPU | Native 2 | 0.57741 | 0.57933 | 0 | Pass |
| 104 | Required CPU | Native 3 | 0.76974 | 0.77496 | 0 | Pass |
| 104 | Required CPU | Native 4 | 1.00155 | 1.01195 | 0 | Pass |
| 104 | Automatic | Direct | 0.31048 | 0.31201 | 0 | Pass |
| 104 | Automatic | Indexed | 0.52962 | 0.53126 | 0 | Pass |
| 104 | Automatic | Native 2 | 0.57517 | 0.57873 | 0 | Pass |
| 104 | Automatic | Native 3 | 0.76852 | 0.77620 | 0 | Pass |
| 104 | Automatic | Native 4 | 1.00198 | 1.00787 | 0 | Pass |
| 104 | Automatic | Mixed | 0.48584 | 0.50961 | 0 | Pass |
| 176 | Shared 2 | Native 2 | 0.99808 | 1.00231 | 0 | Pass |
| 176 | Shared 3 | Native 3 | 1.01964 | 1.02901 | 0 | Pass |
| 176 | Shared 4 | Native 4 | 0.99662 | 1.00555 | 1 | Pass |
| 176 | Required CPU | Direct | 0.27546 | 0.27687 | 0 | Pass |
| 176 | Required CPU | Indexed | 0.47404 | 0.47593 | 0 | Pass |
| 176 | Required CPU | Native 2 | 0.53900 | 0.54227 | 0 | Pass |
| 176 | Required CPU | Native 3 | 0.72930 | 0.73303 | 0 | Pass |
| 176 | Required CPU | Native 4 | 0.99300 | 0.99785 | 0 | Pass |
| 176 | Automatic | Direct | 0.27539 | 0.27724 | 0 | Pass |
| 176 | Automatic | Indexed | 0.47323 | 0.47646 | 0 | Pass |
| 176 | Automatic | Native 2 | 0.53936 | 0.54108 | 0 | Pass |
| 176 | Automatic | Native 3 | 0.72860 | 0.73217 | 0 | Pass |
| 176 | Automatic | Native 4 | 0.99013 | 0.99887 | 0 | Pass |
| 176 | Automatic | Mixed | 0.56378 | 0.57601 | 0 | Pass |
| 336 | Shared 2 | Native 2 | 1.00788 | 1.01234 | 0 | Pass |
| 336 | Shared 3 | Native 3 | 0.95253 | 0.96670 | 0 | Pass |
| 336 | Shared 4 | Native 4 | 0.99125 | 0.99250 | 1 | Pass |
| 336 | Required CPU | Direct | 0.24316 | 0.24376 | 0 | Pass |
| 336 | Required CPU | Indexed | 0.41507 | 0.41794 | 0 | Pass |
| 336 | Required CPU | Native 2 | 0.51724 | 0.52072 | 0 | Pass |
| 336 | Required CPU | Native 3 | 0.70017 | 0.70486 | 0 | Pass |
| 336 | Required CPU | Native 4 | 0.98970 | 0.99452 | 1 | Pass |
| 336 | Automatic | Direct | 0.24370 | 0.24452 | 0 | Pass |
| 336 | Automatic | Indexed | 0.41544 | 0.41706 | 0 | Pass |
| 336 | Automatic | Native 2 | 0.51838 | 0.51992 | 0 | Pass |
| 336 | Automatic | Native 3 | 0.70023 | 0.70421 | 0 | Pass |
| 336 | Automatic | Native 4 | 0.99266 | 0.99545 | 1 | Pass |
| 336 | Automatic | Mixed | 0.72817 | 0.73006 | 0 | Pass |
| 512 | Shared 2 | Native 2 | 1.01028 | 1.01195 | 0 | Pass |
| 512 | Shared 3 | Native 3 | 0.97689 | 0.98770 | 0 | Pass |
| 512 | Shared 4 | Native 4 | 0.99411 | 1.00051 | 1 | Pass |
| 512 | Required CPU | Direct | 0.22930 | 0.22947 | 0 | Pass |
| 512 | Required CPU | Indexed | 0.39541 | 0.39767 | 0 | Pass |
| 512 | Required CPU | Native 2 | 0.52191 | 0.52606 | 0 | Pass |
| 512 | Required CPU | Native 3 | 0.70358 | 0.71363 | 0 | Pass |
| 512 | Required CPU | Native 4 | 0.99427 | 0.99653 | 0 | Pass |
| 512 | Automatic | Direct | 0.22373 | 0.22399 | 0 | Pass |
| 512 | Automatic | Indexed | 0.38567 | 0.38790 | 0 | Pass |
| 512 | Automatic | Native 2 | 0.50885 | 0.51030 | 0 | Pass |
| 512 | Automatic | Native 3 | 0.68264 | 0.69013 | 0 | Pass |
| 512 | Automatic | Native 4 | 0.96688 | 0.97290 | 0 | Pass |
| 512 | Automatic | Mixed | 0.99919 | 1.00377 | 0 | Pass |
