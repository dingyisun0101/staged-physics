# W04 · Sustained particle performance with CUDA graphs

**All 24 comparisons passed the 10% limit on median recurring overhead.** The largest one-sided upper bound was **1.38%** for required CPU execution of the 512-particle spring network versus native indexed CPU. Automatic selected the device of the fastest measured native path in all four cases. Its highest upper bound against that path was **0.95%**.

| Workload | Particles | Automatic placement | Setup (ms) | Recurring (ms) | Fastest native recurring (ms) | Upper bound on median overhead |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Radial | 64 | Indexed CPU | 0.034 | 166.544 | 166.030 | 0.44% |
| Radial | 512 | CUDA | 258.429 | 1,119.545 | 1,120.542 | 0.92% |
| Persistent springs | 64 | Indexed CPU | 0.054 | 206.423 | 204.607 | 0.95% |
| Persistent springs | 512 | Mixed CUDA and CPU | 266.569 | 1,197.185 | 1,203.781 | 0.06% |

At 512 particles, setup and teardown brought the median Automatic totals to 1,425.8 ms for radial motion and 1,516.5 ms for persistent springs. Both stayed below native indexed CPU totals of 2,901.9 and 3,099.0 ms, respectively. At 64 particles the CPU was already faster during stepping.

Both sizes also supplied the calibration data. A [separate test at seven new sizes](W04-HOLDOUT-RESULTS.md) held those estimates fixed. Automatic missed the recurring limit in four of the 14 new cases.

## What the comparison isolates

The [measured revision](https://github.com/dingyisun0101/staged-physics/tree/68b11064c61154b5a982721a31ff7356700cb5c5) gives both the [native](../verification/w04/src/resident.rs) and [staged](../src/cuda_particles.rs) particle drivers their own graphs for one RK4 step, kinetic reduction and, for the network, applying a nonzero impulse. Native execution calls the kernels without staged dispatch. Both drivers use the same arithmetic and synchronize at the same boundaries. Shared arithmetic limits what agreement says about model accuracy.

Each workload runs six strategies at two sizes. At 64 particles the run takes 512 steps. At 512 particles it takes 128. Every 16 steps the run reads kinetic energy and, for the network, the lifetime table and issue counter. The native CPU references use direct and indexed search. Staged CPU uses the index. Mixed execution solves membership on the CPU at every step while motion remains on CUDA. Only the radial model supports a wholly resident GPU path.

The [protocol](../verification/w04/GRAPH-PERFORMANCE.md) separates initial input construction, planning, compilation, graph capture, uploads and initial observation from repeated work. Recurring time includes all kernel launches, selection, synchronization, transfers and scheduled observations. Completion includes final field readback and releasing resources. Process startup and file serialization are outside the timers. These runs address overhead relative to matched native execution. The earlier [radial](W04-RESULTS.md) and [network](W04-NETWORK-RESULTS.md) trials used different builds and provide no paired estimate of the speed change caused by graph capture alone.

## How to read the tables

Each wall time is the median of 19 fresh processes in milliseconds. The total column takes the median of per-process totals, so the other three medians need not sum to it. Drift is the relative change from the median of the first five recurring times to the median of the last five. Within qualification the first run of each path at each size is excluded as a warm-up.

The ratios pair staged and native recurring time within each round. Sort the 19 ratios. The 10th gives the median and the 14th the upper bound. Under independent continuous sampling this gives 96.82% one-sided coverage for the median. Each comparison must meet the 1.10 ceiling using exact ratios before rounding. The comparisons reuse samples, so individual bounds carry no simultaneous coverage guarantee.

## Radial motion

| Particles | Path | Setup (ms) | Recurring (ms) | Completion (ms) | Total (ms) | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Native direct CPU | 0.0045 | 306.046 | 0.0006 | 306.050 | -0.26% |
| 64 | Native indexed CPU | 0.0067 | 166.030 | 0.0004 | 166.038 | -0.05% |
| 64 | Native CUDA | 214.2240 | 283.694 | 44.9534 | 545.645 | -0.23% |
| 64 | Required CPU | 0.0379 | 166.493 | 0.0056 | 166.541 | -1.05% |
| 64 | Required GPU | 219.1512 | 283.743 | 45.1439 | 548.209 | +0.03% |
| 64 | Automatic → CPU | 0.0343 | 166.544 | 0.0055 | 166.588 | -0.12% |
| 512 | Native direct CPU | 0.0225 | 4,949.937 | 0.0010 | 4,949.958 | -1.53% |
| 512 | Native indexed CPU | 0.0256 | 2,901.870 | 0.0010 | 2,901.893 | -0.09% |
| 512 | Native CUDA | 262.1184 | 1,120.542 | 44.7546 | 1,426.033 | -0.72% |
| 512 | Required CPU | 0.0658 | 2,903.658 | 0.0144 | 2,903.747 | -2.63% |
| 512 | Required GPU | 240.1273 | 1,117.253 | 44.7001 | 1,418.232 | -0.01% |
| 512 | Automatic → CUDA | 258.4288 | 1,119.545 | 44.9393 | 1,425.815 | +0.63% |

| Particles | Staged | Reference | Median ratio | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 64 | Required CPU | Native direct CPU | 0.54456 | 0.54739 | Pass |
| 64 | Required CPU | Native indexed CPU | 1.00203 | 1.00362 | Pass |
| 64 | Required GPU | Native CUDA | 1.00004 | 1.00116 | Pass |
| 64 | Automatic | Native direct CPU | 0.54466 | 0.54682 | Pass |
| 64 | Automatic | Native indexed CPU | 1.00323 | 1.00444 | Pass |
| 64 | Automatic | Native CUDA | 0.58678 | 0.58720 | Pass |
| 512 | Required CPU | Native direct CPU | 0.58661 | 0.58950 | Pass |
| 512 | Required CPU | Native indexed CPU | 1.00151 | 1.00477 | Pass |
| 512 | Required GPU | Native CUDA | 1.00048 | 1.00337 | Pass |
| 512 | Automatic | Native direct CPU | 0.22483 | 0.22709 | Pass |
| 512 | Automatic | Native indexed CPU | 0.38495 | 0.38600 | Pass |
| 512 | Automatic | Native CUDA | 0.99995 | 1.00917 | Pass |

## Persistent springs

| Particles | Path | Setup (ms) | Recurring (ms) | Completion (ms) | Total (ms) | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Native direct CPU | 0.0166 | 353.988 | 0.0014 | 354.007 | +0.09% |
| 64 | Native indexed CPU | 0.0172 | 204.607 | 0.0011 | 204.625 | -0.03% |
| 64 | Native mixed | 235.4025 | 307.814 | 44.5588 | 589.026 | +0.26% |
| 64 | Required CPU | 0.0532 | 206.651 | 0.0046 | 206.705 | +0.06% |
| 64 | Required mixed | 236.9962 | 308.138 | 44.3461 | 590.770 | -0.19% |
| 64 | Automatic → CPU | 0.0536 | 206.423 | 0.0045 | 206.477 | -0.96% |
| 512 | Native direct CPU | 0.0510 | 5,437.171 | 0.0016 | 5,437.230 | +0.25% |
| 512 | Native indexed CPU | 0.0523 | 3,098.936 | 0.0017 | 3,098.989 | -0.05% |
| 512 | Native mixed | 275.5450 | 1,203.781 | 44.3491 | 1,531.618 | -0.45% |
| 512 | Required CPU | 0.0973 | 3,135.944 | 0.0117 | 3,136.066 | +0.14% |
| 512 | Required mixed | 239.9728 | 1,194.684 | 44.3602 | 1,478.653 | -0.07% |
| 512 | Automatic → mixed | 266.5693 | 1,197.185 | 44.4585 | 1,516.495 | +0.88% |

| Particles | Staged | Reference | Median ratio | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 64 | Required CPU | Native direct CPU | 0.58327 | 0.58442 | Pass |
| 64 | Required CPU | Native indexed CPU | 1.00853 | 1.01044 | Pass |
| 64 | Required mixed | Native mixed | 1.00056 | 1.00089 | Pass |
| 64 | Automatic | Native direct CPU | 0.58320 | 0.58356 | Pass |
| 64 | Automatic | Native indexed CPU | 1.00896 | 1.00952 | Pass |
| 64 | Automatic | Native mixed | 0.67036 | 0.67122 | Pass |
| 512 | Required CPU | Native direct CPU | 0.57699 | 0.57761 | Pass |
| 512 | Required CPU | Native indexed CPU | 1.01187 | 1.01381 | Pass |
| 512 | Required mixed | Native mixed | 0.99860 | 1.00665 | Pass |
| 512 | Automatic | Native direct CPU | 0.22053 | 0.22189 | Pass |
| 512 | Automatic | Native indexed CPU | 0.38600 | 0.38883 | Pass |
| 512 | Automatic | Native mixed | 0.99917 | 1.00059 | Pass |

## Calibration and numerical checks

One excluded [radial diagnostic](verification/w04-graphs/radial/diagnostics.json) supplied the [radial fit](verification/w04-graphs/radial/freeze.json). At 64 particles, the diagnostic required CPU time was 271.2 ms. The scored median was 166.5 ms. The fit still ranked CPU first. Treat these estimates as local placement inputs. They do not establish the crossover at unmeasured sizes.

Three excluded [network diagnostics](verification/w04-graphs/network/diagnostics.json) supplied the [network fit](verification/w04-graphs/network/freeze.json). The transfer prices were 2,357 ps per downloaded byte, 2,201 ps per uploaded byte and 185 ns per synchronization. The fit subtracts estimated traffic from mixed time before charging the declared upper bound. Each diagnostic counted 106 formations, 104 retirements and 9 contested quartets at 64 particles. At 512 it counted 244 formations, 232 retirements and 68 contested quartets. Changed steps required impulses 161 and 83 times respectively.

All **528 invocations** matched the respective earlier archived numerical payloads bit for bit. They comprised 48 diagnostic runs, 24 warm-ups and 456 scored runs. The checks covered all scheduled energies and network lifetimes, issue counters, completed step counts, clocks, final positions and velocities. The audit also recomputed the final kinetic energy from the velocities and declared masses with the same 256-lane reduction order.

## Environment and limits

One caller was pinned to logical CPU 2 of an Intel Core i9-13900KF. CUDA device 0 was an RTX 4090 with driver 580.196.07 and NVRTC 12.4. The release build used Rust 1.100.1 with native CPU instructions, one code generation unit and contraction disabled. The lockfile pins [compute](https://github.com/dingyisun0101/staged-compute/tree/7e56812c4f7540bc884c779c924c87c90689c3d8) and [math](https://github.com/dingyisun0101/staged-math/tree/91cfee31a35cf6789be6a108dfaf161725cf4e7f). Each bounded job had a nine-CPU-equivalent ceiling and 8 GiB of host RAM. The measurements ran sequentially.

Including diagnostics, the two campaigns took 374.53 s and 443.41 s, or 13 min 38 s combined. The recorded monotonic clock resolution was 1 ns. Round-boundary samples showed one-minute system load between 1.58 and 12.35, CPU package temperatures between 52 and 61 °C and GPU temperatures between 33 and 45 °C. The largest absolute change between early and late median recurring times was 2.63%. Sparse readings cannot establish whether other load, temperature or frequency changes caused any individual delay.

**Individual runs varied more than the medians.** Seven of 456 paired ratios exceeded 1.10. Four occurred for required CPU versus indexed CPU in the 512-particle radial case, including a ratio of 1.476 in round eight. One Automatic ratio exceeded 1.10, at 64 particles in radial round three against indexed CPU. Every sample remains in the analysis. The acceptance rule concerns the median. These measurements give no worst-case latency guarantee.

These results cover the two specified models on two calibration sizes with one CPU caller and one GPU. They leave parallel CPU placement, other devices, different observation cadences and other particle densities open.

## Replay

The [radial receipt](verification/w04-graphs/radial/qualification.json) and [network receipt](verification/w04-graphs/network/qualification.json) retain every wall timer, provider, output digest, execution order, telemetry sample and one full payload per size. The [radial](verification/w04-graphs/radial/limits.json) and [network](verification/w04-graphs/network/limits.json) resource records list the diagnostics in acquisition order followed by qualification. They omit local shell paths and transient cgroup names.

Run the [offline audit](../verification/w04/audit_graphs.py) from the physics repository. It reconstructs both fits and schedules, recomputes paired ratios, checks ranks and acceptance by counting, and recomputes final kinetic energies. The optional raw check also compares every original payload file and both executable hashes.

```sh
python3 -B verification/w04/audit_graphs.py
python3 -B verification/w04/audit_graphs.py --raw target/w04-graphs
```
