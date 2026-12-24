# W04 · Automatic placement at uncalibrated particle counts

**Automatic met the 10% recurring overhead limit in 10 of 14 cases.** In the other four it switched away from indexed CPU too early. Radial motion missed at 68, 84 and 88 particles. The spring network missed at 88. The largest paired median slowdown was 56.73% for 68-particle radial motion. The two-point calibration leaves Automatic unqualified across this range.

A [follow-up comparison](W04-PROFILE-RESULTS.md) used these seven sizes for training and tested a multi-point profile at ten fresh sizes per model. It passed all 60 recurring comparisons on that separate set.

## Placement and recurring costs

All times here cover 128 steps with a synchronized observation every 16 steps. The two projections come from the [original calibration](W04-GRAPH-RESULTS.md) at 64 and 512 particles. The [protocol](../verification/w04/HOLDOUT.md) fixed the models, seven new sizes, 19 paired rounds, run order and acceptance rule before collection. No holdout measurement entered either projection.

The fastest native path has the lowest median recurring time among direct CPU, indexed CPU and CUDA or mixed execution. The time columns show medians across complete runs. The last two columns use the largest one-sided upper bound across **all three** paired comparisons. The limit is 10% before rounding. A positive bound allows that much median overhead. A negative bound favors Automatic.

### Radial motion

| Particles | Projected CPU (ms) | Projected CUDA (ms) | Automatic | Fastest native | Native (ms) | Automatic (ms) | Largest upper bound on overhead | Result |
| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 48 | 48.15 | 63.57 | indexed CPU | indexed CPU | 23.62 | 23.59 | -0.07% | Pass |
| 68 | 73.60 | 73.06 | CUDA | indexed CPU | 48.32 | 75.72 | +69.30% | Unqualified |
| 84 | 100.28 | 83.01 | CUDA | indexed CPU | 74.72 | 94.71 | +27.60% | Unqualified |
| 88 | 107.83 | 85.82 | CUDA | indexed CPU | 81.91 | 98.98 | +21.31% | Unqualified |
| 128 | 202.62 | 121.16 | CUDA | CUDA | 158.57 | 158.56 | +0.01% | Pass |
| 320 | 1,146.33 | 472.93 | CUDA | CUDA | 685.94 | 685.94 | +1.28% | Pass |
| 544 | 3,269.66 | 1,264.41 | CUDA | CUDA | 1,193.28 | 1,191.75 | +0.49% | Pass |

At 68 particles the projection put CUDA ahead by just 0.54 ms. It overestimated native indexed CPU time by 25.28 ms. Native CUDA took 75.69 ms, close to Automatic at 75.72 ms. In 18 of 19 rounds Automatic was over 10% slower than indexed CPU. The same comparison missed the limit in 15 rounds at 84 particles and 17 rounds at 88. At these three sizes the upper bounds against native CUDA were all below 0.66%.

The [radial fit](verification/w04-graphs/radial/freeze.json) used a single diagnostic per path and size. At 64 particles required CPU took 271.2 ms in that diagnostic and 166.5 ms in the original scored median over 512 steps. The fitted CPU cost includes a fixed 178,653 ns per step, or 22.87 ms over the new horizon. That recurring term is distinct from setup. A large fixed term can shift the predicted switch earlier. Even at 320 particles, where the ranking was right, the projection understated native CUDA time by 213.01 ms.

### Persistent springs

| Particles | Projected CPU (ms) | Projected mixed (ms) | Automatic | Fastest native | Native (ms) | Automatic (ms) | Largest upper bound on overhead | Result |
| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 48 | 30.32 | 69.47 | indexed CPU | indexed CPU | 26.49 | 26.64 | +0.71% | Pass |
| 68 | 57.98 | 79.85 | indexed CPU | indexed CPU | 56.19 | 56.24 | +0.26% | Pass |
| 84 | 86.97 | 90.67 | indexed CPU | indexed CPU | 87.57 | 87.68 | +0.23% | Pass |
| 88 | 95.17 | 93.72 | mixed | indexed CPU | 96.36 | 108.04 | +12.37% | Unqualified |
| 128 | 198.18 | 131.95 | mixed | mixed | 174.57 | 174.65 | +0.23% | Pass |
| 320 | 1,223.64 | 510.01 | mixed | mixed | 750.13 | 761.70 | +1.53% | Pass |
| 544 | 3,530.94 | 1,358.12 | mixed | mixed | 1,279.02 | 1,273.73 | +0.15% | Pass |

At 88 particles the [network projection](verification/w04-graphs/network/freeze.json) put mixed execution ahead by 1.45 ms. Native mixed execution actually took 11.64 ms longer than native indexed CPU. Automatic exceeded the limit against indexed CPU in 17 of 19 rounds. The upper bound on its overhead against native mixed execution was 0.11%.

The planner prices one membership change and one impulse on every step. The table applies those same prices to the [declared bound and observed native traffic](../verification/w04/audit_holdout.py). Both columns are cost estimates. At 88 particles the conservative budget added 0.39 ms relative to the observed volumes. Substituting the lower charge would make mixed execution look even faster. This difference cannot explain why the projection underestimated the mixed time by 14.29 ms. The measurements do not isolate which part of mixed execution caused the error.

| Particles | Changed steps | Impulse steps | Bound at frozen prices (ms) | Observed traffic at frozen prices (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 34 | 34 | 0.634 | 0.357 |
| 68 | 40 | 40 | 0.877 | 0.517 |
| 84 | 51 | 51 | 1.072 | 0.686 |
| 88 | 54 | 54 | 1.120 | 0.733 |
| 128 | 80 | 80 | 1.606 | 1.245 |
| 320 | 86 | 86 | 3.940 | 3.162 |
| 544 | 81 | 81 | 6.662 | 5.189 |

## What the timings establish

**The placement decision accounts for the four misses.** All 14 comparisons with the native path corresponding to the selected provider passed, with an upper bound of at most 1.53% on median overhead. In 38 of 42 comparisons Automatic met the 10% limit. For both models indexed CPU had the lowest recurring median at 88 particles, while the accelerator path had the lowest at 128, 320 and 544. These samples leave the crossover within that gap unresolved. A revised cost model needs separate calibration data and another test on fresh sizes.

At 128 particles in the radial case, Automatic took 158.56 ms of repeated work against 176.39 ms for indexed CPU. Including setup and completion gave 413.93 ms and 176.40 ms respectively. The sustained performance criterion uses repeated work. A short run that pays for CUDA initialization once can have a different winner.

Each timed process starts from the same host inputs. Setup includes preparation, compilation, graph capture, upload where applicable and the initial observation. Repeated work includes all steps, searches, membership changes, transfers, synchronization and scheduled observations. Completion covers final readback and resource release. Startup of the process and writing the payload are excluded. Each column takes its own median. The total is the median of sums. Drift is the change in median recurring time from the first five samples to the last five, relative to the first five.

Within each round the ratio divides Automatic recurring time by native recurring time. The ordered 10th and 14th ratios give the paired median and upper bound, respectively. The latter gives 96.82% one-sided coverage for the median under independent continuous sampling. Pairing reuses observations across references. The bounds apply individually and carry no simultaneous coverage guarantee. All samples are retained.

Of 798 paired ratios, 67 exceeded 1.10. All occurred in the four comparisons above the threshold. At 84 particles the native indexed radial median rose 29.75% from the first five to the last five samples. The largest absolute network drift was 8.46% for the native mixed path at 68 particles. This variation limits the independence assumption. Sparse samples cannot identify individual causes.

The radial and network campaigns took 483.79 and 505.95 seconds respectively. The recorded monotonic clock resolution was 1 ns. At round boundaries one-minute system load ranged from 2.30 to 4.95, CPU package temperature from 53 to 62 °C and GPU temperature from 34 to 47 °C.

## Correctness and scope

Every one of the 1,204 invocations matched the first native direct CPU payload for its model and particle count bit for bit. These include 84 preflight, 56 warm-up and 1,064 scored processes. Checks include completed steps, physical time, kinetic energy at all nine observation points, final positions and velocities, and sampled lifetime IDs and issue counters for persistent springs. Replay recomputes final energy from the velocities, masses and 256-lane reduction order. The paths share numerical primitives. Agreement checks implementation consistency and provides no independent evidence of physical accuracy.

All three native network paths agreed on preflight counts. Every size exhibited formation, retirement, surviving links and competition. At 48 particles the paths recorded 21 formations and 18 retirements. At 544 particles they recorded 256 formations and 241 retirements. All subsequent native invocations reproduced their expected counts of changed steps and impulse updates.

The [measured revision](https://github.com/dingyisun0101/staged-physics/tree/29b17939567ab5da7891b41ca906d8a08ed931bf) uses the original locked compute and math dependencies, Rust 1.100.1 with native CPU instructions, one code generation unit and contraction disabled. A single caller on logical CPU 2 of an i9-13900KF used CUDA device 0, an RTX 4090 with driver 580.196.07 and NVRTC 12.4. Each sequential job had a ceiling of nine CPU equivalents and 8 GiB of host memory. The tests cover the specified periodic models, input families, cadence and hardware. Parallel CPU, other devices, different densities or step counts and different observations need separate evidence.

## Replay

The [radial receipt](verification/w04-holdout/radial/receipt.json) and [network receipt](verification/w04-holdout/network/receipt.json) contain every timer, provider, payload digest, execution order, telemetry record and a complete reference payload per size. The [radial](verification/w04-holdout/radial/limits.json) and [network](verification/w04-holdout/network/limits.json) resource records omit local shell paths and transient cgroup names.

Run the [offline audit](../verification/w04/audit_holdout.py) from the physics root. It verifies both original fits against the calibration archives, checks each placement and schedule, and regenerates the tables. It also checks ranks by counting exact cross-products. The optional raw check requires the original local output files and release executables.

```sh
python3 -B verification/w04/audit_holdout.py
python3 -B verification/w04/audit_holdout.py --raw target/w04-holdout
```

## Radial timings and comparisons

| Particles | Path | Setup (ms) | Recurring (ms) | Completion (ms) | Total (ms) | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 48 | Native direct CPU | 0.0042 | 42.956 | 0.0004 | 42.961 | -0.36% |
| 48 | Native indexed CPU | 0.0069 | 23.623 | 0.0003 | 23.629 | +0.53% |
| 48 | Native CUDA | 210.4169 | 51.702 | 45.6073 | 306.796 | +0.28% |
| 48 | Automatic → CPU | 0.0344 | 23.588 | 0.0022 | 23.620 | -0.28% |
| 68 | Native direct CPU | 0.0042 | 86.523 | 0.0005 | 86.530 | +0.14% |
| 68 | Native indexed CPU | 0.0077 | 48.324 | 0.0005 | 48.332 | +0.96% |
| 68 | Native CUDA | 209.5380 | 75.689 | 44.1476 | 330.079 | +0.31% |
| 68 | Automatic → CUDA | 212.6982 | 75.718 | 45.1816 | 335.985 | +0.58% |
| 84 | Native direct CPU | 0.0049 | 132.648 | 0.0006 | 132.653 | +1.66% |
| 84 | Native indexed CPU | 0.0083 | 74.725 | 0.0006 | 74.734 | +29.75% |
| 84 | Native CUDA | 207.1499 | 94.712 | 44.3989 | 347.383 | +0.27% |
| 84 | Automatic → CUDA | 212.7328 | 94.714 | 45.2276 | 352.074 | +0.01% |
| 88 | Native direct CPU | 0.0056 | 146.029 | 0.0009 | 146.034 | -0.76% |
| 88 | Native indexed CPU | 0.0079 | 81.911 | 0.0006 | 81.919 | -0.09% |
| 88 | Native CUDA | 207.4144 | 98.971 | 44.2162 | 351.474 | +0.28% |
| 88 | Automatic → CUDA | 209.1518 | 98.981 | 43.9865 | 352.645 | -0.20% |
| 128 | Native direct CPU | 0.0063 | 308.117 | 0.0008 | 308.123 | +0.34% |
| 128 | Native indexed CPU | 0.0093 | 176.394 | 0.0007 | 176.404 | +0.03% |
| 128 | Native CUDA | 208.2175 | 158.569 | 44.4158 | 412.468 | +0.27% |
| 128 | Automatic → CUDA | 210.6386 | 158.564 | 44.6759 | 413.927 | +0.26% |
| 320 | Native direct CPU | 0.0124 | 1,934.465 | 0.0009 | 1,934.480 | -0.43% |
| 320 | Native indexed CPU | 0.0166 | 1,131.193 | 0.0009 | 1,131.213 | -0.29% |
| 320 | Native CUDA | 208.4345 | 685.937 | 45.2393 | 939.703 | +1.17% |
| 320 | Automatic → CUDA | 217.9049 | 685.943 | 44.2220 | 949.186 | +0.20% |
| 544 | Native direct CPU | 0.0220 | 5,619.332 | 0.0011 | 5,619.352 | -0.40% |
| 544 | Native indexed CPU | 0.0252 | 3,289.634 | 0.0011 | 3,289.659 | +0.12% |
| 544 | Native CUDA | 251.1098 | 1,193.280 | 44.7115 | 1,490.552 | +0.81% |
| 544 | Automatic → CUDA | 255.1650 | 1,191.746 | 44.5779 | 1,491.767 | -0.97% |

| Particles | Policy | Reference | Median ratio | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 48 | Automatic | Native direct CPU | 0.54909 | 0.55170 | Pass |
| 48 | Automatic | Native indexed CPU | 0.99728 | 0.99926 | Pass |
| 48 | Automatic | Native CUDA | 0.45556 | 0.45631 | Pass |
| 68 | Automatic | Native direct CPU | 0.87822 | 0.93260 | Pass |
| 68 | Automatic | Native indexed CPU | 1.56734 | 1.69299 | Unqualified |
| 68 | Automatic | Native CUDA | 1.00013 | 1.00654 | Pass |
| 84 | Automatic | Native direct CPU | 0.71477 | 0.72395 | Pass |
| 84 | Automatic | Native indexed CPU | 1.26768 | 1.27603 | Unqualified |
| 84 | Automatic | Native CUDA | 1.00003 | 1.00344 | Pass |
| 88 | Automatic | Native direct CPU | 0.67748 | 0.68064 | Pass |
| 88 | Automatic | Native indexed CPU | 1.20947 | 1.21306 | Unqualified |
| 88 | Automatic | Native CUDA | 1.00009 | 1.00021 | Pass |
| 128 | Automatic | Native direct CPU | 0.51466 | 0.51580 | Pass |
| 128 | Automatic | Native indexed CPU | 0.89892 | 0.90101 | Pass |
| 128 | Automatic | Native CUDA | 0.99992 | 1.00014 | Pass |
| 320 | Automatic | Native direct CPU | 0.35565 | 0.35924 | Pass |
| 320 | Automatic | Native indexed CPU | 0.60954 | 0.61674 | Pass |
| 320 | Automatic | Native CUDA | 0.99999 | 1.01283 | Pass |
| 544 | Automatic | Native direct CPU | 0.21222 | 0.21382 | Pass |
| 544 | Automatic | Native indexed CPU | 0.36208 | 0.36465 | Pass |
| 544 | Automatic | Native CUDA | 1.00127 | 1.00488 | Pass |

## Network timings and comparisons

| Particles | Path | Setup (ms) | Recurring (ms) | Completion (ms) | Total (ms) | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 48 | Native direct CPU | 0.0151 | 45.905 | 0.0011 | 45.920 | +0.19% |
| 48 | Native indexed CPU | 0.0150 | 26.491 | 0.0010 | 26.506 | -0.18% |
| 48 | Native mixed | 235.1788 | 56.194 | 44.9587 | 336.779 | +0.63% |
| 48 | Automatic → CPU | 0.0511 | 26.644 | 0.0050 | 26.703 | -0.16% |
| 68 | Native direct CPU | 0.0161 | 95.637 | 0.0012 | 95.653 | -0.20% |
| 68 | Native indexed CPU | 0.0179 | 56.189 | 0.0011 | 56.211 | -0.10% |
| 68 | Native mixed | 236.3840 | 83.364 | 46.4127 | 370.351 | +8.46% |
| 68 | Automatic → CPU | 0.0491 | 56.239 | 0.0056 | 56.295 | -0.27% |
| 84 | Native direct CPU | 0.0207 | 149.638 | 0.0014 | 149.657 | -0.46% |
| 84 | Native indexed CPU | 0.0191 | 87.570 | 0.0012 | 87.588 | -0.16% |
| 84 | Native mixed | 232.6337 | 103.148 | 45.5313 | 381.272 | -0.01% |
| 84 | Automatic → CPU | 0.0521 | 87.680 | 0.0064 | 87.730 | -0.18% |
| 88 | Native direct CPU | 0.0196 | 165.083 | 0.0013 | 165.103 | +0.15% |
| 88 | Native indexed CPU | 0.0225 | 96.364 | 0.0013 | 96.386 | +0.15% |
| 88 | Native mixed | 234.0833 | 108.007 | 44.5621 | 387.511 | -0.68% |
| 88 | Automatic → mixed | 233.2547 | 108.039 | 44.2967 | 386.504 | -0.02% |
| 128 | Native direct CPU | 0.0241 | 362.034 | 0.0014 | 362.060 | -0.45% |
| 128 | Native indexed CPU | 0.0263 | 208.079 | 0.0013 | 208.107 | +0.19% |
| 128 | Native mixed | 234.3314 | 174.570 | 44.3725 | 454.138 | -0.18% |
| 128 | Automatic → mixed | 235.4066 | 174.653 | 44.3651 | 454.111 | +1.37% |
| 320 | Native direct CPU | 0.0413 | 2,181.941 | 0.0016 | 2,181.988 | -0.20% |
| 320 | Native indexed CPU | 0.0425 | 1,264.972 | 0.0017 | 1,265.014 | +0.16% |
| 320 | Native mixed | 238.2966 | 750.134 | 45.2688 | 1,037.095 | -0.61% |
| 320 | Automatic → mixed | 269.8696 | 761.698 | 44.6745 | 1,082.473 | -0.35% |
| 544 | Native direct CPU | 0.0543 | 6,113.159 | 0.0017 | 6,113.213 | -0.59% |
| 544 | Native indexed CPU | 0.0548 | 3,488.558 | 0.0019 | 3,488.618 | +0.11% |
| 544 | Native mixed | 275.0419 | 1,279.022 | 44.6507 | 1,601.032 | -0.29% |
| 544 | Automatic → mixed | 279.1976 | 1,273.728 | 44.6199 | 1,602.981 | -0.31% |

| Particles | Policy | Reference | Median ratio | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 48 | Automatic | Native direct CPU | 0.58058 | 0.58248 | Pass |
| 48 | Automatic | Native indexed CPU | 1.00647 | 1.00713 | Pass |
| 48 | Automatic | Native mixed | 0.47421 | 0.47578 | Pass |
| 68 | Automatic | Native direct CPU | 0.58791 | 0.58832 | Pass |
| 68 | Automatic | Native indexed CPU | 1.00021 | 1.00263 | Pass |
| 68 | Automatic | Native mixed | 0.67308 | 0.67556 | Pass |
| 84 | Automatic | Native direct CPU | 0.58615 | 0.58705 | Pass |
| 84 | Automatic | Native indexed CPU | 1.00077 | 1.00227 | Pass |
| 84 | Automatic | Native mixed | 0.84927 | 0.85055 | Pass |
| 88 | Automatic | Native direct CPU | 0.65536 | 0.65704 | Pass |
| 88 | Automatic | Native indexed CPU | 1.12251 | 1.12372 | Unqualified |
| 88 | Automatic | Native mixed | 1.00030 | 1.00113 | Pass |
| 128 | Automatic | Native direct CPU | 0.48291 | 0.48656 | Pass |
| 128 | Automatic | Native indexed CPU | 0.84115 | 0.84308 | Pass |
| 128 | Automatic | Native mixed | 1.00044 | 1.00225 | Pass |
| 320 | Automatic | Native direct CPU | 0.34860 | 0.35117 | Pass |
| 320 | Automatic | Native indexed CPU | 0.60155 | 0.60459 | Pass |
| 320 | Automatic | Native mixed | 1.00572 | 1.01526 | Pass |
| 544 | Automatic | Native direct CPU | 0.20906 | 0.20987 | Pass |
| 544 | Automatic | Native indexed CPU | 0.36573 | 0.36678 | Pass |
| 544 | Automatic | Native mixed | 0.99900 | 1.00153 | Pass |
