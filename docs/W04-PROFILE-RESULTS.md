# W04 · Automatic placement with multi-point profiles

**Automatic met the 10% limit in all 60 comparisons at 20 fresh model and size combinations.** It selected the path with the lowest native recurring median in 19 cases. The exception was radial motion at 112 particles, where the one-sided upper bound on median overhead was 3.71%. This was the largest bound across both models.

## What changed

The [two-point comparison](W04-HOLDOUT-RESULTS.md) found four early accelerator choices among 14 cases. Its seven sizes per model now supply the [radial](../verification/w04/profiles/radial.json) and [network](../verification/w04/profiles/network.json) profiles. The [fixed validation protocol](../verification/w04/PROFILES.md) reserves ten different particle counts per model. All cases start from host inputs, advance 128 steps and observe initially and every 16 steps.

The [planner](https://github.com/dingyisun0101/staged-compute/blob/274eccffbcd0ebd500a2a8b11142d29f0ff930bc/src/profile.rs) interpolates total recurring picoseconds per step between adjacent points using the work count $n^2$. For mixed execution the calibration subtracts the price of observed traffic before normalizing each point. The planner adds the declared traffic bound after interpolation. It compares the two totals once at preparation. Device selection is fixed throughout the run. The profiles preserve the existing operation declarations and require no setup trials.

At the seven original sizes per model, a separate check of the prepared plans reproduced all 14 archived numerical payloads. The four previous misses now select indexed CPU. These training checks establish agreement with the recorded cases. Their timings are excluded from validation.

## Placement on fresh sizes

Projected times scale the prepared plan's reported costs to 128 steps. The two measured time columns give medians for the native strategy with the lowest recurring median and for Automatic. Native candidates are direct CPU, indexed CPU and either resident CUDA or mixed CUDA and CPU. The final bound is the largest across all three native comparisons. Every bound must stay at or below 10% before rounding.

### Radial motion

| Particles | Projected CPU (ms) | Projected CUDA (ms) | Automatic | Fastest native | Native (ms) | Automatic (ms) | Largest upper bound on overhead | Result |
| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 56 | 32.48 | 60.30 | indexed CPU | indexed CPU | 32.48 | 32.63 | +0.54% | Pass |
| 76 | 60.83 | 84.70 | indexed CPU | indexed CPU | 60.56 | 60.81 | +0.53% | Pass |
| 92 | 89.78 | 103.94 | indexed CPU | indexed CPU | 90.28 | 90.82 | +0.68% | Pass |
| 96 | 98.01 | 109.12 | indexed CPU | indexed CPU | 98.51 | 98.90 | +0.52% | Pass |
| 100 | 106.58 | 114.53 | indexed CPU | indexed CPU | 106.44 | 106.97 | +0.62% | Pass |
| 108 | 124.78 | 126.01 | indexed CPU | indexed CPU | 125.31 | 125.74 | +0.59% | Pass |
| 112 | 134.40 | 132.08 | CUDA | indexed CPU | 134.33 | 138.71 | +3.71% | Pass |
| 120 | 154.70 | 144.88 | CUDA | CUDA | 149.11 | 148.80 | +0.01% | Pass |
| 192 | 403.73 | 284.13 | CUDA | CUDA | 322.01 | 321.96 | +0.19% | Pass |
| 352 | 1,371.02 | 742.31 | CUDA | CUDA | 756.14 | 756.62 | +1.92% | Pass |

At 112 particles the projection favored CUDA by 2.32 ms. Indexed CPU actually took 134.33 ms against 139.08 ms for native CUDA. Automatic took 138.71 ms. Its paired median overhead against indexed CPU was 3.31% and its upper bound was 3.71%. CUDA had the faster native median at 120 particles.

### Persistent springs

| Particles | Projected CPU (ms) | Projected mixed (ms) | Automatic | Fastest native | Native (ms) | Automatic (ms) | Largest upper bound on overhead | Result |
| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| 56 | 37.14 | 66.25 | indexed CPU | indexed CPU | 37.17 | 37.42 | +1.20% | Pass |
| 76 | 71.05 | 93.11 | indexed CPU | indexed CPU | 71.35 | 71.74 | +0.69% | Pass |
| 92 | 105.67 | 113.95 | indexed CPU | indexed CPU | 105.43 | 105.93 | +0.61% | Pass |
| 96 | 115.40 | 119.75 | indexed CPU | indexed CPU | 115.07 | 115.70 | +0.63% | Pass |
| 100 | 125.53 | 125.79 | indexed CPU | indexed CPU | 125.51 | 126.03 | +0.50% | Pass |
| 108 | 147.05 | 138.61 | mixed | mixed | 146.19 | 146.47 | +0.23% | Pass |
| 112 | 158.43 | 145.38 | mixed | mixed | 152.11 | 152.30 | +0.02% | Pass |
| 120 | 182.43 | 159.67 | mixed | mixed | 163.92 | 163.96 | +0.12% | Pass |
| 192 | 459.72 | 312.29 | mixed | mixed | 349.22 | 349.65 | +0.12% | Pass |
| 352 | 1,512.04 | 809.84 | mixed | mixed | 832.94 | 835.44 | +1.45% | Pass |

For persistent springs, Automatic selected indexed CPU through 100 particles and mixed execution at all tested sizes from 108 upward. All ten decisions agreed with the lowest native recurring median. At 108 particles native mixed execution took 146.19 ms and indexed CPU took 147.35 ms. The largest upper bound on network overhead was 1.45% at 352 particles.

## Scope of the result

The profiles produced competitive choices even where their absolute timing estimates were less accurate. At 192 particles the predicted CUDA duration for radial motion was 284.13 ms against 322.01 ms measured for native CUDA, an underestimate of 11.76%. The corresponding mixed network estimate of 312.29 ms was 10.57% below the native 349.22 ms. Both paths were faster than indexed CPU. Use these profiles to rank the tested strategies. The overhead criterion gives no accuracy guarantee for a wall-time forecast.

Setup includes profile construction, planning, compilation, graph capture, initial uploads where needed and the initial observation. Recurring time includes repeated searches, motion, selection, exchanges and synchronized observations. Completion includes final readback and teardown. Command-line parsing and serialization are outside the timers. Each column gives a separate median. Total is the median of the per-process sums.

At 192 radial particles Automatic took 321.96 ms of recurring work versus 404.96 ms on indexed CPU. The median Automatic total was 573.51 ms including 207.01 ms of setup and 43.85 ms of completion. The placement criterion targets sustained execution. A short simulation can finish sooner on CPU.

### Evidence and limits

The 19 timed rounds use fresh processes and shuffled paths within each model and size. Each ratio divides Automatic recurring time by the corresponding native time in that round. The 10th and 14th ordered ratios give the median and one-sided upper bound. Coverage is 96.82% for each median under independent continuous sampling. The bounds share samples and give no simultaneous guarantee. Drift compares the last five recurring times with the first five using the relative change in medians. No sample was removed.

Four of 1,140 individual ratios exceeded 1.10, all in the network comparison. Two were against indexed CPU at 56 and 76 particles. The others were against native mixed execution at 96 and 100 particles in round 1. The largest ratio was 1.567 at 96 particles, where Automatic and native indexed CPU both took about 185 ms while native mixed execution took 118 ms. The criterion concerns median overhead. Individual runs can be substantially slower.

The radial and network campaigns took 336.36 and 392.16 seconds. The largest absolute drift was 1.02% for radial and 3.70% for network execution. At round boundaries, one-minute system load ranged from 1.38 to 6.25, CPU package temperature from 53 to 62 °C and GPU temperature from 35 to 51 °C. Sparse readings cannot identify the causes of individual delays. The reported monotonic clock resolution was 1 ns.

Each of the 1,720 validation invocations matched the first native direct CPU payload for its model and size bit for bit. The 120 preflight and 80 warm-up processes are excluded from the 1,520 scored runs. Every preflight included all six native and staged paths. Checks cover completed steps, physical time, nine kinetic energies, final positions and velocities, and all sampled network lifetime IDs and issue counters. Native network paths had to agree on formation, retirement, survival and competition in preflight and on changed and impulse steps throughout. Agreement with shared numerical primitives establishes consistency, with physical accuracy outside this test.

The [measured revision](https://github.com/dingyisun0101/staged-physics/tree/aab10d46e41c1145231cc6d468b1bae486c9f9f2) pins [compute](https://github.com/dingyisun0101/staged-compute/tree/274eccffbcd0ebd500a2a8b11142d29f0ff930bc) through [math](https://github.com/dingyisun0101/staged-math/tree/0210ca9e37540f38049f4a7f3539b101d3b04deb). The release build used Rust 1.100.1, native CPU instructions, one code generation unit and contraction disabled. One caller ran on logical CPU 2 of an Intel Core i9-13900KF. CUDA device 0 was an RTX 4090 with driver 580.196.07 and NVRTC 12.4. Each sequential campaign had a ceiling of nine CPU equivalents and 8 GiB of host RAM.

These results cover interpolation within one resource grant, two specified periodic models, their input families and the stated observation cadence. Worker counts, other devices, different densities and other workloads need their own calibration and validation. The earlier and current scored sets differ, so comparison of their pass counts cannot quantify a paired speedup.

## Replay

The [radial](verification/w04-profile/radial/receipt.json) and [network](verification/w04-profile/network/receipt.json) receipts retain every timer, provider, reported projection, payload digest, telemetry sample and one full reference payload per size. The [radial](verification/w04-profile/radial/limits.json) and [network](verification/w04-profile/network/limits.json) resource records omit local paths and transient cgroup names.

From the physics root, run the [offline audit](../verification/w04/audit_profiles.py). It reconstructs the profiles from the prior archives, computes expected picoseconds using rational arithmetic, checks the observed choices, verifies numerical and schedule records and regenerates the tables. Independent rank checks use exact comparisons. The optional raw check also requires the original binaries and all local payload files.

```sh
python3 -B verification/w04/audit_profiles.py
python3 -B verification/w04/audit_profiles.py --raw target/w04-profile
```

## Radial timings and comparisons

| Particles | Path | Setup (ms) | Recurring (ms) | Completion (ms) | Total (ms) | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 56 | Native direct CPU | 0.0030 | 58.391 | 0.0003 | 58.395 | -1.02% |
| 56 | Native indexed CPU | 0.0047 | 32.476 | 0.0003 | 32.481 | -0.21% |
| 56 | Native CUDA | 204.8588 | 59.877 | 43.8854 | 308.546 | +0.57% |
| 56 | Automatic → CPU | 0.0307 | 32.626 | 0.0035 | 32.667 | -0.19% |
| 76 | Native direct CPU | 0.0038 | 107.911 | 0.0006 | 107.917 | -0.84% |
| 76 | Native indexed CPU | 0.0052 | 60.560 | 0.0004 | 60.565 | -0.27% |
| 76 | Native CUDA | 206.3642 | 85.965 | 44.3665 | 335.758 | -0.10% |
| 76 | Automatic → CPU | 0.0319 | 60.807 | 0.0040 | 60.853 | +0.10% |
| 92 | Native direct CPU | 0.0043 | 158.516 | 0.0006 | 158.522 | -0.54% |
| 92 | Native indexed CPU | 0.0057 | 90.278 | 0.0005 | 90.283 | -0.45% |
| 92 | Native CUDA | 204.0046 | 103.564 | 44.9242 | 353.408 | +0.75% |
| 92 | Automatic → CPU | 0.0352 | 90.818 | 0.0047 | 90.854 | -0.22% |
| 96 | Native direct CPU | 0.0042 | 173.097 | 0.0007 | 173.102 | -0.48% |
| 96 | Native indexed CPU | 0.0065 | 98.510 | 0.0004 | 98.517 | +0.32% |
| 96 | Native CUDA | 208.1902 | 107.623 | 45.8587 | 362.252 | +0.27% |
| 96 | Automatic → CPU | 0.0359 | 98.900 | 0.0045 | 98.947 | -0.56% |
| 100 | Native direct CPU | 0.0039 | 187.246 | 0.0006 | 187.252 | -0.27% |
| 100 | Native indexed CPU | 0.0064 | 106.444 | 0.0006 | 106.451 | -0.27% |
| 100 | Native CUDA | 206.1196 | 121.676 | 44.1809 | 372.444 | +0.25% |
| 100 | Automatic → CPU | 0.0373 | 106.974 | 0.0046 | 107.015 | -0.33% |
| 108 | Native direct CPU | 0.0041 | 218.423 | 0.0006 | 218.428 | -0.73% |
| 108 | Native indexed CPU | 0.0066 | 125.310 | 0.0006 | 125.316 | -0.34% |
| 108 | Native CUDA | 207.9433 | 133.849 | 44.6873 | 386.463 | +0.27% |
| 108 | Automatic → CPU | 0.0374 | 125.745 | 0.0048 | 125.790 | -0.51% |
| 112 | Native direct CPU | 0.0049 | 235.300 | 0.0007 | 235.306 | -0.65% |
| 112 | Native indexed CPU | 0.0074 | 134.334 | 0.0008 | 134.342 | -0.32% |
| 112 | Native CUDA | 205.7499 | 139.076 | 44.2094 | 388.497 | +0.27% |
| 112 | Automatic → CUDA | 206.8445 | 138.706 | 44.1601 | 390.202 | +0.26% |
| 120 | Native direct CPU | 0.0059 | 270.104 | 0.0009 | 270.108 | -0.68% |
| 120 | Native indexed CPU | 0.0070 | 154.811 | 0.0006 | 154.819 | -0.41% |
| 120 | Native CUDA | 205.1222 | 149.113 | 44.4719 | 398.775 | +0.26% |
| 120 | Automatic → CUDA | 208.5144 | 148.797 | 44.3655 | 402.097 | +0.26% |
| 192 | Native direct CPU | 0.0081 | 693.021 | 0.0009 | 693.027 | +0.77% |
| 192 | Native indexed CPU | 0.0100 | 404.960 | 0.0008 | 404.973 | -0.66% |
| 192 | Native CUDA | 204.1217 | 322.010 | 44.1731 | 571.163 | +0.26% |
| 192 | Automatic → CUDA | 207.0062 | 321.956 | 43.8473 | 573.512 | +0.42% |
| 352 | Native direct CPU | 0.0143 | 2,337.003 | 0.0011 | 2,337.019 | -0.43% |
| 352 | Native indexed CPU | 0.0188 | 1,378.667 | 0.0009 | 1,378.687 | -0.79% |
| 352 | Native CUDA | 210.2489 | 756.138 | 44.4886 | 1,012.904 | +0.24% |
| 352 | Automatic → CUDA | 213.2871 | 756.618 | 44.7641 | 1,027.518 | +0.69% |

| Particles | Policy | Reference | Median ratio | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 56 | Automatic | Native direct CPU | 0.55987 | 0.56181 | Pass |
| 56 | Automatic | Native indexed CPU | 1.00484 | 1.00543 | Pass |
| 56 | Automatic | Native CUDA | 0.54446 | 0.54677 | Pass |
| 76 | Automatic | Native direct CPU | 0.56346 | 0.56491 | Pass |
| 76 | Automatic | Native indexed CPU | 1.00413 | 1.00530 | Pass |
| 76 | Automatic | Native CUDA | 0.70800 | 0.70905 | Pass |
| 92 | Automatic | Native direct CPU | 0.57203 | 0.57412 | Pass |
| 92 | Automatic | Native indexed CPU | 1.00523 | 1.00684 | Pass |
| 92 | Automatic | Native CUDA | 0.87768 | 0.88078 | Pass |
| 96 | Automatic | Native direct CPU | 0.57262 | 0.57354 | Pass |
| 96 | Automatic | Native indexed CPU | 1.00437 | 1.00524 | Pass |
| 96 | Automatic | Native CUDA | 0.91684 | 0.92050 | Pass |
| 100 | Automatic | Native direct CPU | 0.56983 | 0.57177 | Pass |
| 100 | Automatic | Native indexed CPU | 1.00404 | 1.00623 | Pass |
| 100 | Automatic | Native CUDA | 0.87690 | 0.87962 | Pass |
| 108 | Automatic | Native direct CPU | 0.57487 | 0.57599 | Pass |
| 108 | Automatic | Native indexed CPU | 1.00473 | 1.00593 | Pass |
| 108 | Automatic | Native CUDA | 0.93773 | 0.94179 | Pass |
| 112 | Automatic | Native direct CPU | 0.59044 | 0.59373 | Pass |
| 112 | Automatic | Native indexed CPU | 1.03307 | 1.03705 | Pass |
| 112 | Automatic | Native CUDA | 1.00000 | 1.00012 | Pass |
| 120 | Automatic | Native direct CPU | 0.55144 | 0.55362 | Pass |
| 120 | Automatic | Native indexed CPU | 0.96173 | 0.96479 | Pass |
| 120 | Automatic | Native CUDA | 1.00002 | 1.00012 | Pass |
| 192 | Automatic | Native direct CPU | 0.46455 | 0.46575 | Pass |
| 192 | Automatic | Native indexed CPU | 0.79753 | 0.80031 | Pass |
| 192 | Automatic | Native CUDA | 1.00009 | 1.00194 | Pass |
| 352 | Automatic | Native direct CPU | 0.32559 | 0.32931 | Pass |
| 352 | Automatic | Native indexed CPU | 0.55060 | 0.55861 | Pass |
| 352 | Automatic | Native CUDA | 1.00046 | 1.01920 | Pass |

## Network timings and comparisons

| Particles | Path | Setup (ms) | Recurring (ms) | Completion (ms) | Total (ms) | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 56 | Native direct CPU | 0.0140 | 63.770 | 0.0010 | 63.786 | -0.90% |
| 56 | Native indexed CPU | 0.0148 | 37.168 | 0.0009 | 37.183 | +0.03% |
| 56 | Native mixed | 233.1086 | 65.298 | 46.0884 | 344.861 | +0.20% |
| 56 | Automatic → CPU | 0.0493 | 37.416 | 0.0053 | 37.472 | -0.85% |
| 76 | Native direct CPU | 0.0156 | 121.485 | 0.0012 | 121.502 | +0.44% |
| 76 | Native indexed CPU | 0.0169 | 71.352 | 0.0012 | 71.373 | -1.09% |
| 76 | Native mixed | 234.8338 | 94.225 | 44.6254 | 374.320 | -0.33% |
| 76 | Automatic → CPU | 0.0475 | 71.742 | 0.0055 | 71.786 | -3.70% |
| 92 | Native direct CPU | 0.0172 | 182.424 | 0.0013 | 182.447 | +0.33% |
| 92 | Native indexed CPU | 0.0212 | 105.432 | 0.0012 | 105.454 | -0.35% |
| 92 | Native mixed | 234.8975 | 113.696 | 44.6556 | 395.104 | +0.10% |
| 92 | Automatic → CPU | 0.0532 | 105.935 | 0.0059 | 106.003 | -0.34% |
| 96 | Native direct CPU | 0.0196 | 198.924 | 0.0012 | 198.946 | +0.52% |
| 96 | Native indexed CPU | 0.0192 | 115.068 | 0.0012 | 115.088 | -0.18% |
| 96 | Native mixed | 234.4488 | 118.266 | 44.6326 | 396.847 | +0.01% |
| 96 | Automatic → CPU | 0.0561 | 115.704 | 0.0065 | 115.770 | -0.51% |
| 100 | Native direct CPU | 0.0171 | 216.187 | 0.0013 | 216.202 | +0.37% |
| 100 | Native indexed CPU | 0.0201 | 125.512 | 0.0012 | 125.529 | -0.09% |
| 100 | Native mixed | 231.5878 | 134.139 | 44.4017 | 410.779 | +0.21% |
| 100 | Automatic → CPU | 0.0574 | 126.033 | 0.0053 | 126.102 | -0.00% |
| 108 | Native direct CPU | 0.0216 | 253.535 | 0.0013 | 253.559 | +0.78% |
| 108 | Native indexed CPU | 0.0246 | 147.355 | 0.0013 | 147.376 | +0.17% |
| 108 | Native mixed | 234.6625 | 146.187 | 44.8215 | 426.538 | +0.19% |
| 108 | Automatic → mixed | 237.4293 | 146.468 | 46.1473 | 429.164 | +0.47% |
| 112 | Native direct CPU | 0.0221 | 274.103 | 0.0013 | 274.123 | +0.40% |
| 112 | Native indexed CPU | 0.0231 | 157.670 | 0.0012 | 157.691 | +0.04% |
| 112 | Native mixed | 233.7731 | 152.109 | 44.4711 | 430.344 | +0.40% |
| 112 | Automatic → mixed | 236.9669 | 152.301 | 44.4079 | 433.667 | +0.15% |
| 120 | Native direct CPU | 0.0233 | 315.962 | 0.0014 | 315.985 | +0.13% |
| 120 | Native indexed CPU | 0.0233 | 182.026 | 0.0013 | 182.049 | +0.06% |
| 120 | Native mixed | 235.2581 | 163.915 | 45.2369 | 444.382 | +0.20% |
| 120 | Automatic → mixed | 236.7939 | 163.955 | 45.6029 | 447.575 | +0.25% |
| 192 | Native direct CPU | 0.0302 | 806.461 | 0.0015 | 806.496 | +0.66% |
| 192 | Native indexed CPU | 0.0303 | 466.457 | 0.0013 | 466.485 | -0.63% |
| 192 | Native mixed | 237.1703 | 349.218 | 44.4842 | 631.116 | +0.11% |
| 192 | Automatic → mixed | 239.7545 | 349.654 | 44.3097 | 634.142 | +0.20% |
| 352 | Native direct CPU | 0.0436 | 2,623.505 | 0.0015 | 2,623.551 | +0.75% |
| 352 | Native indexed CPU | 0.0420 | 1,520.574 | 0.0016 | 1,520.624 | -0.32% |
| 352 | Native mixed | 265.7970 | 832.937 | 44.8523 | 1,148.766 | +1.56% |
| 352 | Automatic → mixed | 241.8241 | 835.444 | 44.6395 | 1,126.761 | +0.80% |

| Particles | Policy | Reference | Median ratio | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 56 | Automatic | Native direct CPU | 0.58753 | 0.59079 | Pass |
| 56 | Automatic | Native indexed CPU | 1.00696 | 1.01201 | Pass |
| 56 | Automatic | Native mixed | 0.57244 | 0.57387 | Pass |
| 76 | Automatic | Native direct CPU | 0.59094 | 0.59262 | Pass |
| 76 | Automatic | Native indexed CPU | 1.00470 | 1.00688 | Pass |
| 76 | Automatic | Native mixed | 0.76118 | 0.76307 | Pass |
| 92 | Automatic | Native direct CPU | 0.58165 | 0.58269 | Pass |
| 92 | Automatic | Native indexed CPU | 1.00492 | 1.00614 | Pass |
| 92 | Automatic | Native mixed | 0.93231 | 0.93418 | Pass |
| 96 | Automatic | Native direct CPU | 0.58121 | 0.58261 | Pass |
| 96 | Automatic | Native indexed CPU | 1.00464 | 1.00633 | Pass |
| 96 | Automatic | Native mixed | 0.97821 | 0.97968 | Pass |
| 100 | Automatic | Native direct CPU | 0.58349 | 0.58554 | Pass |
| 100 | Automatic | Native indexed CPU | 1.00405 | 1.00496 | Pass |
| 100 | Automatic | Native mixed | 0.93906 | 0.93998 | Pass |
| 108 | Automatic | Native direct CPU | 0.57736 | 0.57802 | Pass |
| 108 | Automatic | Native indexed CPU | 0.99312 | 0.99425 | Pass |
| 108 | Automatic | Native mixed | 1.00018 | 1.00234 | Pass |
| 112 | Automatic | Native direct CPU | 0.55513 | 0.55636 | Pass |
| 112 | Automatic | Native indexed CPU | 0.96564 | 0.96610 | Pass |
| 112 | Automatic | Native mixed | 1.00006 | 1.00022 | Pass |
| 120 | Automatic | Native direct CPU | 0.51865 | 0.51956 | Pass |
| 120 | Automatic | Native indexed CPU | 0.90125 | 0.90239 | Pass |
| 120 | Automatic | Native mixed | 1.00065 | 1.00124 | Pass |
| 192 | Automatic | Native direct CPU | 0.43354 | 0.43451 | Pass |
| 192 | Automatic | Native indexed CPU | 0.74999 | 0.75099 | Pass |
| 192 | Automatic | Native mixed | 1.00015 | 1.00124 | Pass |
| 352 | Automatic | Native direct CPU | 0.31788 | 0.31895 | Pass |
| 352 | Automatic | Native indexed CPU | 0.54855 | 0.55068 | Pass |
| 352 | Automatic | Native mixed | 1.00022 | 1.01451 | Pass |
