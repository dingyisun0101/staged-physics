# W04 · Planner choice with four CPU workers

**All 80 paired comparisons met the 10% limit on median recurring overhead.** At each of five validation sizes for each model, `Automatic` and `Required(Cpu)` chose the four-worker CPU path. Its native counterpart had the lowest recurring median in all ten cases. The largest upper bound was 5.92% for `Automatic` against native workers at 16 particles in the spring network.

At 336 particles, the following medians separate setup from the cost of 128 steps. All times are in milliseconds.

| Model | Automatic setup | Automatic recurring | Native workers | Native CUDA or mixed | Native indexed CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Radial motion | 0.1383 | 401.949 | 401.435 | 734.349 | 1,249.224 |
| Persistent springs | 0.1701 | 581.427 | 584.034 | 794.485 | 1,396.873 |

## What the planner compared

The [CPU profile](https://github.com/dingyisun0101/staged-compute/blob/b0d74604fbe5943c91621163e86214f66b8657c1/docs/CONTRACT.md#planner-managed-cpu-execution) grants one four-worker pool alongside the caller. During preparation, the planner first compares indexed serial CPU and four-worker CPU. Under `Required(Cpu)` it stops there. Under `Automatic` the cheaper host estimate competes with resident CUDA for radial motion or CUDA with host selection for persistent springs. The [fixed pool](PARTICLES.md#serial-and-parallel-cpu-placement) bypasses cost selection.

Each model used three excluded calibration rounds at 8, 48, 128, 320 and 544 particles. The collector froze the medians before testing the five other sizes. The planner interpolated whole-step picoseconds against $n^2$. For the network, the collector deducted the cost of observed boundary traffic at calibration. The planner added worst-case boundary traffic once at preparation, using the [original transfer prices](../verification/w04/PROFILES.md). The tables scale those projections to 128 steps. Setup, calibration and completion stay outside the comparison.

We compared the fixed pool with the native pool, `Required(Cpu)` with all three native host paths and `Automatic` with all four native paths. Each upper column gives the largest one-sided upper bound on median recurring overhead across that policy's references. The fastest native path is the one with the lowest measured recurring median. A row passes if all eight bounds are at most 10% before rounding.

### Radial motion

| Particles | Projected serial (ms) | Projected pool (ms) | Projected CUDA (ms) | Required CPU path | Automatic | Fastest native | Fixed pool upper | Required CPU upper | Automatic upper | Result |
| ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 16 | 2.69 | 1.72 | 12.34 | four-worker CPU | four-worker CPU | four-worker CPU | +2.85% | +2.71% | +3.56% | Pass |
| 60 | 37.55 | 15.33 | 61.58 | four-worker CPU | four-worker CPU | four-worker CPU | +0.79% | +0.78% | +1.05% | Pass |
| 104 | 115.74 | 38.41 | 116.61 | four-worker CPU | four-worker CPU | four-worker CPU | +0.70% | +0.77% | +0.68% | Pass |
| 176 | 337.61 | 106.72 | 250.78 | four-worker CPU | four-worker CPU | four-worker CPU | +0.80% | +0.63% | +0.70% | Pass |
| 336 | 1,244.70 | 389.73 | 726.36 | four-worker CPU | four-worker CPU | four-worker CPU | +0.58% | +0.35% | +0.20% | Pass |

### Persistent springs

| Particles | Projected serial (ms) | Projected pool (ms) | Projected mixed (ms) | Required CPU path | Automatic | Fastest native | Fixed pool upper | Required CPU upper | Automatic upper | Result |
| ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | --- |
| 16 | 2.82 | 1.68 | 13.70 | four-worker CPU | four-worker CPU | four-worker CPU | +5.07% | +5.03% | +5.92% | Pass |
| 60 | 43.49 | 23.64 | 67.70 | four-worker CPU | four-worker CPU | four-worker CPU | +2.02% | +2.33% | +3.13% | Pass |
| 104 | 136.78 | 67.16 | 128.13 | four-worker CPU | four-worker CPU | four-worker CPU | +2.65% | +2.99% | +2.83% | Pass |
| 176 | 389.13 | 177.24 | 274.06 | four-worker CPU | four-worker CPU | four-worker CPU | -0.06% | -0.08% | +0.28% | Pass |
| 336 | 1,392.66 | 596.82 | 787.85 | four-worker CPU | four-worker CPU | four-worker CPU | -0.35% | -0.17% | -0.11% | Pass |

## What these measurements establish

The ten validation cases test ranking on one machine for one pool size and the listed strategies. They do not locate the point where another strategy becomes faster. The estimates can differ substantially from actual durations even when they rank paths correctly. At 16 network particles the projected pool cost was 1.68 ms and the native pool median was 2.27 ms. The [earlier single-caller study](W04-PROFILE-RESULTS.md) used a different grant and calibration.

All 1,560 raw outputs matched their native reference for the same model and size bit for bit. Each output includes the logical and physical clocks, nine kinetic energies and final positions and velocities. The network adds every observed connection ID and issue counter. The native preflight checks also agreed on formation, retirement, survival, competition and updates.

A separate unscored check used the measured profiles at their calibration endpoints. At 8 particles `Automatic` selected serial CPU for radial motion and four workers for the network. At 544 it selected four workers for radial motion and mixed execution for the network. Eight more unscored checks at 104 particles used synthetic costs to exercise both CPU paths, the accelerator and ties for each model. All twelve checks matched the corresponding native payloads. They test dispatch and numerical agreement only.

Individual ratios exceeded 1.10 on 16 of 760 radial pairs and 6 of 760 network pairs. The largest were 1.6770 for fixed versus native workers at 60 radial particles in round 7 and 1.2008 for `Automatic` versus native workers at 16 network particles in round 6. Drift ranged from −1.64% to +2.86% for radial motion and −7.75% to +1.39% for the network. These results bound the median under the sampling assumptions below. They offer no per-run latency guarantee.

## Procedure and scope

The [measured revision](https://github.com/dingyisun0101/staged-physics/tree/9c55f721ba35caf2951b7ab81155abebf03943ae) used Rust 1.100.1 in release mode, native CPU instructions, one code generation unit and disabled contraction. The machine had an Intel Core i9-13900KF and one visible RTX 4090 with driver 580.196.07 and NVRTC 12.4. The [protocol](../verification/w04/PARALLEL.md) assigned logical CPU 2 to the single-thread native drivers and CPUs 2, 4, 6 and 8 on four cores to both pools and both policies. The caller waits during worker tasks. Each campaign ran alone within a nine-CPU and 8 GiB limit.

The [native pool](../verification/w04/src/workers.rs) and the staged pool partition force rows into groups of eight with the same [ordered traversal](https://github.com/dingyisun0101/staged-math/blob/65c82f357545bfbc6176f28c2eb0b0e8bcea3326/src/neighbors.rs). Both evaluate each geometric pair once per endpoint and reject distant pairs by component before computing the norm. The native driver uses a reusable table and adds the totals through the standalone force API. The staged driver writes directly into disjoint rows. The indexed serial driver searches along one axis and evaluates each pair once. Timings against that driver reflect both the search algorithm and the worker count. Network springs retain lifetime order. Host selection and impulse updates remain serial.

Each model used 45 calibration processes, 35 preflight checks, 35 warm-ups and 665 scored processes. We paired runs by round and retained all 19 ratios for each comparison. The 10th ordered ratio estimates the median and the 14th gives 96.82% one-sided coverage per comparison under independent continuous sampling. The comparisons share observations. They carry no joint coverage guarantee.

Setup includes input construction, planning or native initialization, pool creation where applicable and the first observation. Recurring time includes 128 steps, joins, transfers, connection decisions and synchronized observations every 16 steps. Completion includes final readback and teardown. Total is the median of each run's elapsed time. The other columns use separate medians. Argument parsing and serialization are excluded. Drift compares the last five recurring times with the first five by median.

## Replaying the evidence

The [radial archive](verification/w04-parallel/radial) and [network archive](verification/w04-parallel/network) each contain an unchanged receipt and the resource record with the local command and cgroup path removed. The [audit](../verification/w04/audit_parallel.py) reconstructs the cost tables and schedule, checks the estimates and providers, recomputes final kinetic energy from velocity, verifies the stored payload digests and checks the paired ranks. Run from the physics repository with Python 3.13.

```sh
python3 -B verification/w04/audit_parallel.py
python3 -B -m unittest discover -s verification/w04
```

With the original binaries and payload files, add `--raw target/w04-parallel` to the audit. On the measurement machine, also pass `--exercise` to run the separate endpoint and synthetic dispatch checks. The [collection instructions](../verification/w04/PARALLEL.md#reproduction) require fresh output directories.

## Radial timings and comparisons

| Particles | Path | Setup (ms) | Recurring (ms) | Completion (ms) | Total (ms) | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Native direct CPU | 0.0013 | 4.504 | 0.0002 | 4.505 | -0.15% |
| 16 | Native indexed CPU | 0.0031 | 2.538 | 0.0002 | 2.542 | -1.17% |
| 16 | Native four-worker CPU | 0.0726 | 2.184 | 0.0010 | 2.263 | +2.86% |
| 16 | Native CUDA | 205.0815 | 17.235 | 43.8081 | 267.113 | +0.00% |
| 16 | Fixed four-worker CPU | 0.0935 | 2.222 | 0.0041 | 2.312 | +0.01% |
| 16 | Required CPU → four-worker CPU | 0.0975 | 2.205 | 0.0038 | 2.304 | +0.79% |
| 16 | Automatic → four-worker CPU | 0.1012 | 2.209 | 0.0032 | 2.314 | +0.01% |
| 60 | Native direct CPU | 0.0033 | 66.374 | 0.0003 | 66.378 | -0.22% |
| 60 | Native indexed CPU | 0.0051 | 36.772 | 0.0003 | 36.777 | +0.02% |
| 60 | Native four-worker CPU | 0.0807 | 13.136 | 0.0017 | 13.211 | -0.51% |
| 60 | Native CUDA | 207.1799 | 64.264 | 45.9012 | 319.067 | +0.79% |
| 60 | Fixed four-worker CPU | 0.1004 | 13.202 | 0.0056 | 13.325 | -0.66% |
| 60 | Required CPU → four-worker CPU | 0.1053 | 13.211 | 0.0051 | 13.321 | -0.39% |
| 60 | Automatic → four-worker CPU | 0.0976 | 13.154 | 0.0052 | 13.270 | -0.10% |
| 104 | Native direct CPU | 0.0045 | 201.461 | 0.0006 | 201.466 | +0.32% |
| 104 | Native indexed CPU | 0.0066 | 114.920 | 0.0005 | 114.927 | -0.45% |
| 104 | Native four-worker CPU | 0.0820 | 45.202 | 0.0014 | 45.293 | +0.19% |
| 104 | Native CUDA | 211.3791 | 137.980 | 46.2420 | 395.637 | +2.47% |
| 104 | Fixed four-worker CPU | 0.1015 | 45.427 | 0.0058 | 45.556 | +0.90% |
| 104 | Required CPU → four-worker CPU | 0.1179 | 45.398 | 0.0047 | 45.527 | -0.04% |
| 104 | Automatic → four-worker CPU | 0.1118 | 45.429 | 0.0048 | 45.570 | +0.16% |
| 176 | Native direct CPU | 0.0074 | 579.113 | 0.0007 | 579.123 | -0.28% |
| 176 | Native indexed CPU | 0.0096 | 338.915 | 0.0007 | 338.926 | -0.20% |
| 176 | Native four-worker CPU | 0.0909 | 114.746 | 0.0017 | 114.847 | -1.61% |
| 176 | Native CUDA | 219.1538 | 299.332 | 44.7225 | 558.166 | -1.64% |
| 176 | Fixed four-worker CPU | 0.1272 | 115.262 | 0.0070 | 115.405 | -0.50% |
| 176 | Required CPU → four-worker CPU | 0.1253 | 115.238 | 0.0072 | 115.393 | -0.30% |
| 176 | Automatic → four-worker CPU | 0.1301 | 115.061 | 0.0074 | 115.191 | -0.65% |
| 336 | Native direct CPU | 0.0133 | 2,112.810 | 0.0009 | 2,112.825 | -0.10% |
| 336 | Native indexed CPU | 0.0168 | 1,249.224 | 0.0008 | 1,249.242 | -0.15% |
| 336 | Native four-worker CPU | 0.1075 | 401.435 | 0.0022 | 401.531 | -0.22% |
| 336 | Native CUDA | 254.2694 | 734.349 | 44.3913 | 1,031.247 | +0.17% |
| 336 | Fixed four-worker CPU | 0.1394 | 402.306 | 0.0120 | 402.467 | -0.09% |
| 336 | Required CPU → four-worker CPU | 0.1377 | 401.869 | 0.0090 | 402.022 | -0.10% |
| 336 | Automatic → four-worker CPU | 0.1383 | 401.949 | 0.0101 | 402.115 | -0.23% |

| Particles | Policy | Reference | Median ratio | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 16 | Fixed four-worker CPU | Native four-worker CPU | 1.02350 | 1.02849 | Pass |
| 16 | Required CPU | Native direct CPU | 0.48942 | 0.49029 | Pass |
| 16 | Required CPU | Native indexed CPU | 0.86687 | 0.87302 | Pass |
| 16 | Required CPU | Native four-worker CPU | 1.01116 | 1.02713 | Pass |
| 16 | Automatic | Native direct CPU | 0.49014 | 0.49157 | Pass |
| 16 | Automatic | Native indexed CPU | 0.87584 | 0.88062 | Pass |
| 16 | Automatic | Native four-worker CPU | 1.01717 | 1.03555 | Pass |
| 16 | Automatic | Native CUDA | 0.12792 | 0.12896 | Pass |
| 60 | Fixed four-worker CPU | Native four-worker CPU | 1.00491 | 1.00794 | Pass |
| 60 | Required CPU | Native direct CPU | 0.19914 | 0.19947 | Pass |
| 60 | Required CPU | Native indexed CPU | 0.35882 | 0.36050 | Pass |
| 60 | Required CPU | Native four-worker CPU | 1.00334 | 1.00778 | Pass |
| 60 | Automatic | Native direct CPU | 0.19819 | 0.20217 | Pass |
| 60 | Automatic | Native indexed CPU | 0.35757 | 0.36432 | Pass |
| 60 | Automatic | Native four-worker CPU | 1.00315 | 1.01055 | Pass |
| 60 | Automatic | Native CUDA | 0.20500 | 0.20934 | Pass |
| 104 | Fixed four-worker CPU | Native four-worker CPU | 1.00357 | 1.00699 | Pass |
| 104 | Required CPU | Native direct CPU | 0.22554 | 0.22638 | Pass |
| 104 | Required CPU | Native indexed CPU | 0.39578 | 0.39677 | Pass |
| 104 | Required CPU | Native four-worker CPU | 1.00329 | 1.00770 | Pass |
| 104 | Automatic | Native direct CPU | 0.22642 | 0.22896 | Pass |
| 104 | Automatic | Native indexed CPU | 0.39546 | 0.40130 | Pass |
| 104 | Automatic | Native four-worker CPU | 1.00486 | 1.00676 | Pass |
| 104 | Automatic | Native CUDA | 0.33604 | 0.35436 | Pass |
| 176 | Fixed four-worker CPU | Native four-worker CPU | 1.00377 | 1.00802 | Pass |
| 176 | Required CPU | Native direct CPU | 0.19871 | 0.19924 | Pass |
| 176 | Required CPU | Native indexed CPU | 0.33946 | 0.34105 | Pass |
| 176 | Required CPU | Native four-worker CPU | 1.00384 | 1.00632 | Pass |
| 176 | Automatic | Native direct CPU | 0.19862 | 0.19953 | Pass |
| 176 | Automatic | Native indexed CPU | 0.33970 | 0.34113 | Pass |
| 176 | Automatic | Native four-worker CPU | 1.00182 | 1.00703 | Pass |
| 176 | Automatic | Native CUDA | 0.39006 | 0.39240 | Pass |
| 336 | Fixed four-worker CPU | Native four-worker CPU | 1.00228 | 1.00578 | Pass |
| 336 | Required CPU | Native direct CPU | 0.18975 | 0.19047 | Pass |
| 336 | Required CPU | Native indexed CPU | 0.32152 | 0.32250 | Pass |
| 336 | Required CPU | Native four-worker CPU | 0.99997 | 1.00346 | Pass |
| 336 | Automatic | Native direct CPU | 0.19022 | 0.19034 | Pass |
| 336 | Automatic | Native indexed CPU | 0.32152 | 0.32228 | Pass |
| 336 | Automatic | Native four-worker CPU | 0.99987 | 1.00196 | Pass |
| 336 | Automatic | Native CUDA | 0.54711 | 0.54914 | Pass |

## Network timings and comparisons

| Particles | Path | Setup (ms) | Recurring (ms) | Completion (ms) | Total (ms) | Drift |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Native direct CPU | 0.0068 | 4.732 | 0.0007 | 4.740 | -0.17% |
| 16 | Native indexed CPU | 0.0077 | 2.700 | 0.0007 | 2.707 | +0.87% |
| 16 | Native four-worker CPU | 0.0938 | 2.266 | 0.0029 | 2.370 | -0.19% |
| 16 | Native mixed | 233.0571 | 18.389 | 45.7003 | 298.068 | -7.75% |
| 16 | Fixed four-worker CPU | 0.1079 | 2.367 | 0.0070 | 2.487 | -1.44% |
| 16 | Required CPU → four-worker CPU | 0.1156 | 2.375 | 0.0068 | 2.499 | +1.39% |
| 16 | Automatic → four-worker CPU | 0.1233 | 2.381 | 0.0065 | 2.504 | -0.22% |
| 60 | Native direct CPU | 0.0131 | 73.281 | 0.0011 | 73.298 | +0.23% |
| 60 | Native indexed CPU | 0.0124 | 42.965 | 0.0009 | 42.979 | +0.14% |
| 60 | Native four-worker CPU | 0.0960 | 22.118 | 0.0045 | 22.231 | -0.36% |
| 60 | Native mixed | 236.8114 | 75.338 | 45.8597 | 358.106 | +0.01% |
| 60 | Fixed four-worker CPU | 0.1213 | 22.516 | 0.0088 | 22.641 | +0.01% |
| 60 | Required CPU → four-worker CPU | 0.1196 | 22.619 | 0.0088 | 22.742 | -0.37% |
| 60 | Automatic → four-worker CPU | 0.1334 | 22.597 | 0.0085 | 22.739 | +0.12% |
| 104 | Native direct CPU | 0.0196 | 232.972 | 0.0013 | 232.995 | -0.04% |
| 104 | Native indexed CPU | 0.0191 | 136.694 | 0.0015 | 136.713 | -0.06% |
| 104 | Native four-worker CPU | 0.1009 | 72.347 | 0.0050 | 72.467 | +0.26% |
| 104 | Native mixed | 236.5410 | 149.856 | 45.8865 | 433.616 | -0.37% |
| 104 | Fixed four-worker CPU | 0.1372 | 73.970 | 0.0087 | 74.110 | +0.29% |
| 104 | Required CPU → four-worker CPU | 0.1330 | 74.182 | 0.0096 | 74.319 | -0.36% |
| 104 | Automatic → four-worker CPU | 0.1356 | 73.852 | 0.0090 | 73.989 | -1.02% |
| 176 | Native direct CPU | 0.0275 | 671.201 | 0.0014 | 671.230 | +0.10% |
| 176 | Native indexed CPU | 0.0270 | 393.093 | 0.0015 | 393.121 | +0.01% |
| 176 | Native four-worker CPU | 0.1232 | 187.634 | 0.0051 | 187.780 | -0.73% |
| 176 | Native mixed | 272.3823 | 331.545 | 44.2312 | 650.656 | -0.44% |
| 176 | Fixed four-worker CPU | 0.1529 | 187.136 | 0.0115 | 187.310 | +0.61% |
| 176 | Required CPU → four-worker CPU | 0.1591 | 186.989 | 0.0111 | 187.158 | -0.02% |
| 176 | Automatic → four-worker CPU | 0.1469 | 187.586 | 0.0107 | 187.745 | +0.53% |
| 336 | Native direct CPU | 0.0367 | 2,370.033 | 0.0016 | 2,370.071 | +0.23% |
| 336 | Native indexed CPU | 0.0388 | 1,396.873 | 0.0018 | 1,396.916 | -0.03% |
| 336 | Native four-worker CPU | 0.1417 | 584.034 | 0.0052 | 584.180 | -0.27% |
| 336 | Native mixed | 274.6406 | 794.485 | 44.3758 | 1,114.405 | +0.90% |
| 336 | Fixed four-worker CPU | 0.1708 | 581.077 | 0.0147 | 581.275 | +0.16% |
| 336 | Required CPU → four-worker CPU | 0.1786 | 581.415 | 0.0142 | 581.616 | +0.70% |
| 336 | Automatic → four-worker CPU | 0.1701 | 581.427 | 0.0144 | 581.618 | +0.14% |

| Particles | Policy | Reference | Median ratio | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 16 | Fixed four-worker CPU | Native four-worker CPU | 1.04196 | 1.05069 | Pass |
| 16 | Required CPU | Native direct CPU | 0.50158 | 0.50459 | Pass |
| 16 | Required CPU | Native indexed CPU | 0.87906 | 0.88226 | Pass |
| 16 | Required CPU | Native four-worker CPU | 1.04486 | 1.05030 | Pass |
| 16 | Automatic | Native direct CPU | 0.50268 | 0.50496 | Pass |
| 16 | Automatic | Native indexed CPU | 0.88271 | 0.88766 | Pass |
| 16 | Automatic | Native four-worker CPU | 1.04348 | 1.05919 | Pass |
| 16 | Automatic | Native mixed | 0.12714 | 0.12957 | Pass |
| 60 | Fixed four-worker CPU | Native four-worker CPU | 1.01848 | 1.02023 | Pass |
| 60 | Required CPU | Native direct CPU | 0.30866 | 0.31006 | Pass |
| 60 | Required CPU | Native indexed CPU | 0.52573 | 0.52775 | Pass |
| 60 | Required CPU | Native four-worker CPU | 1.02063 | 1.02327 | Pass |
| 60 | Automatic | Native direct CPU | 0.30781 | 0.30994 | Pass |
| 60 | Automatic | Native indexed CPU | 0.52592 | 0.52932 | Pass |
| 60 | Automatic | Native four-worker CPU | 1.02055 | 1.03133 | Pass |
| 60 | Automatic | Native mixed | 0.30159 | 0.32445 | Pass |
| 104 | Fixed four-worker CPU | Native four-worker CPU | 1.02278 | 1.02654 | Pass |
| 104 | Required CPU | Native direct CPU | 0.31803 | 0.31902 | Pass |
| 104 | Required CPU | Native indexed CPU | 0.54170 | 0.54314 | Pass |
| 104 | Required CPU | Native four-worker CPU | 1.02243 | 1.02988 | Pass |
| 104 | Automatic | Native direct CPU | 0.31633 | 0.31849 | Pass |
| 104 | Automatic | Native indexed CPU | 0.54004 | 0.54327 | Pass |
| 104 | Automatic | Native four-worker CPU | 1.02212 | 1.02829 | Pass |
| 104 | Automatic | Native mixed | 0.49492 | 0.50243 | Pass |
| 176 | Fixed four-worker CPU | Native four-worker CPU | 0.99624 | 0.99941 | Pass |
| 176 | Required CPU | Native direct CPU | 0.27849 | 0.27945 | Pass |
| 176 | Required CPU | Native indexed CPU | 0.47529 | 0.47742 | Pass |
| 176 | Required CPU | Native four-worker CPU | 0.99616 | 0.99923 | Pass |
| 176 | Automatic | Native direct CPU | 0.27955 | 0.28019 | Pass |
| 176 | Automatic | Native indexed CPU | 0.47750 | 0.47804 | Pass |
| 176 | Automatic | Native four-worker CPU | 0.99713 | 1.00284 | Pass |
| 176 | Automatic | Native mixed | 0.56703 | 0.57796 | Pass |
| 336 | Fixed four-worker CPU | Native four-worker CPU | 0.99436 | 0.99647 | Pass |
| 336 | Required CPU | Native direct CPU | 0.24562 | 0.24630 | Pass |
| 336 | Required CPU | Native indexed CPU | 0.41645 | 0.41757 | Pass |
| 336 | Required CPU | Native four-worker CPU | 0.99618 | 0.99831 | Pass |
| 336 | Automatic | Native direct CPU | 0.24534 | 0.24621 | Pass |
| 336 | Automatic | Native indexed CPU | 0.41638 | 0.41769 | Pass |
| 336 | Automatic | Native four-worker CPU | 0.99600 | 0.99891 | Pass |
| 336 | Automatic | Native mixed | 0.73183 | 0.74161 | Pass |
