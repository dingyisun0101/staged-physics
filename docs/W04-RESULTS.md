# W04 · Radial particle performance

This comparison predates particle graph capture. See the [matched CUDA graph results](W04-GRAPH-RESULTS.md) for the later measurements.

**All 12 recurring comparisons passed the 1.10 limit.** Automatic selected the fastest measured native strategy's device at each size. Against indexed CPU at 64 particles its one-sided upper bound on overhead was 0.33%. Against native CUDA at 512 particles it was 0.93%. This last comparison had the highest bound in the experiment.

At 64 particles, automatic CPU execution took 166 ms of recurring work. Required GPU execution took 286 ms plus 208 ms of setup. At 512 particles, automatic CUDA execution took 1,124 ms of recurring work, compared with 2,898 ms for native indexed CPU. Even including setup and completion, the median automatic run at 512 particles took 1,419 ms.

## What was measured

The [frozen comparison](../verification/w04/RADIAL-PERFORMANCE.md) uses 512 steps for 64 particles and 128 steps for 512 particles, with an observation every 16 steps. All six paths start on the host with identical data. The native CPU paths call the standalone RK4 routine and use direct or indexed search. The staged host uses [indexed search](PARTICLES.md#radial-interactions) for this geometry. Both CUDA paths keep the state on device and use the same arithmetic kernels. The native driver launches them directly. This isolates dispatch and storage costs while leaving a shared implementation risk in the arithmetic.

The [first diagnostic](../verification/w04/before-index.json) showed the original staged direct scan spending substantially longer on recurring work than native indexed search. Reusing a first-axis index in the host transition preserved all recorded bits. The [second diagnostic](../verification/w04/diagnostic.json) supplied the required CPU and GPU estimates for placement. Neither diagnostic enters the statistics. The [frozen fit](../verification/w04/freeze.json) selects between one CPU caller and one GPU using projected recurring time. It has no information about scored rounds.

Each process returned a complete binary payload. All 240 invocations, including 12 excluded warm-ups, matched their diagnostic payload byte for byte. Each size has one archived payload containing the completed count, physical time, every synchronized kinetic energy including initialization, and both final fields. There are 33 energy values for 64 particles and nine for 512. The procedure compares the sampled outputs and final state. It does not inspect every intermediate RK4 stage.

## Wall time

Times are medians across 19 complete invocations per row, in milliseconds. Setup includes input construction, preparation, compilation, upload as applicable and the initial energy. Recurring work includes all stepping, searches, failure checks and scheduled observations. Completion includes final readback and teardown. The total is the median of measured totals. Individual column medians need not add to it.

| Particles | Path | Setup | Recurring | Completion | Total |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Native direct CPU | 0.00460 | 303.924 | 0.00044 | 303.929 |
| 64 | Native indexed CPU | 0.00641 | 165.652 | 0.00038 | 165.659 |
| 64 | Native CUDA | 206.25415 | 284.554 | 44.48074 | 535.573 |
| 64 | Required CPU | 0.03397 | 166.008 | 0.00269 | 166.041 |
| 64 | Required GPU | 208.35655 | 285.888 | 44.66345 | 537.792 |
| 64 | Automatic → CPU | 0.03261 | 166.132 | 0.00268 | 166.161 |
| 512 | Native direct CPU | 0.02227 | 4,935.329 | 0.00094 | 4,935.352 |
| 512 | Native indexed CPU | 0.02492 | 2,898.256 | 0.00103 | 2,898.282 |
| 512 | Native CUDA | 245.51856 | 1,124.073 | 44.69653 | 1,414.685 |
| 512 | Required CPU | 0.05897 | 2,905.038 | 0.01226 | 2,905.110 |
| 512 | Required GPU | 247.56308 | 1,119.949 | 44.44819 | 1,415.479 |
| 512 | Automatic → CUDA | 250.44214 | 1,123.900 | 44.46935 | 1,418.553 |

## Paired recurring ratios

Divide staged time by native time in the same round. Values below one favor the staged path. For each comparison, the 10th and 14th ranked ratios give the median and upper bound. The latter has 96.82% one-sided coverage for independent continuous observations, conservatively meeting the 95% requirement. Exact fractions determine the result at the inclusive 1.10 limit. Display values are rounded. These are individual bounds, with shared measurements across comparisons.

| Particles | Staged | Reference | Median | Upper bound | Result |
| ---: | --- | --- | ---: | ---: | --- |
| 64 | Required CPU | Native direct CPU | 0.54679 | 0.54719 | Pass |
| 64 | Required CPU | Native indexed CPU | 1.00201 | 1.00277 | Pass |
| 64 | Required GPU | Native CUDA | 1.00009 | 1.00549 | Pass |
| 64 | Automatic | Native direct CPU | 0.54630 | 0.54695 | Pass |
| 64 | Automatic | Native indexed CPU | 1.00248 | 1.00326 | Pass |
| 64 | Automatic | Native CUDA | 0.58303 | 0.58361 | Pass |
| 512 | Required CPU | Native direct CPU | 0.58918 | 0.59048 | Pass |
| 512 | Required CPU | Native indexed CPU | 1.00261 | 1.00377 | Pass |
| 512 | Required GPU | Native CUDA | 0.99956 | 1.00218 | Pass |
| 512 | Automatic | Native direct CPU | 0.22758 | 0.22818 | Pass |
| 512 | Automatic | Native indexed CPU | 0.38580 | 0.38903 | Pass |
| 512 | Automatic | Native CUDA | 1.00276 | 1.00933 | Pass |

## Conditions and limitations

The run used Rust 1.100.1, one release code generation unit, native CPU instructions and disabled contraction. The CPU was an i9-13900KF. CUDA used an RTX 4090, driver 580.196.07 and NVRTC 12.4 with contraction and flush-to-zero disabled. Each fresh process used logical CPU 2 and had access to device zero. The scope allowed nine CPU equivalents and 8 GiB of RAM. The measured scope peaked at 65.6 MiB of host memory, with zero throttled CPU periods and no memory limit events. The campaign took 344.54 seconds plus 39.50 seconds for the two diagnostics.

The median recurring times over the first and last five scored rounds differed by less than 1% for every path. At round boundaries the CPU package readings ranged from 52 to 55 °C and the GPU from 34 to 43 °C. The one-minute system load ranged from 1.56 to 2.97. These snapshots cannot rule out competing work or within-round frequency changes. The logical CPU and GPU were shared system resources. Repeated use of one machine can correlate adjacent rounds, weakening the independence assumption. The monotonic clock reported 1 ns resolution. The shortest CPU completion measurements took hundreds of nanoseconds and are sensitive to timer overhead. Every recurring measurement took over 160 ms.

The [separate allocation test](../tests/radial_allocations.rs) found no Rust allocation or reallocation calls on the calling thread during 64 host steps and four energy observations after 16 warm-up steps. It used 37 particles, once with direct and once with indexed traversal. An owned field readback triggered the counter in both cases. This test does not cover device allocations or other threads.

## Evidence

The [measurement revision](https://github.com/dingyisun0101/staged-physics/tree/b4443747d790c07d771b1acec2cff9677628d562) pins [math](https://github.com/dingyisun0101/staged-math/tree/c9111fd5914235939996c6c072002880093d0ec3) and [compute](https://github.com/dingyisun0101/staged-compute/tree/2485f6c2bb84c502bbb0082271a9bd38e5655dbc). The [receipt](verification/w04-radial.json) preserves raw integer timings, execution order, providers, digests, payloads and telemetry. The [resource record](verification/w04-limits.json) omits the local command and scope path. The [reproduction guide](../verification/w04/RADIAL-PERFORMANCE.md#replaying-or-reproducing-the-comparison) includes offline replay.

This result covers one deterministic radial law at two calibrated sizes. Separate work is needed for unseen sizes, parallel or mixed strategies, indexed device search and persistent connections with formation, selection and breakage.
