# W04 · Automatic CPU selection by pool capacity

**The planner reproduced every frozen ranking. The full panel missed the 10% performance requirement.** Automatic met the bound against every eligible native CPU path in 43 of 54 cases. It met the bound against every available staged width in 49 of 54. Every miss against a staged control involved selecting three workers in a pool of four. Improving that choice alone would leave gaps in the small spring networks.

The [frozen protocol](https://github.com/dingyisun0101/staged-physics/tree/efe4ffa0678bb866cb34cccb13d1f0cedaa6efa4/verification/w04/actual) used the existing executor and the public Automatic policy with only CPU profiles granted. The [driver](../verification/w04/src/cost.rs) now accepts CPU-only tables for capacities two, three and four. No production library, public API, default profile or planner rule changed.

## Selection and native performance

A case consists of one model, size and capacity. Each case must meet the limit against **each** eligible reference. A comparison is a single pair of methods within a case. The native panel includes direct and indexed serial execution and independent pools up to the granted width. The staged panel includes the caller and every eligible width in the same pool.

| Capacity | Lowest forced staged median selected | Passed all staged references | Staged comparisons passed | Passed all native references | Native comparisons passed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 18/18 | 18/18 | 36/36 | 16/18 | 52/54 |
| 3 | 17/18 | 18/18 | 54/54 | 16/18 | 68/72 |
| 4 | 10/18 | 13/18 | 67/72 | 11/18 | 77/90 |
| **All** | **45/54** | **49/54** | **157/162** | **43/54** | **197/216** |

On the three sizes excluded from calibration (16, 28 and 60), 16 of 18 cases passed both panels. The two misses were the 16-particle network and 28-particle radial case with capacity four. Across those holdouts, 69/72 native and 52/54 staged comparisons passed. All cases at 60 passed. The largest upper bound versus the corresponding full-width native pool at 60 was +6.05% for the network with two workers.

The [decision table](verification/w04-actual/decisions.csv) records each actual selection, the fastest forced staged median and the best eligible native median. The [paired comparisons](verification/w04-actual/ratios.csv) give all 378 exact ratios and verdicts. The lowest individual median need not produce the lowest paired ratio in variable runs.

## Which gaps could a different width address?

Four cases had a measured alternative that cleared the native bound. The [forced-width check](verification/w04-actual/widths.csv) is a post-run diagnostic on the same validation samples. It does not qualify a revised policy. The first two percentages below compare Automatic with forced four. The last column compares forced four against its most restrictive eligible native reference.

| Model | Particles | Selected | Median vs four | Upper vs four | Forced four worst native upper |
| --- | ---: | ---: | ---: | ---: | ---: |
| Radial | 24 | 3 | +25.14% | +27.84% | +2.20% |
| Radial | 28 | 3 | +11.98% | +13.74% | +3.30% |
| Network | 16 | 3 | +6.48% | +12.71% | +28.48% |
| Network | 20 | 3 | +13.31% | +15.28% | +5.83% |
| Network | 36 | 3 | +16.19% | +17.50% | +4.84% |

The other seven native misses had **no measured width that passed all native references**. They were the 8- and 12-particle networks at all three capacities and the 16-particle network at capacity four. At eight particles with four available workers, forced two, three and four took 0.443, 0.443 and 0.442 ms per 128 steps by median. Native four took 0.349 ms. These times exclude setup. For the 16-particle network the four-worker median paired overhead was at most 5.42% against each native path, but variation left the upper bound too high. A missed bound alone cannot establish a persistent slowdown.

## Stability of the calibration

At 24 radial particles in a four-thread pool the calibration medians for three and four workers were 3.215 and 4.064 ms. During independent validation they were 3.224 and 2.565 ms. The four-worker calibration samples ranged from 2.479 to 6.647 ms. The ranking reversed even at a measured size. The fitted value at 24 also contributed to the interpolation at 28. A denser grid alone cannot guarantee stable rankings when timing varies between windows.

Borrowing parallel columns from exact-sized pools would have changed four of 54 choices. At 24 network particles, the measured grant selected four (forced median 3.545 ms) while borrowed costs predicted three (4.204 ms). At 36, the direction reversed. The measured grant selected three (7.993 ms) and borrowed costs predicted four (6.838 ms). The other changes were radial at 16 with capacity four and network at 12 with capacity three. This was an offline calculation using the same training data. It gives no consistent reason to substitute exact-pool costs or to encode a fixed penalty.

## Evidence and limits

The [receipt](verification/w04-actual/receipt.json) covers 7,434 CPU processes in 78.78 seconds including calibration, preflight and warm-up. The [six profile tables](verification/w04-actual/profiles.json) were frozen before validation. Each column uses seven recurring measurements per size at its own capacity. The [replay](../verification/w04/actual/audit_actual.py) verified the calibration, integer projections, grants, provider choices and network counters. Every raw output matched the [corrected references](W04-ADAPTIVE-RESULTS.md) byte for byte, including clocks, observations, persistent IDs where applicable and final motion.

Each comparison uses 19 paired validation rounds. The 14th sorted ratio is the one-sided upper bound with 96.82% individual median coverage under independent continuous sampling. The pass threshold is 1.10 before rounding. Rounds can share host conditions and the procedure gives no simultaneous coverage guarantee. [Process timings](verification/w04-actual/timing.csv) separate setup, recurring time, completion and total. For example, Automatic at 60 network particles with capacity four took 0.127 ms in setup, 22.578 ms recurring and 0.011 ms in completion by separate medians.

The [resource record](verification/w04-actual/limits.json) shows no CPU throttling or memory limit events. Host one-minute load averages ranged from 2.08 to 3.25 on this i9-13900KF. The full [worker-ceiling study](W04-WORKER-CEILING-RESULTS.md) used different builds, selection policies and eligible strategies. Its 160/168 result stands separately. This experiment did not exercise GPU or mixed placement, qualify new hardware or calibrate portable defaults.
