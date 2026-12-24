# W04 · Explicit CPU dispatch in a shared pool

**Keep the current dispatcher.** At 60 network particles, a tree of Rayon joins reduced recurring time with two workers. Assigning groups to specific pool threads helped with three. Neither implementation demonstrated an improvement at both widths. Both slowed radial motion at 28 and 60 particles. Production libraries, worker profiles and qualification results are unchanged.

## Decision

The [frozen protocol](https://github.com/dingyisun0101/staged-physics/tree/b809d6161ef80639ae0dc0982ca963989abf6ba5/verification/w04/explicit) required improvements at both narrower selections for the 60-particle network and an upper bound on regression of 10% across all 18 shared comparisons. These are criteria for considering a wider test. Each count uses unrounded ratios. The independent native control uses the same worker count in its own pool.

| Implementation | 60 network improvements vs current | Within 10% of current | Within 10% of native |
| --- | ---: | ---: | ---: |
| Current | — | — | 12/18 |
| [Join](../verification/w04/explicit/join.rs) | 1/2 | 14/18 | 12/18 |
| [Targeted broadcast](../verification/w04/explicit/targeted.rs) | 1/2 | 11/18 | 8/18 |

Each entry below gives the median paired change in recurring time versus the current dispatcher, followed by the interval in brackets. Negative values mean less time. The selected workers share a four-thread pool. The group boundaries, row order and 512 force passes stay fixed.

| Model | Particles | Workers | Join | Targeted broadcast |
| --- | ---: | ---: | ---: | ---: |
| Network | 60 | 2 | −3.95% [−5.13, −2.91] | +2.18% [−0.29, +4.55] |
| Network | 60 | 3 | −0.76% [−12.47, +0.11] | −6.30% [−8.49, −3.78] |
| Radial | 60 | 2 | +15.78% [+14.02, +17.99] | +18.69% [+15.12, +19.90] |
| Radial | 60 | 3 | +15.09% [+13.46, +15.72] | +15.74% [+14.58, +18.44] |
| Radial | 28 | 2 | +12.75% [+12.32, +13.97] | +16.86% [+14.57, +18.55] |
| Radial | 28 | 3 | +11.98% [+10.57, +13.19] | +31.33% [+15.90, +47.38] |

The two clear network improvements saved 1.43 ms and 1.91 ms per 128 steps. The corresponding radial penalties were 3.31 ms and 2.63 ms. See [all paired results](verification/w04-explicit/recurring.csv). Differences and relative changes are paired within each round before summarizing. Ratios of separate medians can give different answers.

## Implications for the planner

In the current build four workers had the lowest shared median in five of six model and size combinations. The exception was radial motion at 16, where three and four were separated by about 2 µs over 128 steps. The [timing table](verification/w04-explicit/timing.csv) separates one-time setup, recurring execution and completion. These are process medians in milliseconds for the 60-particle network.

| Current plan | Setup | Recurring | Completion |
| --- | ---: | ---: | ---: |
| Shared two | 0.121 | 36.328 | 0.012 |
| Shared three | 0.118 | 31.039 | 0.011 |
| Shared four | 0.118 | 22.889 | 0.010 |
| Native four | 0.088 | 22.460 | 0.004 |

At 16 network particles the current four-worker plan had a paired median overhead of 8.19% versus native four and an upper endpoint of 10.79%. Neither narrower current plan met the 10% bound there. The candidates leave the four-worker dispatch path intact. Small differences at full width cannot be credited to a change in how narrower plans distribute work.

The current shared pool took 0.40% [−0.14, +3.12] and 6.42% [+5.63, +18.18] longer than exact staged pools at 60 network particles with two and three workers. The [previous study](W04-DISPATCH-RESULTS.md) measured 44.37% and 53.67% for those comparisons. This collection used a different build path and different host conditions. The previous gap did not recur at that magnitude, and the data cannot establish why. A fixed penalty for narrow plans would be poorly supported. Calibrate under the actual pool capacity and check choices on separate runs before changing Automatic.

## What the traces can explain

The [trace medians](verification/w04-explicit/trace.csv) measure the fraction of the time between the first callback start and last callback end with all selected workers inside callbacks. At 60 network particles the current fractions were 87.12% for two and 45.34% for three. Within paired rounds, targeted broadcast changed overlap by +3.81 and −5.61 percentage points respectively. At two workers the plain median increased despite greater traced overlap. At three, it fell despite less overlap. The two-worker traced broadcast added 0.437 ms [0.402, 0.521] before the first and after the last callback combined. These [intervals](verification/w04-explicit/intervals.csv) include preemption and recurring scheduling costs. Broadcast visits every thread and builds fresh slots on each pass.

Tracing itself shifted paired recurring medians by −3.43% to +17.60%. For radial motion at 60 particles with two workers, tracing added 17.60% to current, 1.76% to join and 0.42% to targeted. The traced versions obscure much of the radial regression.

A [post-run inspection](../verification/w04/explicit/inspect_radial.py) found [two scalar square-root instruction sites](verification/w04-explicit/radial-code.csv) inside the current plain radial Rayon chunk producer. The traced current binary instead contained a distinct radial callback symbol and no such sites in that producer. The plain join and targeted binaries also lacked those two sites. Changing generic dispatch and adding timers can change the machine code around the force calculation. Static sites do not measure executed operations or explain a specific fraction of elapsed time. Use the plain builds to judge end-to-end effects on recurring work.

## Verification and limits

The [collector](../verification/w04/explicit/collect_explicit.py) finished in 66.61 seconds under the 300-second limit. All **5,160** serialized outputs matched the [corrected references](W04-ADAPTIVE-RESULTS.md) byte for byte. The [offline audit](../verification/w04/explicit/audit_explicit.py) replayed the [receipt](verification/w04-explicit/receipt.json) and checked the original binaries and raw outputs. Both prototypes passed release checks for shared callers, worker bounds, slice offsets, ordered errors and rollback, plus Clippy with warnings denied. The targeted build also verified ownership by worker index.

The [resource record](verification/w04-explicit/limits.json) shows no CPU throttling or memory limit events. Four logical CPUs on the i9-13900KF were available to each process. One-minute host load averages ranged from 3.48 to 4.65, against 6.11 to 7.39 previously. Host load was observed, with no controlled intervention. The 41 paired rounds exclude preflight and warm-up. Ranks 14 and 28 have 97.25% individual median coverage for independent continuous samples. Rounds can be correlated and there is no simultaneous coverage guarantee. These forced selections provide no new Automatic or GPU qualification.
