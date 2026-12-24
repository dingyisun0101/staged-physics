# W04 · Dispatch and join costs in the shared CPU pool

**The spring network lost concurrency at 60 particles when two or three workers were selected in a four-thread pool.** Recurring work took 44.37% and 53.67% longer in paired comparisons with a staged pool sized to the selection. Even with one equal-sized callback per worker on both sides, the differences were 36.61% and 35.61%. In the traced implementation, most of the time difference accumulated between the first callback starting and the last callback finishing.

This [CPU diagnostic](https://github.com/dingyisun0101/staged-physics/tree/f6a568a583e75a82a7cf260607c2934c920cd208/verification/w04/dispatch) kept the production libraries unchanged. The results favor investigating dispatch in the shared executor before further changes to physics. They do not establish a specific cause inside Rayon or the operating system.

## Pool size at fixed selection

A shared plan selects a worker limit in a four-thread executor. An exact plan uses the same staged code and selected count with the grant ceiling lowered to that count. Both processes have access to the same four logical CPUs. At 16 particles the row callbacks are identical. At 28 and 60 the shared executor also folds neighboring regions into sequential groups, while the exact pool can schedule the original regions freely. The next section holds the callback boundaries fixed.

The table reports shared minus exact over 128 steps. Numbers in brackets are the 14th and 28th ordered differences across 41 paired rounds. Percentage changes are medians of within-round ratios. A positive value means the shared plan took longer. Each model has its own input and time step.

| Particles | Workers | Radial µs [interval] | Change | Network µs [interval] | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2 | +158 [37, 296] | +7.80% | +322 [240, 432] | +13.11% |
| 16 | 3 | +58 [−122, 135] | +2.63% | +116 [−89, 216] | +5.43% |
| 28 | 2 | +48 [−440, 286] | +0.66% | +782 [276, 1,321] | +10.61% |
| 28 | 3 | −169 [−549, 24] | −2.95% | +258 [−195, 583] | +4.48% |
| 60 | 2 | +1,942 [−1,413, 4,672] | +7.94% | +15,814 [9,757, 20,251] | +44.37% |
| 60 | 3 | +1,740 [−382, 3,752] | +7.70% | +16,845 [8,992, 21,927] | +53.67% |

At 60 network particles, staged exact two and three differed from their native counterparts by +0.08% and −0.91% respectively. The corresponding shared plans differed by +40.04% and +50.15%. The **four-worker** shared plan took 28.886 ms, the lowest staged recurring median at this size, with +2.62% paired overhead relative to native four. A smaller pool helped when the selected width was constrained. The fastest absolute time here still used all four workers.

| Network at 60 | Setup µs | Recurring ms | Completion µs |
| --- | ---: | ---: | ---: |
| Native 2 | 60.2 | 39.302 | 3.7 |
| Exact 2 | 94.8 | 39.082 | 11.1 |
| Shared 2 | 130.8 | 53.921 | 14.6 |
| Native 3 | 81.3 | 31.108 | 3.4 |
| Exact 3 | 113.7 | 30.331 | 10.4 |
| Shared 3 | 129.3 | 47.144 | 11.3 |
| Native 4 | 96.9 | 28.139 | 4.5 |
| Shared 4 | 129.0 | 28.886 | 9.5 |

## Matching the callbacks

The packed build replaces each shared fold with one callback for the same contiguous rows. Both pool capacities receive the same callbacks, eliminating any difference in the grouping rule. At 60 sites the balanced build goes further and divides the table equally. All builds retain row ownership, ascending partner order and synchronization after each force pass.

| Sites | Workers | Callback rows on both sides | Radial shared vs exact | Network shared vs exact | Network difference in ms [interval] |
| ---: | ---: | --- | ---: | ---: | ---: |
| 28 | 2 | 14, 14 | +10.1% | +7.0% | +0.45 [0.02, 0.80] |
| 28 | 3 | 10, 10, 8 | +5.0% | +4.0% | +0.23 [−0.13, 0.66] |
| 60 | 2 | 32, 28 | +27.1% | +24.2% | +9.20 [5.17, 13.91] |
| 60 | 3 | 24, 24, 12 | +4.0% | +36.3% | +11.21 [7.80, 15.74] |
| 60 | 2 | 30, 30 | +17.4% | +36.6% | +13.48 [8.77, 17.60] |
| 60 | 3 | 20, 20, 20 | +11.6% | +35.6% | +10.67 [3.19, 14.03] |

Within the shared pool at 60 sites, packing changed network time by −0.62% for two workers and −4.84% for three. Balancing those callbacks then changed it by +2.45% and −7.45%. All four paired time intervals included zero. In radial motion, packing increased time by 19.43% and 13.20%. Balancing recovered some of the loss, with no clear advantage over the original shared path. These controls provide little support for a universal change to region boundaries.

## Where the time went

The [trace build](../verification/w04/dispatch/probe.rs) measured 512 parallel iterators per process. Each iterator starts before dispatch and ends after the join. The middle interval spans the first callback start through the last callback end. The two exposed intervals cover time before the first callback and after the last. Scheduling and waiting can occur inside all three. The native driver's transfer from temporary force rows is outside the measured iterator.

At 16 network sites with two workers, the shared plan added a paired 121 µs [111, 145] after the last callback, versus 55 µs [−55, 156] in the middle interval. At 60 sites, the middle interval dominated. The table gives paired shared-minus-exact differences in the traced network, in milliseconds over 128 steps.

| Sites | Workers | Before first | First start to last end | After last | Both exposed intervals | Recurring |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2 | +0.006 | +0.055 | +0.121 | +0.129 | +0.148 |
| 16 | 3 | +0.002 | +0.054 | +0.047 | +0.052 | +0.066 |
| 28 | 2 | −0.007 | +0.361 | +0.273 | +0.261 | +0.563 |
| 28 | 3 | −0.027 | +0.355 | +0.039 | +0.019 | +0.280 |
| 60 | 2 | −0.065 | +12.056 | +0.113 | +0.056 | +12.555 |
| 60 | 3 | −0.082 | +15.665 | +0.012 | −0.038 | +15.390 |

Each column is a separate paired median. Medians need not add. At 60 sites the middle interval increased by 12.06 ms [6.67, 17.61] for two workers and 15.67 ms [10.29, 20.90] for three. The combined exposed intervals changed by only +0.056 ms and −0.038 ms.

### Callback overlap

For each process, divide total time with all selected workers inside callbacks by the sum of the middle intervals. At 60 network sites, the median fraction for two workers fell from **88.28% in exact to 45.70% in shared**. For three it fell from **66.33% to 21.24%**. The paired changes were −32.75 and −33.06 percentage points. These are wall-clock intervals, which can include preemption. They measure concurrency of callbacks and cannot establish physical CPU utilization.

At 28 sites selecting four workers, the uninstrumented shared network ranged from 4.09 to 8.87 ms and native four from 4.11 to 9.89 ms. In an exploratory check, 21 of the 41 traced shared runs had no interval in any pass with all four callbacks active together. Their median recurring time was 6.75 ms, against 5.56 ms for the other 20 runs. Native four showed the same association, with 23 such runs at 6.50 ms versus 5.38 ms for the other 18. Both drivers varied even though neither used a narrower limit in this comparison.

## Evidence and limits

The [receipt](verification/w04-dispatch/receipt.json) covers one 87.54-second collection on an Intel Core i9-13900KF. The [resource record](verification/w04-dispatch/limits.json) shows no CPU throttling or memory limit events. The host one-minute load average ranged from 6.11 to 7.39. The four allowed cores were shared with the host. Other work, scheduling decisions and processor frequency were not controlled independently. Compare within these rounds. Absolute times across earlier collections are not interchangeable.

All 5,160 outputs matched the [corrected adaptive references](W04-ADAPTIVE-RESULTS.md) byte for byte. This covers the two clocks, energies, final fields and network ID observations. The [offline audit](../verification/w04/dispatch/audit_dispatch.py) verifies the complete schedule and all timing records. See the [process medians](verification/w04-dispatch/timing.csv), [paired recurring comparisons](verification/w04-dispatch/recurring.csv), [trace medians](verification/w04-dispatch/trace.csv) and [paired trace differences](verification/w04-dispatch/intervals.csv). Individual intervals have 97.25% coverage for independent continuous sampling. Timing drift can correlate rounds. There is no simultaneous coverage guarantee.

Tracing shifted paired recurring medians by −3.08% to +21.06% across all cases. The uninstrumented comparisons establish performance. Traces locate candidate sources of delay. No CPU profiles were fitted and no automatic or device execution was measured. This study leaves the earlier qualification decisions unchanged.
