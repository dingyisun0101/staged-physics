# W04 · Adaptive CPU force regions

**The [corrected kernel](https://github.com/dingyisun0101/staged-physics/blob/4e2ef8ce4b92cf81f29b284fa41c7ef54101e1ec/src/radial.rs) reduced recurring time at 16 particles with four workers by 19.32% for radial motion and 23.00% for persistent springs.** Both four-worker plans were within 10% of each matching native implementation at that size. The narrower plans missed at least one reference. Across all sizes and widths, 41 of 66 combinations met both native bounds. The shared CPU path remains unqualified across the panel.

## Corrected implementation

Both models use the same geometric force kernel. The selected worker limit and number of particles determine the [region size](PARTICLES.md#serial-and-parallel-cpu-placement). A first attempt changed sizing above eight particles and slowed the network at twelve. The correction retains the original split below sixteen. It leaves the compute executor, public API, numerical order and device implementations unchanged.

The [corrective check](https://github.com/dingyisun0101/staged-physics/tree/0fc1346224ea7bd0c5fb85aa6927a482a410af81/verification/w04/adaptive) repeated the same sizes and schedule in a separate collection. Each measurement covers 128 steps. Staged plans use a four-thread pool with the indicated concurrency limit. The two native controls each use a pool of that physical width, one with eight-row regions and the other with adaptive sizing. Each comparison uses the median and fourteenth ordered ratio across 19 paired rounds. Under independent continuous sampling the latter gives a 96.82% one-sided upper bound for the median per comparison. Time variation can correlate rounds. There is no simultaneous coverage guarantee.

### Results at 16 particles

Times are recurring medians in milliseconds. Change is the median percentage change within each pair of adaptive and fixed staged runs. Each upper column compares adaptive staged execution to the indicated reference. The ratios can differ from ratios of the displayed medians.

| Model | Workers | Rows per region | Fixed ms | Adaptive ms | Change | Upper vs fixed staged | Upper vs fixed native | Upper vs adaptive native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Radial | 2 | 8 | 2.184 | 2.198 | −0.01% | +2.31% | +11.84% | +11.57% |
| Radial | 3 | 6 | 2.192 | 1.823 | −17.35% | −15.60% | −11.65% | +10.06% |
| Radial | 4 | 4 | 2.199 | 1.762 | −19.32% | −10.54% | −8.91% | +5.34% |
| Network | 2 | 8 | 2.403 | 2.384 | −0.78% | +0.35% | +19.71% | +19.68% |
| Network | 3 | 6 | 2.396 | 1.989 | −16.92% | −15.91% | −4.71% | +15.90% |
| Network | 4 | 4 | 2.392 | 1.912 | −23.00% | −9.67% | −4.94% | +8.30% |

With four workers, one-time setup and completion took 82.29 and 5.07 µs for radial motion and 89.33 and 5.02 µs for the network. The table excludes these costs. With three workers the former two regions of eight rows become three regions of six, six and four. The native control benefits from this change too. At two workers both versions still expose the same two regions.

### All 22 model and size cases

Each cell counts upper bounds at or below 1.10 using exact ratios. The last column requires meeting both native bounds at the same size and width. A combination can improve over fixed staged execution and still exceed a native bound.

| Model | Workers | Vs fixed staged | Vs fixed native | Vs adaptive native | Both native |
| --- | ---: | ---: | ---: | ---: | ---: |
| Radial | 2 | 11/12 | 10/12 | 10/12 | 10/12 |
| Radial | 3 | 12/12 | 12/12 | 11/12 | 11/12 |
| Radial | 4 | 11/12 | 10/12 | 11/12 | 9/12 |
| Network | 2 | 10/10 | 3/10 | 1/10 | 1/10 |
| Network | 3 | 9/10 | 4/10 | 3/10 | 3/10 |
| Network | 4 | 9/10 | 7/10 | 8/10 | 7/10 |
| **Total** | | **62/66** | **46/66** | **44/66** | **41/66** |

At twelve particles the largest upper bound against fixed staged was +4.19% across the six comparisons. For the network it was +1.83%, down from +26.49% in the first collection. This resolves the regression against the previous staged implementation at that size. The network still exceeds both native bounds there.

Four comparisons exceeded the 10% regression bound against fixed staged. In each case the paired median change was below 10%. The evidence is insufficient to certify the bound.

| Model | Particles | Workers | Paired change | Upper | Rounds over 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Radial | 28 | 4 | −2.98% | +15.96% | 7/19 |
| Network | 28 | 4 | +0.77% | +18.49% | 6/19 |
| Radial | 60 | 2 | +1.01% | +11.28% | 6/19 |
| Network | 60 | 3 | +9.84% | +18.00% | 8/19 |

At 28, four workers now receive four equal seven-row regions. The original split was eight, eight, eight and four. At 60, the two affected plans retain eight-row regions. The 60-particle network timings ranged from 28.69 to 56.55 ms for fixed staged and 31.08 to 54.62 ms for adaptive staged. Both builds used the same declared affinity and CPU ceiling. These measurements cannot separate scheduling variation, generated code and other machine effects. All rounds remain in the archive.

### Evidence and scope

The [corrected receipt](verification/w04-adaptive/corrected/receipt.json) contains 5,566 processes and all 22 reference payloads. All outputs matched the direct CPU reference for their model and size, including clocks, energies, final fields and the network ID observations. References also matched between revisions and against published cases where available. The [resource record](verification/w04-adaptive/corrected/limits.json) shows no CPU throttling or memory limit events. The correction took 79.24 seconds. With the two initial launches, collection used about 237 seconds of the 300-second allowance. Compilation and offline replay are separate.

The [full comparisons](verification/w04-adaptive/corrected/comparisons.csv) include both native controls and the [timing table](verification/w04-adaptive/corrected/timings.csv) separates all four clocks. The [offline replay](../verification/w04/adaptive/audit_adaptive.py) verifies the schedule, grants, observations, event checks, exact ratios and budget. The correction reused the original inputs, so this is a regression check. No automatic selection, calibration or accelerator execution was measured. The [earlier worker ceiling result](W04-WORKER-CEILING-RESULTS.md) stays at 160/168.

## Original adaptive rule

The [first implementation](https://github.com/dingyisun0101/staged-physics/blob/82a204cb55cc62d80f49b4bef5aacdbc201efde8/src/radial.rs) reduced recurring time at 16 particles with three and four workers. At 12 network particles it made both the staged and native implementations slower. The [frozen protocol](https://github.com/dingyisun0101/staged-physics/tree/606481326968a74c23bfd2b82e28da7c65e76309/verification/w04/adaptive) covers twelve radial and ten network sizes at three widths. Each comparison uses 19 randomized paired rounds and 128 steps per process.

At 16 particles the four-worker upper bounds versus fixed staged were −7.47% for radial motion and −9.20% for the network. Both met the specified improvement check. The following percentages are paired medians against the fixed staged implementation and upper bounds against each independent native driver at the same width. All times exclude setup and completion.

| Model | Workers | Change vs fixed staged | Upper vs fixed native | Upper vs adaptive native |
| --- | ---: | ---: | ---: | ---: |
| Radial | 2 | −0.30% | +9.78% | +10.69% |
| Radial | 3 | −17.65% | −13.13% | +10.10% |
| Radial | 4 | −10.73% | −6.89% | +7.69% |
| Network | 2 | −0.60% | +21.05% | +21.29% |
| Network | 3 | −16.06% | −5.73% | +17.69% |
| Network | 4 | −24.29% | −1.22% | +8.58% |

Across all 66 combinations, 57 met the 10% bound versus fixed staged and 38 met it against **both** native implementations (29/36 radial, 9/30 network). Nine comparisons against fixed staged exceeded the bound. The radial cases were 12 particles with three workers and 20 and 28 with four. The network cases were 12 with all three widths, 20 with three and four, and 28 with four. At 20 and 28 with four workers the median changes favored adaptive execution but the paired upper bounds exceeded 10%. All 12 comparisons against fixed staged at 60 and 104 met the bound. The largest was +3.81%.

At 12 network particles the paired median changes against fixed staged were +9.93%, +22.28% and +24.76% in order of increasing width. The native driver also slowed by 11–22%. The new rule changed the previous two regions of eight and four into two regions of six or three regions of four. These observations motivate keeping the earlier size until the field contains at least two full eight-row regions. The data do not identify an exact crossover.

The [comparisons](verification/w04-adaptive/comparisons.csv) give all 330 ratios and exact decisions. The [durations](verification/w04-adaptive/timings.csv) separate setup, recurring, completion and total medians. The [receipt](verification/w04-adaptive/receipt.json) and [resource record](verification/w04-adaptive/limits.json) cover 5,566 matching outputs in 78.03 seconds.

### Interrupted launcher

The [first attempt](verification/w04-adaptive/interrupted/receipt.json) wrote all 5,566 outputs and the collector's completion record. The launcher exited with status 143 before recording final usage. Its [partial resource record](verification/w04-adaptive/interrupted/limits.json) includes the systemd scope summary of 79.475 seconds and a displayed peak of 82.2M. Before inspecting performance, the same seeded collection was repeated with output redirected and the timeout reduced to 205 seconds. The successful launch supplied the results above. Neither set of timings was pooled or extended.

The [audit](../verification/w04/adaptive/audit_adaptive.py) can inspect the first attempt separately with `--interrupted`. Its paired four-worker medians at 16 particles changed by −18.18% and −19.55%. The network upper bound versus adaptive native four was +10.30%, above the threshold. The principal run's pass at that setting is sensitive to sampling. Both attempts showed the 12-particle regression.
