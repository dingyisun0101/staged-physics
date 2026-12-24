# W04 · Adaptive CPU force regions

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
