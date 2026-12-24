# W04 · Why 16 particles underuse the shared CPU pool

**The force pass has only two regions for four threads.** With four workers selected, reducing each region from eight rows to four cut median recurring time by **20.24% for radial motion** and **23.99% for the spring network** in paired runs. This also sped up the independent driver. Against the faster four-row native implementation, staged execution took 4.88% and 7.40% longer, respectively.

The narrower network plans still had substantial overhead. Four-row regions alone cannot address all eight misses in the [worker ceiling study](W04-WORKER-CEILING-RESULTS.md). That study remains at **160/168**. This CPU diagnostic forced worker choices and left the production implementation, calibration and scored panel unchanged. The [later adaptive implementation](PARTICLES.md#serial-and-parallel-cpu-placement) postdates these measurements.

## Force regions and recurring work

The table shows uninstrumented medians in milliseconds per 128 steps at 16 particles. The last two columns use the median of the ratios within each of 41 randomized rounds. Setup and completion are separate. For example, the four-row staged network with four workers took 0.101 ms to set up, 1.814 ms to run and 0.005 ms to finish.

| Model | Selected workers | Shared, 8 rows | Shared, 4 rows | Native, 4 rows | Change within shared | Shared vs native at 4 rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Radial | 2 | 2.198 | 1.946 | 1.976 | −11.02% | −1.33% |
| Radial | 3 | 2.190 | 1.957 | 2.043 | −10.74% | −3.71% |
| Radial | 4 | 2.192 | 1.750 | 1.670 | −20.24% | +4.88% |
| Network | 2 | 2.398 | 2.395 | 2.016 | −0.01% | +18.74% |
| Network | 3 | 2.389 | 2.400 | 2.130 | +0.34% | +12.74% |
| Network | 4 | 2.391 | 1.814 | 1.683 | −23.99% | +7.40% |

The [radial law](../src/radial.rs) owns the rows in both models. At eight rows the three limits all expose two regions. At four rows a full four-thread grant can work on four regions. The [dispatcher](https://github.com/dingyisun0101/staged-compute/blob/8c8c99534577ce9be3923e9b950b81ab81a58158/src/transition.rs#L95-L126) groups four regions into two folds under either narrower limit, since both round up to two regions per fold. A selected limit of three can therefore leave only two independent jobs. The radial improvement for those limits shows that the number of jobs alone cannot explain every timing difference.

Using a single 16-row region retained the outer pool and removed the staged split within each force pass. It increased recurring time by 37.77% for shared four in radial motion and 29.68% for the network. In the other direction, native four gained 22.90% and 26.37% with four-row regions. The fastest measured native pool moved from two threads to four for both models. Retaining the eight-row native reference would overstate the benefit to staged execution.

## Pool capacity at fixed selection

For the original eight-row regions, lower only the staged grant ceiling to the selected width. This provisions a smaller executor through the existing API. The same two force regions remain available. Each entry gives a paired median difference in microseconds per 128 steps, followed by ranks 14 and 28 of the sorted differences.

| Difference | Radial µs | Network µs |
| --- | ---: | ---: |
| Shared 2 minus exact 2 | +226.51 [211.49, 243.30] | +294.28 [279.32, 312.77] |
| Shared 3 minus exact 3 | +115.96 [101.58, 141.65] | +159.38 [144.29, 168.43] |
| Exact 2 minus native 2 | −1.06 [−13.58, 7.74] | +89.68 [81.24, 104.31] |
| Exact 3 minus native 3 | +0.38 [−15.26, 18.87] | +112.93 [104.27, 129.32] |

The radial gap largely disappeared with the smaller executor. The network retained 4.46% and 5.35% paired overhead against the matching native pools. The capacity comparison includes all recurring consequences of the grant, including how Rayon schedules work. It does not measure idle-thread cost independently.

## Where the network time went

A separate build timed four disjoint sections of the [network step](../src/network_dynamics.rs) and [native step](../verification/w04/network/cpu.rs) with eight-row regions. Each entry below is a paired median difference in microseconds over the whole run. The geometric span covers the calculation and its join on each of 512 passes. It includes native accumulation into the force table. The boundary covers exact connection selection and any velocity update, including staged reconstruction of live rows. Other work includes RK4, copying and publishing fields, observations, outer scheduling and probe costs.

| Difference | State and order | Geometric force | Live springs | Boundary | Other | Recurring |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared 2 minus exact 2 | +0.95 | +280.88 | +2.10 | +2.84 | +21.74 | +309.35 |
| Exact 2 minus native 2 | +1.98 | +92.50 | +3.75 | +18.40 | +7.73 | +118.16 |
| Shared 4 minus native 2 | +2.86 | +366.01 | +5.72 | +21.65 | +28.83 | +421.94 |
| Shared 4 minus native 4 | +2.66 | +88.75 | +4.71 | +19.72 | +21.38 | +135.04 |

The geometric pass accounts for the largest measured difference. Network preflight recorded eight updates in 128 steps. The [native boundary](../verification/w04/network/boundary.rs) can return early when membership is unchanged. Staged execution still validates state, reconstructs the live rows and applies impulses. These differences merit attention after force partitioning. The probes cannot assign each difference to a single instruction or mechanism.

Instrumentation increased paired recurring medians by 0.85–3.02% across the eight plans. The uninstrumented shared-four gap against native two was 384.34 µs, compared with 421.94 µs with probes. Use the uninstrumented comparisons for performance. Phase medians need not sum to the median of the total.

## Implications for the refactor

Keep the shared pool and test region sizing in the physics kernel first. Both models already use that kernel. A candidate should expose enough regions for the selected concurrency on small fields, preserve partner and error order and avoid adding work to larger fields. In particular, test uneven row counts and the two narrower grants. A fixed four-row rule leaves two network gaps, and these data do not establish a crossover size. The independent reference must receive equivalent partition choices. A change to scheduling requires fresh calibration and separate validation before making any claim about Automatic.

## Evidence and limits

The [frozen diagnostic](https://github.com/dingyisun0101/staged-physics/tree/b565edc4db16f6141a432319c2ac8f906949a00e/verification/w04/small) ran in 8.12 seconds including preflight, warm-up and collection, within the 300-second budget. All 2,408 raw outputs matched the published reference bytes for their model. Those bytes cover the clocks, nine observations and final fields, including network IDs and the issue counter at observation boundaries. Native preflight counted eight formations, five retirements, 56 surviving link-steps, three contested quartet-steps and eight updates with nonzero impulses. Staged correctness uses the serialized observations and fields. Only the native driver collects those event counts.

One Intel Core i9-13900KF ran one process at a time with affinity to logical CPUs 2, 4, 6 and 8. The [resource record](verification/w04-small/limits.json) shows no CPU throttling or memory limit events. The [receipt](verification/w04-small/receipt.json) contains all timings, executable hashes, selected widths, estimates and numerical digests. The [replay](../verification/w04/small/audit_small.py) reproduces the [full tables](verification/w04-small/tables.md) offline. Under independent continuous sampling, each interval has 97.25% coverage for its median. Timing drift can correlate rounds and coverage is per comparison. No accelerator, larger field or automatic choice was measured here.
