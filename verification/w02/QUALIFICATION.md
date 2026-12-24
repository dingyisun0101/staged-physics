# W02 · Stochastic execution under load

## Fixed workload

Test whether each supported spring-chain schedule meets [V02 and V03](https://github.com/dingyisun0101/staged-compute/blob/e0c900bb949f9622d94cc8542724271a54b20566/docs/IMPLEMENTATION-PLAN.md#v02--qualify-sustained-runtime-with-a-one-sided-confidence-bound). This is an execution-cost comparison. It makes no equilibrium or statistical quality claim. The tested operations are transitions of the staged physics API. Pure mathematical subexpressions are evaluated in their consuming law.

Use 131,072 dimensionless sites, unit mass, unit tether, coupling one, open ends, fixed interval 1/64. Use the [W01 initial fields and energy tree](../w01/README.md). For local operations keep only velocity. Follow the [physical equations and step order](../../docs/STOCHASTIC.md). For the bath use rate 0.5 and thermal energy 2. Prepare the decay and scale once in binary64 using exp and expm1. Use the indexed v1 mapping with root 73, independent case `w02`, replicate zero, resolved seed 9921301668333747282. Every sample uses component zero and its global site index. The thermal purpose `w02.heat` starts at event 11. The jump purpose `w02.jump` starts at event 23. Use the high bit of word zero to select +1 for one or −1 for zero. For the separate real law use the binary64 uniform from draw zero and evaluate (2u − 1). Multiply the selected value by 1/32 in momentum units.

| Case | One step | Steps |
| --- | --- | ---: |
| word | signed impulse | 512 |
| real | centered uniform impulse | 512 |
| bath | isolated thermal interval | 256 |
| bath-word | isolated thermal interval then signed impulse | 256 |
| rk4 | deterministic RK4 | 512 |
| rk4-word | RK4 then signed impulse | 512 |
| baoab | full BAOAB | 256 |
| baoab-word | full BAOAB then signed impulse | 256 |

Start with host-resident data. End each 64-step period at a checked synchronous boundary. Return initial and every scheduled mechanical energy on the host for chains. Local velocity laws have no position or energy observation. Return every final field and active next event at completion. Charge input generation, declarations, placement, compilation, allocation, initial transfers and initial observations to setup. Charge all repeated launches, checks, synchronization, scheduled reductions and transfers to recurring work. Charge final readback and teardown to completion. Record all three and their sum in wall-clock nanoseconds. Serialize and check outside the timers.

## Reference and grants

Use a separate native executable with no staged dependencies. Use the W01 five-site RK4 CPU stencil and CUDA register method, direct independent indexed draws, two-pass BAOAB and local laws specialized to their schedules. Compare full outputs before accepting timings. Require bitwise CPU agreement with a whole-array reference using bond assembly and separate BAOAB stages. Require exact staged versus native payloads for each fixed provider and repeatable native digests. Native CUDA normals can differ from host normals. Compare CUDA and mixed to the oracle with absolute plus relative tolerance 2e-11 × (1 + |reference|) for every thermal value, exactly for clocks and for nonthermal payloads. Reject nonfinite results.

Use one bounded job at a time with [the verified resource wrapper](../../tools/limited_run.py). Pin one CPU thread and the CUDA-only caller to CPU 2. Pin the four-worker, mixed and automatic modes to 0,2,4,6. Use CUDA device 0, release builds with native CPU instructions and one code generation unit, no fast math or contraction. CPU1 compares against serial native. CPU4 compares against both native CPU modes. Required GPU compares against native CUDA. Automatic compares against all four native strategies. Use projection rates fixed before qualification and report the actual dispatch. Include a concurrent native split with an aligned CPU prefix and CUDA suffix. Exchange 128-site halos for chains each period. Use the same host thermal values for overlapping halo sites on both processors. Local laws need no halo. The split assigns 2,048 thermal sites, 16,384 nonthermal chain sites or 4,096 isolated impulse sites to the CPU. The projection uses 1,000 CPU and 200 GPU picoseconds per site and fixed costs of 0 and 1,000 ns respectively. These are placement inputs, independent of measured timings.

## Sampling rule

Use the [W01 paired design](../w01/QUALIFICATION.md). A full untimed-for-acceptance development check can identify defects or optimization opportunities. Freeze implementation, configuration and protocol before qualification. One complete warm-up per implementation and case, then 19 randomized complete fresh-process blocks per case using Python shuffle seed 20261224, shuffling both cases and implementations. Score only recurring time. Save every result in execution order. Stop for failed execution, wrong provider, invalid timing or mismatched payload. Preserve partial evidence. No trimming, extension or early acceptance. A new qualification requires a documented change.

For every eligible pair sort the 19 exact staged/native ratios. The 14th order statistic gives a one-sided upper bound on the population median with 96.82% coverage assuming independent rounds. Accept only when 10 times its numerator is at most 11 times its denominator. All comparisons must pass separately. Report medians, upper bounds, setup, recurring, completion and total time. Intervals are individual and background load or thermal dependence may reduce coverage. The finite set of strategies and this size cannot establish performance on arbitrary workloads or other machines.
