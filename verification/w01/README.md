# W01 native reference protocol

This independent fixture measures the [open, tethered spring chain](https://github.com/dingyisun0101/staged-compute/blob/ba5683803ea6fa7b2377133c260c4814ce721ee3/docs/IMPLEMENTATION-PLAN.md#first-cross-library-workload). It has no staged dependencies. It supplies comparison data for the rewrite. A future staged comparison must measure fresh matched native runs.

## Scientific contract

Use dimensionless displacement q, velocity v, unit masses and unit restoring stiffness. Start the acceleration at −q. Add c times the left neighbor displacement minus the local displacement, then the corresponding right contribution. Omit missing neighbors. Use c = 1 for timings and c = 0 for an independent-oscillator control. Evaluate both derivatives (v, acceleration) at the four classical RK4 stages with fixed h = 1/64. For a state y and stage derivatives k₁ through k₄, the final addition is (h/6) times (((k₁ + 2k₂) + 2k₃) + k₄). Use binary64 throughout, with no contraction or reassociation.

For the three-mass check start with q = (1, 0, 0) and zero velocity. The three modal amplitudes are (1, 1, 1)/3, (1, 0, −1)/2 and (1, −2, 1)/6. Their squared frequencies are 1, 1+c and 1+3c. Multiply each amplitude by cos(ωt) for displacement and −ω sin(ωt) for velocity. At t = 1, require successive maximum errors in the six components to decrease by factors between 14 and 18 under step halving from 1/16 to 1/64. The finest error must be below 1e−7. Check both couplings.

For the other cases use zero-based site i with q = ((17i mod 251) − 125)/128 and v = ((31i mod 127) − 63)/256. Preserve the same starting values for every repetition. The patterns exercise both signs, nonzero initial velocities and asymmetric ends. There are no random draws.

At each observation assign the spring to its left site. Sum 0.5 × ((v² + q²) + c × (q_right − q)²) with the last site's spring contribution zero. Reduce groups of 256 in index order, padding with zero. Add upper halves to lower halves at strides 128, 64, …, 1, then repeat on block totals. Retain initial energy. Return each scheduled energy to the host and obtain both final fields. Require finite outputs, relative energy drift below 1e−6 and bitwise agreement with the discrete reference for this fixed arithmetic. The convergence check separately tests integration error.

## Workloads and evidence

| Case | Sites | Steps | Observation period |
| --- | ---: | ---: | ---: |
| compact | 65,536 | 2,048 | 64 |
| large | 1,048,576 | 512 | 64 |

Use one CPU thread, a resident four-worker CPU pool and one CUDA device as separate grants. Pin the single thread and CUDA caller to logical CPU 2 and the four workers to the set 0, 2, 4, 6. Run one job at a time within the existing resource limits. Both native kernels fuse the RK4 stages by recomputing neighboring derivatives over a five-site window. Reflect the two exterior samples about each end bond to implement missing neighbors. The reference instead evaluates all four stages over whole arrays and assembles equal and opposite bond forces.

Before timing, verify each implementation against the independent full-state reference. Check open ends and a partially filled reduction block. For each timed case, run a complete warm-up per candidate and then seven complete fresh-process repetitions per candidate. Rotate the candidate order by one each round. Stop after seven rounds. Abort on failure or disagreement. Keep every measurement. Report median recurring time and range as descriptive native baselines.

Setup includes host input generation, provider initialization, allocation, initial transfers, compilation, graph preparation and initial energy. Recurring wall time includes all steps, dispatch, reductions, synchronized scalar readbacks and validation of scheduled energies. Completion includes recovering final fields and dropping backend resources. Report their sum separately. Binary evidence export and independent comparisons follow the timers. Store the initial and scheduled energy trace followed by final q and v in little-endian binary64 order.

The individual grants do not establish the best strategy for a combined CPU and GPU grant. No mixed implementation or staged measurement is implied. The [V02 and V03 requirements](https://github.com/dingyisun0101/staged-compute/blob/ba5683803ea6fa7b2377133c260c4814ce721ee3/docs/IMPLEMENTATION-PLAN.md#verification-and-performance-baselines) apply later to paired comparisons.
