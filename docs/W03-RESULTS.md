# W03 · Equilibrium and driven fluctuations

**The nine fixed cases passed on CPU and CUDA.** All 242 moment estimates met the [prespecified limits](../verification/w03/PROTOCOL.md). The main practical finding is that a stable BAOAB step can sample displacements accurately while appreciably underestimating kinetic energy. At the coarsest step, the upper half of the modes retained about 74% of their continuous equilibrium velocity second moment.

## Harmonic equilibrium

The chain has 256 sites with open ends, unit mass, unit tether stiffness, unit coupling, relaxation rate 1/2 and thermal energy 2. For each normal mode, normalize displacement and velocity by their continuous equilibrium standard deviations. Both normalized second moments then have a continuous target of one. The finite-step BAOAB target for displacement remains one. For full-step velocity it is $1-h^2\lambda_k/4$, where $\lambda_k$ is the mode stiffness. This follows by substitution in the [modal covariance recurrence](../verification/w03/PROTOCOL.md#independent-reference) and agrees with [Leimkuhler and Matthews, Section III](https://arxiv.org/pdf/1304.3269#page=9).

![Measured velocity second moments follow the finite-step curves. The upper modes lose more kinetic energy as the step increases.](verification/w03-velocity.png)

The figure shows host measurements with bars of two estimated standard errors. The table gives means **± one standard error**. CUDA gives the same displayed values. Each estimate uses 16 independently indexed trajectories, with 64 observations per trajectory after 64 time units of burn-in. Lag observations extend each run to time 1073. We estimate uncertainty from the 16 trajectory averages, preserving dependence within each trajectory. The bars describe sampling variability. The decision limits were fixed separately.

| Step h | Modes | Displacement second moment | Velocity second moment | Predicted velocity second moment |
| --- | --- | ---: | ---: | ---: |
| 1/64 | 0–127 | 0.99518 ± 0.00506 | 0.99589 ± 0.00514 | 0.99990 |
| 1/64 | 128–255 | 0.99708 ± 0.00500 | 0.99877 ± 0.00414 | 0.99974 |
| 1/4 | 0–127 | 1.00044 ± 0.00341 | 0.97175 ± 0.00397 | 0.97314 |
| 1/4 | 128–255 | 0.99708 ± 0.00437 | 0.93626 ± 0.00395 | 0.93335 |
| 1/2 | 0–127 | 1.00838 ± 0.00371 | 0.89436 ± 0.00298 | 0.89256 |
| 1/2 | 128–255 | 1.00097 ± 0.00380 | 0.73591 ± 0.00294 | 0.73341 |

At h = 1/64 the predicted upper-band deficit is 0.0260%, much smaller than the estimated standard error of 0.414 percentage points. The ensemble is consistent with that prediction. It cannot resolve such a small deficit directly. The two coarser steps expose its sign, scale and dependence on stiffness. Over all modes the analytic deficit is below 0.031% at h = 1/64 for this chain. No numerical correction was applied to velocity.

The isolated bath produced a normalized velocity second moment of 1.00296 ± 0.00316 against one. The one-unit lag product was 0.61012 ± 0.00208 against 0.60653. Across the stationary cases, the largest magnitude of an early-to-late second-moment change was 0.01550, within the 0.055 limit. All tested first moments, cross moments, lag products and undriven fourth moments passed. These are checks on selected moments over finite runs.

## Impulses and energy input

Each signed impulse adds or subtracts 1/32 in velocity after the interval. The jump supplies an extra source of fluctuations. The stationary predictions below include that source at every step, with h = 1/64. They use the same velocity units as the table above.

| Driven case | Measured velocity second moment | Predicted |
| --- | ---: | ---: |
| Isolated bath plus impulse | 1.03104 ± 0.00304 | 1.03149 |
| BAOAB plus impulse, modes 0–127 | 1.03315 ± 0.00374 | 1.03139 |
| BAOAB plus impulse, modes 128–255 | 1.02494 ± 0.00379 | 1.03123 |

For the signed and real impulse walks and the RK4 chain with impulses, the test compares growth at steps 256 and 512. Each case uses 512 independent trajectories grouped in 16 units. The largest absolute error in a normalized second moment was 0.01324, below 0.035. The two observations of a trajectory share its history. No equilibrium claim applies to these controls.

## Evidence and scope

The [measured revision](https://github.com/dingyisun0101/staged-physics/tree/796e8106c13f82f0e7849e8d34836d7a2ece4d71) used Rust 1.100.1, release binary64 arithmetic, native CPU instructions, one code generation unit, an i9-13900KF, an RTX 4090, CUDA 12.4 NVRTC and driver 580.196.07. Each provider consumed 1,352,818,688 site steps over 1,632 independent streams. The providers used matching coordinates and are paired comparisons. Their sample counts cannot be added for inference. All recorded step and event coordinates and independently derived seeds matched.

The three finite controls matched byte for byte across providers. Native thermal transforms can round differently. The maximum difference between corresponding thermal aggregate means was $4.45\times10^{-16}$ or less. Reprocessing the two raw field files reproduced the archived JSON byte for byte. These observations cover the specified model, sampled statistics, step sizes and providers. They do not certify arbitrary force laws, distribution tails or cross-device bitwise thermal replay.

The [numeric table](verification/w03-moments.csv) contains every measurement, standard error, prediction and tolerance. The [receipt](verification/w03.json) retains per-group statistics, raw field digests and build identifiers. The [resource record](verification/w03-limits.json) retains limits and usage with local command paths and scope identity omitted. The [reproduction guide](../verification/w03/README.md) covers offline checks and generating the fields again.
