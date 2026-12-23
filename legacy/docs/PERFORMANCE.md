# Performance qualification

The phase 4 gate is reasonably comparable scientific workload cost, after
correctness. A successful microbenchmark, CPU fallback, compile or device discovery
does not establish that gate. Keep setup, repeated transitions, observations,
checkpoint capture and storage choices distinct. Do not change reduction order,
strict decisions, event coordinates or capacity requirements to improve a ratio.

`examples/performance.rs` is opt-in qualification tooling. It builds the same
CUDA-capable executable for CPU and mixed runs. It reports preparation,
initialization and warm transition latency separately, for 32 and 4,096 entries,
both real precisions, and scalar cases. Integer Ising energy has a separate exact
integer case. The sample count is bounded; this is not an endurance test. Numerical
correctness and invalid-domain coverage come from the independent consumer tests.

| Physical operation | Measurement |
| --- | --- |
| Spring and power-law radial force | Two standalone scalar law cases |
| Clear acceleration, linear drag, spring accumulation | Separate particle cases |
| Explicit and semi-implicit Euler | Separate particle cases |
| Clamp, periodic and reflecting box constraints | Three separate particle cases |
| Independent spring breaking and healing | Separate topology cases |
| Langevin substep | Persistent counter and indexed random stream |
| Energy and thermal energy | Two kinetic observable cases |
| Clock advancement | Standalone time/count case |
| Ordered categorical copying | Complete coupled event batch |
| Strict thresholding and neighborhood reduction | Synchronous network transition |
| Integral Ising energy | Exact spins/fields/couplings with independent widths |
| Composed particle dynamics | Force/integration/clock transition |

The three downstream cores add realistic project rules, setup and required public
observations: OmniFluid 4,096 particles and three physical regimes, DSES 16,384
sites and four replacement laws plus ring statistics, and Fandong 16,384 nodes
and three weight amplitudes. The frozen final states are checked alongside timing;
historical producers are not rebuilt. CPU affinity must match each declared
one/four-worker case. Record current source/locks and compare archived timing as
historical evidence, with its actual hardware/compiler/resource conditions.

Mixed qualification requires a detected admitted device, and retains the backend
report, actual GPU launches and transfer accounting. Zero launches means the
automatic policy executed on CPU; it must be reported that way. Physical Rust
callbacks have CPU implementations. Built-in mathematical dependencies retain
normal placement. There is no promise that arbitrary physical callbacks lower to
CUDA or that GPU placement improves a small host-observed operation.

Run all builds and measurements under `tools/limited_run.py`, with one active heavy
job, at most 30% CPU/RAM, and bounded device payload. The current helper caps CPU
at nine equivalents and memory at 8 GiB on the qualification machine. Preserve
frozen baseline assets; remove only marked disposable sources and task-owned raw
candidate results after exact verification. The shared compiler cache is reusable.

## Current independent-review candidate

The [stack-review report](STACK-REVIEW-FIXES.md#source-matched-performance) and
[source-matched receipt](verification/stack-review-fixes.json) identify the final
Git numerical owners, three new operation samples per mode, complete spring
timings and actual 30% MPS cap. The release build and measurements use Rust
1.100.1/FAT LTO/one codegen unit. Compared with the preserved Rust 1.97 operation
medians, observed median step ratios span 0.139–0.996; compiler differences prevent
attributing that range solely to these changes. No baseline producer was rerun.

Large springs take 56.65–57.73 ms in warmed mixed runs against 120.02–121.75 ms
on CPU, including setup and final observations. The first large mixed run takes
141.27 ms against 125.21 ms CPU. Actual callbacks/transfers and unchanged numerical
tolerances are recorded. Earlier measurements below retain their original source,
compiler and device limits and are not relabeled as this final candidate. Current
DSES/Fandong qualification is [recorded separately](verification/stack-review-downstream.json):
median step ratios are 0.967–1.242 and 1.000–1.349 against preserved historical
costs respectively. These cases use CPU in both modes, with actual zero GPU
callbacks/transfers. Current mixed/CPU step ratios stay within 1.049, while mixed
backend creation has a separately recorded 57–71 ms median. Final snapshots and
JSON verification are outside model setup/step timers. OmniFluid's earlier
projection results remain historical evidence.

## Earlier automatic placement of dense linear springs

The [spring example](../examples/automatic_springs.rs) compares CPU with automatic
mixed placement on the same dense fixed network and native f32 initial state. It
prepares and instantiates one run per sample, executes six steps, then observes
both positions and velocities. The report separates context creation, preparation
and instantiation, and evolution with final observations. Total time includes
those three phases. Both modes use the same physical equations and initialization
recipes. Each paired sample checks every final entry within an absolute tolerance
of `2e-5`, and reports actual launches and transfer counts and volumes.

Build the optimized example with
`cargo build --release --locked --features particles,stochastic,serde,cuda --example automatic_springs`.
Run it under the CPU cap and a private CUDA MPS cap, passing the admitted GPU
payload limit in bytes and the number of paired samples. This build enables math's
native dense product. Supply loadable cuBLAS and NVRTC runtimes to qualify the CUDA
path. The example without arguments runs the small CPU case.

The [measured samples](verification/automatic-spring-placement.json) use an
RTX 4090 under the 60% CUDA MPS ceiling (76 of 128 SMs) and a verified quota
of nine CPU equivalents under the 30% CPU ceiling. These are medians of five
pairs, with each pair using the same input and six steps.

| Particles × components | CPU total | Automatic mixed total | Mixed GPU launches |
| --- | ---: | ---: | ---: |
| 16 × 8 | 0.064 ms | 0.087 ms | 0 |
| 2,048 × 256 | 119.85 ms | 52.10 ms | 12 |

The large mixed run was 2.30× faster at the median. The first large pair took
134.63 ms on CPU and 119.84 ms in mixed mode, including the first numerical CUDA
launch. CUDA runtime admission had already occurred in the small case. The large
case uploaded 28 MiB and downloaded 12 MiB per run. Explicitly retaining the fixed
coefficient matrix lets its device copy survive all six transitions. Before that
change, the same mixed case uploaded 108 MiB and took a median 155.82 ms. Velocity
and position updates still execute on CPU in this run. Across both workloads the
maximum absolute differences were `2.39e-7` in position and `2.99e-7` in velocity,
rounded up. These timings cover the dense linear spring model. OmniFluid's
archived dynamics use their existing physical callbacks.

## Earlier measured operation rounds

Nine operation rounds completed 72 bounded cases per backend, with the same
CUDA-capable executable used for CPU and mixed within each round. Mixed detected
an admitted RTX 4090, but every physical case recorded zero device launches and
transfers. These are CPU fallback measurements, not physical GPU acceleration.

| 4,096-entry operation | Initial round | After derived indices | Final round |
| --- | --- | --- | --- |
| Spring breaking | 20–24 ms | 0.28–0.32 ms | About 24–28 microseconds |
| Spring healing | 24–29 ms | 0.51–0.61 ms | About 0.26–0.31 ms |
| Integral Ising energy | 2.89 ms | 0.079–0.112 ms | Same scale |
| Network transition | 26–27 microseconds | Same scale | About 7.5–8.6 microseconds |
| Spring acceleration | About 250–293 microseconds | Same scale | About 31–34 microseconds |
| Euler variants | About 101–117 microseconds | Same scale | About 12–16 microseconds |
| Box constraints | About 144–176 microseconds | Same scale | About 13–28 microseconds |
| Linear drag | About 108–117 microseconds | Same scale | About 14 microseconds |
| Langevin | About 178–202 microseconds | Same scale | About 110–141 microseconds |
| Composed particle transition | About 380–400 microseconds | Same scale | About 47–52 microseconds |

Duplicate validation uses sorted derived indices, and healing uses a membership
index without changing candidate traversal. Both preserve edge folds, strict
comparisons and checkpointed vacancy reuse. The final threshold kernel selects
a contiguous native slice once; sparse/strided input retains its logical iterator.
No public API or dtype requirement was added for these optimizations.

Fandong initially rebuilt its immutable mathematical adjacency cache each step:
approximately 1.1 ms per 16,384-node transition. Retaining one cache per run and
using admitted independent row work reduced the complete workload to roughly
1.06–1.40 times the archived cost across both precisions, one/four CPUs and both
modes. DSES now generates independent indexed pairs in the same admitted scope,
then applies events in their original order. Its full replacement/Fourier cases
measure roughly 0.98–1.28 times the historical cost. These comparisons use saved
historical measurements, not a contemporaneously rebuilt old producer.

OmniFluid's adapter exposed a quadratic refill of its legacy spring map. It now
composes existing removals/value updates when the remaining order agrees, or
creates an independent replacement projection for new/reordered connections.
Current native reads, endpoint proofs and scoped thermostat rows further reduce
cost while preserving exact trajectories and indexed draws.

All three projects pass the full trace/replay and representative final-state
checks in both precisions with one/four CPUs. Three measurement rounds per backend
also pass every exact final-state check. The
[historical candidate receipt](verification/project-performance.json) identifies
captured source/locks, timing samples, historical ratios and actual backend reports.
It uses published registry math 0.2.1 and the checked physical source pinned by
the downstream manifests. OmniFluid's selected source also includes independent
bulk particle observations and scoped indexed positional noise.

OmniFluid's remaining gate is explicit:

| Complete workload | One CPU / historical | Four CPUs / historical |
| --- | --- | --- |
| Thermostat | 1.61–1.68 times | 1.20–1.31 times |
| Archived dynamics | 1.62–1.72 times | 1.26–1.37 times |
| Masked dynamics | 1.18–1.25 times | 1.08–1.12 times |

The ranges span both precisions and CPU/mixed placement. The one-CPU thermostat
and archived-dynamics gate remains open; other projects' improvements do not close
it. Bulk projection and independent row work improve cost without changing any
public API. The private edge fold is being investigated separately. Sparse
throughput and OmniFluid's all-pairs healing capacity are not covered by the dense
chain workload.

The later rounds use one shared physical loop for contiguous slices and logical
views. Breaking writes only activity/history; clamp and periodic boundaries write
only positions. These changes improve both independent composition and repeated
execution cost. Round nine uses the published math 0.2.1 registry dependency.
[All nine measurements](verification/operation-performance.json) retain compiler,
source/lock hashes, preparation/initialization/step costs and backend counters.
The [registry kernel receipt](verification/registry-math-0.2.1.json) records all 22
focused commands, 40 tests, strict all-feature Clippy and the enforced resource ceiling.

The endpoint cache proves canonical uniqueness only for unchanged active slots.
New activations and endpoint edits revalidate; current rest lengths and distance
windows remain checked. Its admitted factory allocates independent derived state
for every launch/restore. Remodeling reads only the used vacancy-history prefix,
and selects dense slices or logical addressing before the same transition. Drag
and thermal noise use the same addressing specialization without changing their
arithmetic, indexed draws or checkpointed counters.

The last API-only adjustment makes `with_search_bounds` attach dependencies in
place. Operation round eight precedes that signature adjustment; subsequent full
project qualification identifies and exercises the revised source.

## Preparing once and observing at the required boundary

The legacy OmniFluid control defers mathematical preparation until its first timed
step, then projects all native particle/spring fields and statistics after every
transition. Those costs remain in the comparison above. They are not intrinsic
requirements of the mathematical run or the physical algorithms.

A supplemental probe composes existing operations: prepare and instantiate before
the transition timer, advance 100 times, and publish every required particle,
spring and statistic value at transition 100. The equations, parameters, indexed
draws and final outputs are unchanged. Four full trace checks and three CPU plus
three mixed rounds in both precisions and one/four CPUs pass exactly. A second
scenario prepares before timing but retains observations at every step.

| Final-observation composition | One CPU / historical native step | Four CPUs / historical native step |
| --- | --- | --- |
| Thermostat | 1.30–1.32 times | 0.89–1.05 times |
| Archived dynamics | 1.33–1.38 times | 0.97–1.06 times |
| Masked dynamics | 0.77–0.83 times | 0.67–0.76 times |

Preparation takes about 4.6–5.3 ms in this composition. Including that setup and
all 100 transitions with the required final observation, complete-task cost is
about **0.69–1.41 times** the saved native cost. This meets the rough comparability
gate for the normal staged composition. Preparing before timing while still
projecting every step leaves a one-CPU gap: about 1.57–1.61 times for the thermostat
and 1.58–1.66 times for archived dynamics. Observation cadence is a meaningful
workload requirement; the final-observation result does not establish parity for
applications requiring full host projections every step.

[The complete supplemental receipt](verification/observation-composition.json)
retains setup/transition samples, both policies, source hashes, actual backend
reports and limits. [The exact test-only patch](verification/observation-composition.patch)
changes preparation and observation timing in the existing qualification harness;
it adds no product API and is removed from the disposable sources after measurement.
The shipped legacy Workflow adapter still projects every step. Its migration to
the existing sampled-observation protocol remains outside this numerical-core work.

A [two-component private specialization](verification/dimension-experiment.json)
also preserved all frozen outputs but gave only about 2–4% one-CPU improvement
with inconsistent four-CPU results. It was removed. The shared physical loop and
public API remain simpler; no additional dimension-specific method is shipped.
