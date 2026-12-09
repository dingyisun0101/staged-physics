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

## Measured operation rounds

Eight operation rounds completed 72 bounded cases per backend, with the same
CUDA-capable executable used for CPU and mixed within each round. Mixed detected
an admitted RTX 4090, but every physical case recorded zero device launches and
transfers. These are CPU fallback measurements, not physical GPU acceleration.

| 4,096-entry operation | Initial round | After derived indices | Final round |
| --- | --- | --- | --- |
| Spring breaking | 20–24 ms | 0.28–0.32 ms | About 72–83 microseconds |
| Spring healing | 24–29 ms | 0.51–0.61 ms | About 0.42–0.50 ms |
| Integral Ising energy | 2.89 ms | 0.079–0.112 ms | Same scale |
| Network transition | 26–27 microseconds | Same scale | CPU about 13–14 microseconds |
| Spring acceleration | About 250–293 microseconds | Same scale | About 53–59 microseconds |
| Euler variants | About 101–117 microseconds | Same scale | About 27–30 microseconds |
| Box constraints | About 144–176 microseconds | Same scale | About 21–42 microseconds |
| Linear drag | About 108–117 microseconds | Same scale | About 29–31 microseconds |
| Langevin | About 178–202 microseconds | Same scale | About 138–165 microseconds |
| Composed particle transition | About 380–400 microseconds | Same scale | About 91–98 microseconds |

Duplicate validation uses sorted derived indices, and healing uses a membership
index without changing candidate traversal. Both preserve edge folds, strict
comparisons and checkpointed vacancy reuse. The final threshold kernel selects
a contiguous native slice once; sparse/strided input retains its logical iterator.
No public API or dtype requirement was added for these optimizations.

Fandong initially rebuilt its immutable mathematical adjacency cache each step:
approximately 1.1 ms per 16,384-node transition. Retaining one cache per run reduced
this to 135–141 microseconds. After the threshold improvement, full CPU trajectory,
replay and representative final states pass exactly with one/four workers and both
precisions, at approximately 83–91 microseconds. DSES's current representative
replacement cost is about 1.45–1.47 times the archived timing; its ring Fourier
statistics cost is about 1.2–1.3 times. These comparisons use saved historical
measurements, not a contemporaneously rebuilt old producer.

OmniFluid's observation adapter exposed a separate quadratic refill of its legacy
spring map. The adapter now composes existing value updates for matching topology,
or creates an independent replacement projection when topology changes. The complete frozen CPU comparison passes after that change in both precisions
and one/four workers. The endpoint proof cache subsequently reduced full transition
cost by about 25–30%; it remains above the gate. Later native remodeling, drag,
thermal-noise and material-coupling paths require a fresh project measurement. Three complete
project measurement rounds in each backend remain pending. Sparse throughput and
OmniFluid's all-pairs healing capacity are not covered by the dense chain workload.

The last two rounds use one shared physical loop for contiguous slices and logical
views. Breaking writes only activity/history; clamp and periodic boundaries write
only positions. These changes improve both independent composition and repeated
execution cost. The final round uses the published math 0.2.0 registry dependency.
[All eight measurements](verification/operation-performance.json) retain compiler,
source/lock hashes, preparation/initialization/step costs and backend counters.
The [final kernel receipt](verification/final-kernels.json) records all 22 focused
commands, 34 tests, strict all-feature Clippy and the enforced resource ceiling.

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
