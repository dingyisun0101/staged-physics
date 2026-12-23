# Independent stack review: implemented fixes

The review covered execution, mathematics, physics, Scientific Workflow and the
current DSES/Fandong adapters. These changes preserve the existing equations,
integer checks, RNG coordinates, update order and precision choices. They add no
numerical worker pool. The numerical libraries remain usable without Workflow.

The coordinated development sources are compute `90f6bb9`, math `bee204c`,
Workflow runtime `61eac53`, and the PiP caller-indexed sampling adapter `fae0eb8`.
Physics selects the exact mathematical owner in its manifest and lockfile.
These are development Git dependencies; previously published versions and old
package receipts are separate artifacts.

## Disposition of all eleven findings

| Finding | Owning change | Verification |
| --- | --- | --- |
| 1. Whole-machine admission and hidden numerical pools | Workflow admits `BackendManagedNativeCpu` tasks by their requested capacity. One bounded compute context retains that allocation; model descendants reuse its clone. Scoped native work uses the maintained backend pool, with independent grants reserving separate lanes. Same-grant nesting runs inline; unsupported cross-grant/full-backend nesting errors before acquiring another gate. DSES runtime maps/FFT and Fandong initialization no longer start global Rayon. | Compute resource consumer tests; fresh-process downstream admission tests; real Workflow fixture under both policies. Full JIT/mixed work retains its exclusive admission path. |
| 2. Physical reductions require mutable state updates | Kinetic and Ising descriptions compose into math's existing prepared observation mechanism. They evaluate against current state when observed, without committing a transition or retaining a dummy result in model state. | Three public physics observer tests; live-state/restore/ownership tests in math; actual sampled Workflow records. |
| 3. Snapshot ownership conflicts with recording | Consuming `into_native_values` moves a complete dense snapshot's allocation into an owned `Vec`. Workflow records that ordinary owned value. Sparse/compact snapshots explicitly expand when requested; ABI mismatch errors instead of casting. | Allocation-identity/signed-zero tests; velocity records through real artifact readers; Fandong influence extraction uses the consuming path. |
| 4. Encoding grows before queue admission | Workflow caps serialization before growing its buffer. A bounded staging fast path spills excess records to one private RAII file. All due records are encoded before submission or marker advancement. | Writer limits, multi-observable serialization failure and spill cleanup tests. This guarantees serialization failure atomicity, not rollback of arbitrary storage failures. |
| 5. Assignments allocate for the whole graph | Math compiles compact selected plans, reuses per-run scratch, clears aliases on errors/unwind, and touches only the active selection. Safe sole-owner complete dense results swap their payload into the destination. Read-only observers enumerate only selected input buffers. | Retained/selection/checkpoint tests; unrelated-branch GPU fixture; publication/alias checks; observer input-enumeration tests. |
| 6. CPU/GPU startup and transfers swamp useful work | Native scopes avoid full-backend arena serialization and lazy JIT startup. Mixed placement accumulates bounded measured CPU rental credit to amortize cold device setup, keeps reusable inputs resident, and removes redundant inter-node completion. Only actual successful GPU use marks the device warm. | Eight actual math CUDA tests, CPU/mixed operation samples and complete dense-spring timings below. Cold startup remains visible; no universal speedup is claimed. |
| 7. Progress scans every member for every member | Workflow aggregates ensemble progress once after the completed unit step. | Focused ensemble progress/lifecycle regressions; existing completion semantics retained. |
| 8. Native matrix products require unrelated algorithms | Math's `matrix-products` feature owns the internal dense provider. Physics particles enables that lower feature directly. Scalar-only use remains independent. | Isolated math feature/provider checks and 22 minimal physical tests without categorical/stochastic features. |
| 9. Sparse matrix action forces sparse output | Standard matrix-vector products default to a dense result, including sparse operators; an explicit sparse destination remains authoritative. | Rectangular dense/sparse action tests, explicit sparse-output regression and CUDA sparse-provider checks. |
| 10. Ising widens and sorts on every call | Each run owns admitted reusable i128 arrays and topology scratch. Values refresh in their original order; uniqueness sorting repeats only after an actual endpoint edit. Failed endpoint refresh invalidates the cache. | Exact mixed-width energies, edited topology and duplicate rejection; archived spin trajectories; measured Ising cases. |
| 11. Workflow introduction obscures the simple interface | Current development docs start with `Simulation`, explain advanced `ExecutionUnit` separately and identify the older released interface. | Workflow doctests/docs and the independent physical `Simulation` fixture. |

## Current qualification

The [receipt](verification/stack-review-fixes.json) records source hashes, exact
commands, compressed logs and enforced resource limits. Physics passes 45 combined
tests, 22 overlapping minimal-feature tests, one doctest, strict all-target Clippy
and rustdoc. The independent [Workflow consumer](../tests/workflow/README.md)
passes the real engine/recording round trip under auto and isolated policies, two
independent tasks each. At iterations 0, 2 and 3 it reads exact velocity, kinetic
energy and i128 Ising values from verified stored artifacts.

The mathematical owner separately records 472 public-consumer tests, 46 library
tests, 100 doctests and eight explicitly run CUDA cases. Its observation tests also
cover failure cleanup, separate runs, restoration, measurement-only parameter
initialization once per run, selected inputs and dense snapshot ownership. These
counts belong to that owner and are not added to the physical test count.

Frozen PiP/Fandong assets remain unchanged; no old baseline producer is rerun.
The [downstream receipt](verification/stack-review-downstream.json) records 12 CPU
trace/final checks, eight mixed trace replays, and 24 timing trials with exact
saved-final comparisons. DSES and Fandong pass in f32 and f64 with one admitted
CPU. All 19 saved baseline assets and captured input sources remain unchanged.
The captured comparison explicitly substitutes only its byte-verified physics/PiP
owners. Each application's final normal online dependency checks are recorded in
its own `docs/verification/stack-review-native.json` rather than relabeling that
captured comparison as a no-override build.
Those normal online checks pass: 54 DSES tests plus the standalone example's
compile check, and 42 Fandong workspace tests. Strict all-target lint and
formatting pass. The existing Fandong campaign integration test remains ignored.

## Source-matched performance

The final physical binaries use Rust 1.100.1, optimized release/FAT LTO and one
codegen unit. Three alternating CPU/mixed samples cover 72 operation cases per
mode, including setup, instantiation and repeated steps. Operation processes use
one admitted CPU to match the saved one-CPU workload. No case's median step time
exceeds its historical median in these samples (ratios 0.139–0.996). The historical
compiler was Rust 1.97.0, so these ratios describe the observed environments and
do not isolate the effect of this patch. For 4,096-site Ising, CPU median step time
is 69.15 microseconds versus the saved 111.24; mixed is 69.47 versus 79.26.

The complete dense-spring case uses 2,048 particles, 256 components, six transitions
and final position/velocity observations. Its first large mixed trial takes
141.27 ms against 125.21 ms CPU; the next mixed trials take 56.65 and 57.73 ms
against 121.75 and 120.02 ms CPU. Each mixed trial executes 12 GPU callbacks and
13 uploads, reusing coefficients. Maximum position/velocity error is
`2.3841858e-7`, below the unchanged `2e-5` tolerance. CPU/mixed small spring values
are exact, but first mixed context startup alone takes about 58 ms. Automatic
placement cannot remove backend discovery/setup from a new mixed environment.

Current application timings cover 16,384-site DSES replacement/ring-Fourier work
and 16,384-node Fandong weighted transitions, both precisions, one CPU. The median
of three round medians is 0.967–1.242 times historical cost for DSES and
1.000–1.349 times for Fandong. Those historical comparisons share the compiler
caveat above. Comparing current CPU/mixed medians across nine samples per case,
mixed/CPU step ratios are 1.000–1.049 for DSES and 1.007–1.016 for Fandong. All
these application runs report zero GPU callbacks/transfers: their physical work
executes on CPU. Shared backend creation is separately about 0.055–0.058 ms CPU
and 57–71 ms mixed at the median; the first cold mixed trace costs about 325 ms.
Final scientific snapshots and JSON verification are outside these model setup
and stepping timers. They are not end-to-end recording latency measurements.

Every heavy job is sequential under a verified 30% physical CPU/RAM ceiling
(nine CPU equivalents, 8 GiB on this machine). Device checks use a private MPS
session with an actual queried 30% active-thread limit and a 7 GiB allocation
limit; the session is stopped afterward. The physical example release build peaks
at 5.26 GiB; downstream qualification peaks at 6.60 GiB.
Custom physical callbacks remain CPU operations. These finite cases establish
regression coverage and representative costs; production campaigns, exhaustive
GPU coverage and stress testing are outside this review.
