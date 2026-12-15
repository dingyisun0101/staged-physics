# Verification scope

Phases 1–2 qualified physical contracts and focused public consumer programs.
Subsequent migration and measurement receipts below extend that evidence. No
receipt establishes downstream production cutover, custom physical CUDA execution
or scientific validation of an application's model.

`tools/limited_run.py` enforces the user's 30% physical CPU/RAM ceiling with verified
Linux cgroup limits and affinity, one heavy job at a time. Use the committed lockfile.
Development is pinned to Rust 1.100.1. The runner separately checks the declared
minimum Rust version, 1.97.0; install that toolchain as well. Historical receipts
and benchmark commands retain their original compiler and are not rewritten.
The historical downstream comparison runner retains its Rust 1.97.0 default to
match the saved performance environment; select `--toolchain 1.100.1` explicitly
when checking it with the current development compiler.
`tools/check_boundaries.py` audits module direction, internal/public separation, thin
facades and the two approved direct dependencies. `tools/check_baselines.py` verifies
saved reference bytes without rebuilding any old implementation.

The frozen 100-step PiP particle trajectory includes spring acceleration,
semi-implicit Euler, reflecting boundaries and a Langevin thermostat, all in f64.
Its expected bit patterns were extracted unchanged from the original core baseline;
source/probe/hash provenance is retained in tests/fixtures/PROVENANCE.json. Other
focused tests cover both precisions, integer widths, simultaneous/ordered semantics,
independent runs, restore, domain errors and exact discrete quantities. Current
command results and resource measurements are recorded after qualification.

The math kernel port and compute backend were qualified independently by their
owners. This crate does not relabel that earlier evidence as new GPU/performance
measurements. A mixed-mode CPU fallback remains CPU execution.

## Current coordinated development qualification

The [stack-review fixes](STACK-REVIEW-FIXES.md) and
[source-matched receipt](verification/stack-review-fixes.json) describe the current
development tree. It pins mathematical Git revision `bee204c` and computational
revision `90f6bb9`. Ordinary builds need no dependency override. The independent
Workflow consumer selects runtime revision `61eac53`; physics and math themselves
remain independent of Workflow.

All 45 combined all-feature tests, 22 minimal `cpu,particles` tests, the private
implementation doctest, strict all-target Clippy and rustdoc pass. Counts overlap
between feature selections. The actual Workflow recording fixture passes under
auto and isolated policies, two tasks each, including read-only kinetic and Ising
measurements and owned native tensor snapshots. Frozen numerical assets remain
unchanged. The final operation and dense-spring measurements use these same
numerical sources, Rust 1.100.1, and verified resource limits. Their finite coverage
and cold-start costs are reported separately from correctness.

The [current captured downstream receipt](verification/stack-review-downstream.json)
adds 12 CPU trace/final checks, eight mixed trace replays and 24 timing trials
with saved-final comparisons for DSES/Fandong, both precisions, one CPU. All pass
exactly; all 19 baseline assets remain unchanged. It explicitly records its
captured-owner substitutions. The applications' final ordinary online dependency
checks have their own receipts. No production campaign or old producer is run.

Sections below retain earlier evidence at the source/compiler revisions in their
receipts. Historical registry-only builds and package checks do not describe the
current Git dependencies or establish readiness to publish them. A coordinated
registry release requires its own dependency/version and package checks.

## Rust 1.100.1 qualification

On 9 December 2026, all 22 qualification commands passed with the development pin
at Rust 1.100.1 and the separate Rust 1.97.0 minimum-version build. All 40 combined
CPU consumer tests, the independent law-only tests, feature isolation, strict CPU
Clippy and rustdoc, optional CUDA compilation/documentation and all four runnable
examples passed under the 30% CPU/RAM cap. All 19 immutable baseline assets retain
their original checksums; no old producer was executed.

Fixed-size array chunks replace equivalent exact-chunk iterators in Ising topology
validation and a thermostat reference test. Traversal and arithmetic order,
representations and expected values are unchanged. Dependency versions are retained.
No new performance or real-device measurements were made. The
[compiler receipt](verification/rust-1.100.1.json) records commands, source hashes
and verified resource limits independently of the historical measurements below.

## Completed phase 1–2 qualification

All **22 sequential qualification commands passed** on the source and fixtures pinned
in [the receipt](verification/phases-1-2.json). The combined CPU suite passes **25
focused public-consumer tests**; the four scalar/law-only tests also pass without
tensor/particle features. The private-implementation compile-fail doctest passes.
All four complete runnable examples pass. Counts overlap across feature selections.

The independent default and six optional-family definition builds pass without CPU
execution enabled. Combined strict all-target Clippy and strict CPU/all-feature
rustdoc pass. CPU compilation also passes on the minimum Rust 1.97.0; the main
correctness build used Rust 1.100.1. All-feature compilation includes optional CUDA,
which is a compile/documentation check rather than device execution evidence.

Exact comparisons: all 100 saved PiP particle transitions (position/velocity bits)
and all 1,542 archived Fandong node states across f32/f64 (three 257-state cases per
precision). DSES-style ordered event fixtures independently establish same-batch
source propagation, exact conservation, Bernoulli ties and all 12 label/count/index
ABIs, including compact labels with wider counts. These initial checks preceded
the full downstream numerical-core migration documented below.
All 19 original frozen asset hashes match. Old implementations were not rerun.

Additional checks cover independent launches, checkpoint continuation (including
thermostat coordinates and moving neighbor reconstruction), sparse f32 particle
state, fixed representations, dead/rigid selection, exact integral Hamiltonians,
invalid domains/histograms/endpoints, numerical overflow, schema edits, zero/empty
cases and finite edge-capacity exhaustion. These are finite contract tests, not a
claim of exhaustive scientific validity or representative throughput.

The verified limit was 9 CPU equivalents and 8 GiB RAM, below the user's 30% ceiling.
Exact peak memory and cgroup statistics are recorded in the receipt. Lower-layer
math/compute tests are not recounted as new physics tests.


## Downstream numerical cores and ergonomics

The [frozen migration receipt](verification/downstream-core-migration.json) records
all 24 exact trajectory/replay checks: three projects, two precisions, one/four
workers and two replays. The 19 original baseline assets remain unchanged and no
old producer was rerun. This receipt predates the later performance changes and
must not be used as evidence for an unmeasured final candidate.

Subsequent focused downstream tests pass: OmniFluid 40 passed with one pre-existing
ignored long check, DSES 26 library plus six ensemble tests, and Fandong 33 core tests.
The OmniFluid additions check fresh mathematical restore in both precisions with
vacant spring slots and an advanced thermostat counter. Workflow now records the
canonical mathematical checkpoint at requested boundaries; actual external Workflow
restart ingestion remains unqualified.

All 22 [composed-effect qualification commands](verification/composed-effects.json)
pass, including the independent remodeling actions, LIFO checkpoint continuation
and the revised Ising observable grammar. Backend/device performance qualification
is still pending; neither mixed fallback nor CUDA compilation proves GPU execution.

## Earlier kernel and registry-dependency qualification

All 22 focused commands and an additional strict all-feature/all-target Clippy
check pass against published staged-math 0.2.0. The combined suite now contains
34 focused tests. New regressions cover identical dense/sparse edge folds in both
precisions, invalid duplicate input before breaking, disjoint simultaneous law
edits, and positional boundaries without unrelated initializers or velocity writes.
The saved 100-step particle and both-precision Fandong fixtures still match exactly.
[Commands, hashes and resource evidence](verification/final-kernels.json) identify
the checked source. Eight bounded CPU/mixed operation sweeps pass; all mixed physical
cases used CPU with zero device launches/transfers. Final full downstream workload
performance is recorded separately and must pass before declaring that gate closed.

Additional regressions revalidate cached topology after endpoint edits or new
activations and reject an invalid current rest length after a cache hit. Dense and
sparse drag/thermal-noise outputs match bit for bit in both precisions, including
rigid velocities and random-counter advancement. Moving-neighbor restore runs
through both dense and sparse source paths. Search-bound attachment now updates
the existing declaration, with no new public method.

The [scoped thermostat qualification](verification/scoped-thermal-kernels.json)
adds three focused regressions, bringing the combined suite to 37. Large dense and
sparse rows match a serial indexed reference bit for bit in both precisions,
including checkpoint continuation. Independent failures report the lowest particle
chunk and poison the run without publishing its private results. The scoped cases
pass with actual one/four-CPU affinity. A separate force regression rejects
accumulation overflow before publication; addition-only partials cannot recover
from a nonfinite value, so the closed result check remains sufficient. All 22
commands and strict all-feature/all-target Clippy pass. These checks precede the
fresh complete-project timing gate and do not establish physical GPU execution.

The exact native endpoint proof brings the focused count to 39. New tests cover
deletion, an endpoint edit while inactive, and duplicate reactivation; a separate
bounded-memory test forces the optional snapshot reservation to fail while the
original checked transition succeeds. All 22 commands and strict all-feature
Clippy pass. The complete OmniFluid trace/replay and three CPU/mixed rounds remain
exact after this change; its remaining performance gap is reported separately.

## Earlier published mathematical owner and composition check

That recorded source pins registry staged-math 0.2.1. All 22 commands and strict
all-feature/all-target Clippy pass; the combined suite contains 40 focused tests.
The additional regression composes independently named axes with identical ordered
element labels, and still rejects different labels. Names are optional selectors,
not an additional physical identity requirement. Native-buffer diagnostics explicitly
identify their zero-based ordinals. [The current receipt](verification/registry-math-0.2.1.json)
records the checked source, lockfile, commands and enforced resource limits.

Operation round nine also uses published math 0.2.1. Its 72 CPU and 72 mixed cases
pass, with zero physical GPU launches or transfers. It precedes the axis-name-only
correction. Complete-project measurements and their historical comparison remain
separate from these bounded kernel checks.

## Earlier downstream coverage

Those locked builds resolve published math 0.2.1, pinned remote physics, and one
retained PiP adapter owner. They use no command-line dependency overrides. The
focused targets pass: OmniFluid 41 library tests with one pre-existing long test
ignored; DSES 26 library and six ensemble tests; Fandong five library, 23 core,
four independent Ising and one saved-trajectory test. These are numerical-core
checks, not production Workflow or campaign runs.

The [current project receipt](verification/project-performance.json) records 36
exact full trace/replay and representative-final comparisons, then three CPU and
three mixed timing rounds per project. Every sample checks its frozen final state.
Both precisions and actual one/four-CPU affinities are covered. All physical mixed
workloads used CPU with zero GPU launches or transfers. The remaining one-CPU
OmniFluid per-step adapter gap is explicit in [the measurements](PERFORMANCE.md).

The supplemental existing-API composition qualifies preparation outside the loop
and one required final observation. Four full traces and 48 mode/worker/precision
measurements pass exactly, covering three CPU and three mixed rounds for each of
two observation policies. Including setup and all 100 transitions with final
observation, cost is 0.69–1.41 times the historical native cost. This passes the rough
comparison for normal prepared execution. It does not change or qualify away the
legacy adapter's per-step projection cost. [The receipt](verification/observation-composition.json)
and its test-only patch preserve the separate policies and source provenance.

Standalone library tests and runnable examples use this repository's fixtures and
committed dependency pins. The optional complete-workspace comparison tools additionally
need the neighboring project checkouts and preserved PiP oracle assets. They verify
the old assets without building or executing a baseline producer.

## Earlier release package readiness

`cargo package --locked --offline` passes on Rust 1.97.0 under the resource cap.
The verified 0.1.0 archive contains the MIT license and only registry dependencies,
with math pinned to 0.2.1. Every qualified Rust source and fixture matches the
archive byte for byte. [The package receipt](verification/package-readiness.json)
records its source commit, checksum and limits. Physics remains unpublished;
this check makes no production Workflow or physical CUDA claim.
