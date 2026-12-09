# Verification scope

Phases 1–2 qualify physical contracts and focused public consumer programs. They do
not claim downstream production cutover, representative performance, custom CUDA
execution or scientific model validation. Those are separate later deliverables.

`tools/limited_run.py` enforces the user's 30% physical CPU/RAM ceiling with verified
Linux cgroup limits and affinity, one heavy job at a time. Use the committed lockfile.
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
ABIs, including compact labels with wider counts. Full DSES/OmniFluid application
traces and project-specific event/remodeling rules await phase 3 migration.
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
