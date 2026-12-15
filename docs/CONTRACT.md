# Physical contract and qualification scope

Approved scope: physical contracts, independently usable layers and focused working
components for OmniFluid, DSES and Fandong. The three project numerical cores now compose these layers. Performance/release
qualification remains a separate gate; numerical migration does not establish a
production campaign cutover.

## Ownership and independent layers

Compute owns execution; math owns numerical domains, axes, storage, graphs,
neighbor search, random mappings, binding, initialization and canonical codecs.
Physics adds physical meanings, law admissibility, state invariants, interactions,
physical evolution and observables. Projects own their specific scientific models,
remodeling/target policies, masks and Ising mapping/campaign definitions. Scientific
Workflow owns scheduling and experiment/artifact lifecycle.

Within physics: native/state have no upward imports; laws may use native/state;
interactions may use native/state/law; evolution may use those lower layers;
observables may use native/state/law; composed models may use all public lower
layers. Internal code never imports the application prelude. Lower layers work
without creating higher-layer types. Audits check import direction as well as Rust
visibility, since pub(crate) alone cannot enforce sibling independence.

## Construction and effects

Physical components enter through `declare`. Parameter/state accessors return
original mathematical handles; attach values using math's `with_initializer`,
immediately via mutable accessors or later through an `Initializers` batch.
Representation selection uses math's `with_representation`. There is no physical
copy of the initializer, binding, observation, materialization or serialization API.
Programs are ordinary math `UpdatePlan`s. Methods returning `Update` describe
side effects without executing them. Laws use operation-first destination completion.

Kinetic and Ising reductions also convert into math's `ObservationDefinition`.
`PreparedState::prepare_observation` or `PreparedStateProgram::prepare_observation`
binds their live inputs once; `run.observe(&measurement)` evaluates on demand,
without committing a result or advancing evolution. Per-run derived workspace
initializes on the first request. Ising's read-only result uses the checked i128
working range; input ABIs remain independent. Ordinary `write_result_to` remains
the composition for an explicitly retained energy owner.

Physical kernels revalidate schemas and required physical domains after explicit
math edits. Coupled results validate before publication. Numerical failure poisons
the run under math's contract; no general rollback for backend commit failure is
claimed. Ordered effects see previous writes; simultaneous effects share starting
state. Ordered categorical events remain ordered within their effect boundary.
Inverse mass is authoritative, avoiding inconsistent stored mass pairs. Checkpoints
retain clocks, stochastic coordinates, topology and ordered vacancy reuse history; initializers never rerun on restore.

## Representations, units and indices

Real physical values bind once to f32 by default or to required f64. No silent
casts, hidden f64 filling or per-element dtype dispatch. Category labels, counts
and endpoints bind independently from lifetime bounds; all 12 Integer ABIs are
supported. Boolean fields remain Boolean. Exact integral Ising observations keep independent Integer ABIs and use checked
i128 working arithmetic, with explicit range errors and no floating intermediary.

A consistent unit system is the caller's responsibility: position/rest length/box
limits have length units, velocity length/time, acceleration length/time squared,
inverse mass reciprocal mass, stiffness force/length, friction reciprocal time and
thermal energy energy. No dimensional type algebra or inferred frame is claimed.

Mathematical axes retain ordered labels, one-based by default. Explicitly named
`endpoint_ordinals` inputs are zero-based native interoperability coordinates;
these are never interpreted as mathematical labels. Kernel diagnostics explicitly
mark native ordinals as zero-based. Shape order is
[particle, component] or [edge/event, endpoint].

Compatibility compares ordered element labels, not optional axis names. Names are
local selection aids, as in math; independently named physical components compose
when their index sets agree. Different element labels or order still error.

## Backend and dependencies

Declarations initialize no backend. `cpu` enables native execution; `cuda` forwards
math's optional backend. Physical Rust kernels use CPU, including mixed fallback.
Built-in math operations keep their own eligibility. Custom physical CUDA lowering
is not implemented, and fallback is never reported as device execution.

This development branch pins the coordinated MIT math Git revision, including
the checked resident kernel and read-only observation boundaries. The previous
registry release remains 0.2.1. Physics is unpublished;
its current numerical, ergonomics and performance coverage is recorded in
VERIFICATION.md. The normal prepared execution composition and legacy adapters
have separate observation costs and qualification limits.
The only additional direct dependency is num-traits 0.2.19, already used by math,
for compile-time numeric bounds. There is no new runtime or worker pool.
The coordinated math release replaces its yanked optional Serde pin with unyanked
1.0.230. The numerical algorithms are unchanged by that pin update. Use the
committed application lockfiles to reproduce all selected transitive versions.

The [ergonomics contract](ERGONOMICS.md) applies composition and explicit effect
ownership to every review round. Declaration edits, deferred effects, independent
results, observations and in-place execution have distinct documented meanings.
