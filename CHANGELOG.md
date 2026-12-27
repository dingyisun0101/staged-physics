# Release notes

## 0.6.0

Resolve physical vectors and particle fields against staged-math 0.8.0.
Motion and PeriodicCell preserve component axes and distinguish force from
acceleration. BathStep accepts indexed velocity ensembles. PairValue names
the potential and signed outward force.

## 0.5.0 · 2026-12-26

Compose periodic updates in the application with `math::stencil!` instead of
`periodic::Step`. Physics provides `spring_force` and single-vector kick and
drift maps. Open-chain RK4 and BAOAB now own their specialized native and
CUDA kernels here. Import `Baoab`, `BaoabStep` and `BaoabError` from this crate.
Resolve configuration records with `compute::parameters!`.

## 0.4.2 · 2026-12-26

Periodic chains now use the shared site rule and batch storage in staged-math 0.6.2. Both Euler orders keep the same public spring interface. CUDA runs report `cuda-site-stencil`. Initial planes must contain finite values.

## 0.4.1 · 2026-12-26

Prepare periodic batches from named position and velocity planes. The adapter checks each plane, binds one resident field and reads both from one observation. Use staged-math 0.6.1 for deferred configuration records.

## 0.4.0 · 2026-12-26

Resolve all staged roles through a precision manifest. Use `Model::resolve` for dimensional roles, `CategoricalState::resolve` for exact labels and `ThresholdDynamics::resolve` with the chosen binding. Programs, measurements and providers derive their layout from manifested fields. The periodic batch supports binary32 and binary64 on CPU and CUDA.

## 0.3.0 · 2026-12-26

Declare a periodic spring batch with `periodic::program` on the host or CUDA. `BathStep::apply_indexed` preserves global draw coordinates across partitions. `radial_sum` computes equal and opposite forces, potential and virial together from one interaction law. This release uses staged-math 0.5.0.

## 0.2.2 · 2026-12-24

Adds native kick and drift maps for separable evolution. Enable `discrete`
for ordered categorical sweeps with conserved populations and synchronous
threshold updates on weighted graphs. These transitions run on the host.
The crate pins staged-math 0.4.2 and shares staged-compute 0.3.1 with Workflow.

## 0.2.1 · 2026-12-24

Use staged-math 0.4.1 to share staged-compute 0.3.1 with Workflow 0.20.
Physical models, integrators and observation behavior are unchanged.

## 0.2.0 · 2026-12-24

This breaking release rebuilds the physics interface on `staged-math 0.4.0`. Standalone laws and connection rules remain usable without an execution context.

- Select `chain` or `particles` for typed state and evolution. Use `parallel` to share CPU workers and `cuda` for the supported resident implementations. Review feature choices when upgrading.
- The new API distinguishes geometric neighbors from persistent connections. Declare observations and connection updates explicitly. Revalidate old models and checkpoints before use.
- CPU worker selection for particle workloads has outstanding performance limits. The recorded timing studies describe specific hardware and revisions. They do not establish a uniform overhead bound across all inputs.
