# Physics and Workflow consumer

This independent application fixture uses the public physics/math API and the
coordinated Workflow development revision. Neither numerical library depends on
Workflow. Its only local dependency is the physical owner under test; all normal
transitive owners use exact online Git revisions.

`Model::define` is effect-free. Workflow admits a native CPU task before `start`
creates one bounded mathematical context retaining the allocation lease.
Velocities advance through an ordinary retained mathematical update. Kinetic
energy and exact Ising energy are prepared read-only measurements, evaluated only
at Workflow's requested recording boundaries. Observed velocities move into a
`Vec<f32>` through `into_native_values`; no math wrapper needs a recording-specific
Clone or Serialize implementation.

The recording test launches the real linked Workflow engine under both auto and
isolated policies, two independent tasks each. It verifies saved native values and
both physical reductions at iterations 0, 2, and 3 through verified artifact readers.
All inputs and external storage/workspace destinations are temporary and disjoint.
There is no production campaign, baseline generator, custom scheduler or worker pool.

Run `cargo test --locked --manifest-path tests/workflow/Cargo.toml` from the physical
repository, within the documented resource limiter. The source has no temporary
path patches or environment-specific LLVM workaround.
