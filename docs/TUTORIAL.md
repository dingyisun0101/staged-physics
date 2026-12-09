# Using the layers independently and together

Import `staged_physics::prelude::*`. Use meaningful optional axis labels. Ordinary
physical declarations do not need dtype labels. Choose consistent physical units.

Declare `Particles::declare(particle_axis, component_axis)`, `Spring::declare()` or
`Clock::declare()` without filling values. Read accessors such as `positions()`
return original math handles. Mutable accessors allow `.with_initializer(recipe)`
and deliberate first-binding requirements. A late `Initializers` batch attaches
recipes using read accessors, independently of where the state was declared.

A standalone law is `spring.radial_force(&distance).write_result_to(&mut force)`.
It returns an `Update` recipe. Physical mutations also return updates, including
spring acceleration, Euler advance, boundary enforcement, thermostat and clock.
Prepare an ordinary ordered or simultaneous math plan with an ExecutionContext.
`prepare_from` accepts a late initializer batch; `instantiate` creates independent
runs. `materialize` attaches a run to an existing identity. `execute` performs one
transition. `observe` uses the original math handle. Nothing introduces a second
physical lifecycle or requires direct backend imports.

Checkpoints include all declared state owners and counters. Supply a stable revision
for the complete program, captured scientific parameters and operation order.
Restore reconstructs derived caches without rerunning initializers. File naming,
retention and experiment scheduling stay outside physics.

The public consumer tests and runnable examples demonstrate independent laws,
particle dynamics, ordered categorical events and graph transitions. They use the
same lower-layer components as the optional composed models. Explicit native
endpoint arrays are zero-based ordinals, distinct from mathematical axis labels.

## Complete runnable examples

- [Standalone law](../examples/law.rs): no particle/model feature needed; late batch input.
- [Particle composition](../examples/particles.rs): state, spring force, integration,
  physical clock and one initialization batch; unused structural flags need no source.
- [Categorical events](../examples/categorical.rs): independent exact widths,
  ordered same-batch changes and explicit native endpoint bounds.
- [Network transition](../examples/network.rs): named mathematical nodes, total-degree
  influence, strict comparison, simultaneous update and checkpoint continuation.

Run an example with its documented features, for example
`cargo run --locked --features cpu,networks --example network`.
Use the committed lockfile: fresh resolution of the current upstream's pinned
versions encounters yanked versions; the qualified lock retains their exact checksums.

Use exact `real!`/`integer!` recipes to leave representation unresolved. Native f64
input is already rounded and requires a compatible explicit first-binding requirement;
providing native values does not silently select another representation. For an
entire particle object, `Particles::declare(...).with_representation::<f64>()` applies
that one requirement to all its real roles and leaves flags Boolean. Ordinary f32
programs need no representation annotation. Integer roles need lifetime bounds or an
explicit ABI; finite observed initial values alone never establish a lifetime bound.

No physical declaration attaches default numeric sources. Initial flags, zero
acceleration, disabled cutoffs and zero thermostat counters are explicit deferred
recipes. This preserves late batch initialization without hidden defaults that would
reject a user's source. The [three ergonomics rounds](ERGONOMICS.md) document how these source groups
compose in the actual downstream projects. Internal topology bookkeeping has
library-owned deferred bootstrap sources; callers do not initialize or edit that
private implementation state.


## Independent actions and observations

Breaking and healing are independent effects. Initialize only the selected action's
parameters, then compose `remodeling.break_springs(&particles, &mut springs)?` and
`remodeling.heal_springs(&particles, &mut springs)?` in that order when both are
required. Do not invent a numeric sentinel to disable an action. Existing
mathematical accessors supply distance, stiffness and length parameters.

Kinetic and Ising measurements select their destination last. For example,
`IsingEnergy::declare(&spins, &endpoints, &couplings, &fields)` describes the exact
integral Hamiltonian; `.write_result_to(&mut energy)?` returns its deferred effect.
Execute it in the ordinary mathematical plan. This writes the energy owner while
leaving spins, fields and couplings unchanged. It is independent of any particular
spin dynamics.
