# Using the layers independently and together

Import `staged_physics::prelude::*`. Give axes meaningful names when possible.
Names are optional; ordered element labels define compatibility. Ordinary physical
declarations do not need dtype labels. Choose consistent physical units.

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
- [Dense linear springs](../examples/automatic_springs.rs): fixed spring weights,
  semi-implicit evolution and CPU versus automatic mixed placement.
- [Categorical events](../examples/categorical.rs): independent exact widths,
  ordered same-batch changes and explicit native endpoint bounds.
- [Network transition](../examples/network.rs): named mathematical nodes, total-degree
  influence, strict comparison, simultaneous update and checkpoint continuation.

Run an example with its documented features, for example
`cargo run --locked --features cpu,networks --example network`.
Use the committed lockfile to reproduce the qualified transitive dependencies.
Math 0.2.1 retains the corrected optional serialization pin for fresh consumers.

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

## Preparation, transitions and observation cadence

Prepare and instantiate once, after the initialization inputs are available. The
ordinary mathematical run then advances its existing numerical owners. Request
observations at the boundaries required by the scientific task. Using the
declarations and initializer batch from the complete particle example:

```rust
let context = ExecutionContext::cpu()?;
let prepared = program.prepare_from(initializers, &context)?;
let mut run = prepared.instantiate()?;

for _ in 0..100 {
    run.execute()?;
}

let final_positions = run.observe(particles.positions())?;
```

The final observation is independent ownership. No host projection is needed
between these transitions when the task only requires the final state. If each
transition requires an observation, include that work in its cost. Report preparation,
transitions and the required observation cadence separately in benchmarks, and
include all of them in complete-task cost. Workflow owns experiment recording policy;
this numerical composition needs no additional lifecycle or convenience method.


## Dense linear spring evolution

Declare a `LinearSpringNetwork` with the particle and component axes, row-major
symmetric stiffness coefficients and a fixed time step. The native type of the
coefficients and time step selects the real representation. Attach position and
velocity initializers in particle-by-component order, then prepare and instantiate
`evolution()` and observe the state through the model's original handles.

Use a mixed execution context with the `cuda` feature to let the mathematical
provider choose placement. It accounts for launch/setup, current operands and
transfers within the admitted device budget. A CPU context runs the same
equations. Reserve this dense model for fixed, unit-mass, zero-rest-length
systems, and use the edge-based `SpringNetwork` for general radial interactions.

## Independent actions and observations

Breaking and healing are independent effects. Initialize only the selected action's
parameters, then compose `remodeling.break_springs(&particles, &mut springs)?` and
`remodeling.heal_springs(&particles, &mut springs)?` in that order when both are
required. Do not invent a numeric sentinel to disable an action. Existing
mathematical accessors supply distance, stiffness and length parameters.

Kinetic and Ising measurements can be requested independently of evolution.
Prepare them against a state's existing mathematical bindings:

```rust
let prepared = program.prepare(&execution_context)?;
let kinetic_energy = prepared.prepare_observation(KineticObservable::declare(
    &particles, ParticleSelection::Alive, KineticQuantity::Energy,
))?;
let mut run = prepared.instantiate()?;
for _ in 0..10 { run.execute()?; }
let energy = run.observe(&kinetic_energy)?.native_value::<f32>()?;
```

Only the physical roles read by the measurement need to be retained. A
`PreparedState` without a transition supports the same method. Preparation runs
no initializer or reduction; the first request initializes that run's derived
workspace, which later observations reuse. The request reads current values,
advances no clock and writes no energy into scientific state. Ising observations
return checked i128 working results; each input keeps its own exact Integer ABI.
Topology uniqueness is cached until endpoint values actually change. Scalar ABI
extraction is explicit and never casts.

For an energy that is part of authoritative state, select its destination last.
For example,
`IsingEnergy::declare(&spins, &endpoints, &couplings, &fields)` describes the exact
integral Hamiltonian; `.write_result_to(&mut energy)?` returns its deferred effect.
Execute it in the ordinary mathematical plan. This writes the energy owner while
leaving spins, fields and couplings unchanged. It is independent of any particular
spin dynamics.

## Choosing the level of composition

For a single constitutive relation, use `Spring` or `PowerLaw`. Their accessors are
mathematical scalar declarations; a force calculation needs no particle model.
`radial_force` returns a calculation description, and `write_result_to` supplies
its destination. It does not fill that destination during declaration.

For particle dynamics, initialize the particle roles required by the selected
operations. `clear_acceleration` starts force assembly. Spring acceleration adds
contributions to that same destination; `linear_drag` uses the old velocity, so
place it before integration when that is the intended equation. `Euler::declare`
selects explicit or semi-implicit Euler once. An ordered plan makes their temporal
meaning explicit. A simultaneous plan is appropriate only for disjoint writes
that must read the same starting state; conflicting writes are errors.

`BoxBoundary` supplies existing mathematical minimum/maximum vectors and one
condition: clamp, periodic or reflecting. Its `enforce` method describes an effect
on positions and, for reflection, velocity. This constrains the state; it does not
make spring distances periodic or introduce minimum-image interactions. Choose
those physical meanings explicitly in the model.

`SpringNetwork` stores a fixed-capacity edge axis. Endpoints are zero-based native
ordinals, active endpoints are unique canonical pairs with first < second, and
`active` marks occupied physical connections. `structural` protects connections
from breaking and excludes them from vacancy reuse; `window` enables each edge's
distance limits. Breaking and healing use separate effects so either can be used
alone. Healing uses its radius, stiffness and rest-length scale. Optional existing
mathematical search bounds fix the spatial partition and candidate order. It
reports capacity exhaustion; it never changes the declared shape or integer ABI.
Private vacancy history is retained automatically and is not another user input.

For a thermal bath, declare `LangevinThermostat` with an indexed random identity and
a named random purpose from math's `domain` function. Initialize friction, thermal
energy and the integer counter through their ordinary mathematical handles. The
thermal energy is k_B T in the model's consistent units. `thermalize` describes
coupled velocity/counter updates; the counter is checkpointed scientific state.
A physical `Clock` independently stores elapsed time and transition count;
`advance_clock` does not schedule work or define a stopping criterion.

`KineticObservable` measures selected particles without requiring evolution.
Choose total energy or thermal energy, then prepare a read-only observation or
complete its deferred write with a scalar destination.
`IsingEnergy` instead keeps spins, couplings, fields and energy integral, with
independent exact widths and checked intermediate arithmetic. It is an observable,
not an Ising update rule or an approximate floating energy calculation.

For categorical populations, `CategoricalState` derives lifetime bounds for labels
and counts from the fixed site/category axes. `OrderedReplacement` composes event
pairs, probabilities and uniform draws. Event order remains meaningful: later
events read earlier writes within the batch. A project's changing-abundance rule
can use the existing mathematical kernel port over the same physical state, as
DSES does, without inventing an ecology-specific convenience API in physics.

For binary network dynamics, math owns `NeighborGraph` and its normalization;
physics supplies strict thresholding. `ThresholdDynamics::advance` accepts an
already computed influence field. The optional `network_transition` composition
uses the same graph reduction and threshold effect. An observed field is a value,
not a reactive subscription: compose an explicit refresh when it must change.

Optional composed models assemble these public operations; they do not maintain
another numerical engine. Prefer a local composition function when adding a
project law. Introduce a public physical abstraction only when multiple consumers
share a meaningful physical contract that the existing components cannot express.

Only roles used or explicitly retained by a program are materialized. A clamp or
periodic boundary needs no velocity, acceleration or inverse-mass source. To also
observe an unchanged, otherwise unused velocity, compose `.retain(particles.velocities())`
on the existing plan, or include that role in `State`. Reflection uses velocity
and retains it through its actual effect. This keeps initialization and observation
explicit without adding physical lifecycle methods.

## Workflow recording boundary

The independent [Workflow consumer](../tests/workflow/README.md) demonstrates
model definition, admitted native initialization, retained evolution, separate
kinetic/Ising observation cadence and a moving owned tensor snapshot. The numerical
libraries expose no Workflow-specific state wrapper or recording format. Workflow
owns task admission, observation scheduling and persistence; physics owns the
measurements and the application chooses its scientific recording payload.
