# Particle motion

## State and equations

A native particle view borrows three independent tables in logical particle order. Particle $i$ has an unwrapped position $x_i$, velocity $v_i$ and constant positive mass $m_i$. The first two tables have the same positive component count $D$. All values are finite binary64 in consistent physical units or in a single dimensionless convention. The view performs no rescaling. A provider that reorders storage must restore the logical correspondence at this interface.

For an interval with fixed active connections $L$, the continuous equations are

$$\dot x_i=v_i,\qquad \dot v_i=F_i(t,x,v,L)/m_i.$$

Each force evaluation starts at zero and adds contributions in law order. A single-particle term supplies a vector. A pair term supplies a vector per endpoint. For a balanced interaction the first receives the negative of the force on the second. A directed interaction may act on either or both endpoints. For a spring of stiffness $k$ and ordered displacement $d$ the second endpoint receives $-kd$. This spring has zero rest length. Choose the law explicitly for each term. Including a geometric and a persistent term on the same pair adds both.

Geometric terms visit distinct pairs at distance at most the supplied radius in increasing logical pair order, with the reverse orientation immediately after the forward one for directed terms. Use the nearest periodic image in a periodic box. Direct and indexed searches use identical arithmetic order. Rebuild the index from the current stage coordinates. For a persistent term, visit every active lifetime by increasing local ID, including repeated endpoint pairs and those outside geometric range. Use its [declared image](CONNECTIONS.md#displacement-of-a-persistent-connection). Establish the ID order once per membership revision and reuse it for every stage. A paired experiment uses the same physical ordering.

For identical displacement and radius inputs, the eligible pairs must agree across search implementations. Direct and indexed search use [Cartesian distance v1](https://github.com/dingyisun0101/staged-math/blob/1569f7ce3d0af0aac2dd67a02a847c8c76ec1c8f/docs/CONTRACT.md#cartesian-distance-v1). The [CPU and CUDA cutoff comparison](../verification/w04/README.md#cpu-and-cuda-cutoff-comparison) checks both lengths and decisions against integer references.

Include `staged_physics::math::DISTANCE_VERSION` in the model identity for portable checkpoints involving distance or pair eligibility. The [motion fixture](../tests/particle_motion.rs) rejects the older identity before accepting state. Existing applications with their own schemas must update those identities explicitly. A logical change near the radius can alter all later forces and connection events.

## Integration and acceptance

Evaluate the same force law independently or at each classical RK4 stage. For $y=(x,v)$ and $f=(v,F/m)$, use $k_1=f(t,y)$, $k_2=f(t+h/2,y+hk_1/2)$, $k_3=f(t+h/2,y+hk_2/2)$ and $k_4=f(t+h,y+hk_3)$. The candidate is $y+(h/6)(k_1+2k_2+2k_3+k_4)$. The caller supplies the starting time and a positive finite step. The starting, midpoint and ending times must be distinguishable and $h/6$ must be representable as a positive value. Force laws may reuse scratch and must read all live quantities at the supplied stage. They must leave the physical inputs and event progression unchanged.

Keep the weighted endpoint private while resolving [connection changes](CONNECTIONS.md#formation-and-breakage-at-a-boundary) and optional [impulses](CONNECTIONS.md#impulses-on-accepted-connection-changes). A failed law, duplicate active ID, invalid shape, invalid mass, invalid time or non-finite input, contribution, partial sum, derivative or endpoint invalidates the proposal. Only publish motion with the corresponding identity, membership and event state after every check succeeds. A retry begins at the same time and state. No crossing search or error control is implied. The order of accuracy on smooth equations does not guarantee that order at a force cutoff.

## Deferred particle fields

Enable `particles` for [independent declarations](../src/particle_fields.rs) and [host evolution](../src/particle_dynamics.rs). Positions and velocities each own a separate rank-two real tensor in particle then component order. Masses own a real vector on that same particle axis. Reuse an axis or a clone of it. Equal lengths cannot establish correspondence. The collection checks both ordered identities, distinct particle and component axes, the mass axis and the component count $D$ before preparing work.

`ParticleFields` borrows the mutable position and velocity declarations and the shared mass declaration. Each remains the original handle for input binding, observation and checkpoint registration. Creating the collection adds no storage to a run. The laws use one dimensional convention selected by the model. Bind finite position, velocity and time values in that convention. In dimensional mode bind masses as `Mass` and prescribe a `TimeStep`. In dimensionless mode supply binary64 values directly. Neither mode converts units. Mixed conventions and exchanged roles fail to compile.

```rust
use staged_physics::{
    Axis, Dimensionless, LinearSpring, Masses, Model, ParticleFields, Positions,
    RungeKutta4, SimulationTime, Velocities,
    compute::{ExecutionContext, Inputs, Program},
    math::{CartesianSpace, PairMode},
};

let model = Model::declare(Dimensionless);
let sites = Axis::with_length(2)?;
let components = Axis::with_length(1)?;
let mut x = Positions::declare(&model, &sites, &components)?;
let mut v = Velocities::declare(&model, &sites, &components)?;
let m = Masses::declare(&model, &sites)?;
let mut time = SimulationTime::declare(&model)?;

let space = CartesianSpace::open()?;
let spring = LinearSpring::new(3.0)?;
let mut particles = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
let kinetic = particles.kinetic_energy();
let motion = particles
    .dynamics(&mut time, move |sum| {
        sum.neighbors(&space, 1.0, PairMode::Unordered, |hit| {
            Ok(spring.pair_force(hit.displacement))
        })
    })
    .integrate(RungeKutta4, 1.0)?;
let plan = Program::declare()
    .transition(motion)
    .retain(&kinetic)
    .prepare(&ExecutionContext::declare())?;

let mut inputs = Inputs::new();
x.bind(&mut inputs, [1.0, -1.0])?;
v.bind(&mut inputs, [-1.0, 1.0])?;
m.bind(&mut inputs, [2.0, 2.0])?;
time.bind(&mut inputs, 0.0)?;
let mut run = plan.instantiate(inputs)?;
run.execute()?;
assert_eq!(run.observe(x.field())?, [-0.5, 0.5]);
assert_eq!(run.observe(v.field())?, [-2.0, 2.0]);
assert_eq!(run.observe(&kinetic)?, 8.0);
assert_eq!(run.observe(time.field())?, [1.0]);
```

The [runnable example](../examples/particles.rs) also resumes a checkpoint. The kinetic energy $K=\sum_i m_i (\sum_d v_{i,d}^2)/2$ uses component order within a particle and the fixed sum tree across particles. Use `v.kinetic_energy(&m)?` when positions are unnecessary. The two declarations depend on the same mass and velocity fields. A force measurement from `particles.forces(&time, law)?` uses the current time and fields. An explicit observation creates a force table and an owned flat binary64 result in row-major order. Retain `at_initialization()` for a separate initial measurement.

**Time and restart** · Each prescribed step reads the starting clock, computes the four stage times and proposes the new clock together with motion. An ordered boundary after motion sees the weighted positions, velocities and advanced time. Failure anywhere discards all proposals for that step. Save time, positions, velocities, masses and every other live input and state field with a revision identifying axes, convention, laws and step size.

**Additional inputs** · Use `dynamics_with` to supply extra reads and a [typed workspace](https://github.com/dingyisun0101/staged-compute/blob/d2dc9dbb4e1f32e11fe806e60bfb1545ce695997/docs/CONTRACT.md#per-run-host-workspaces). The per-step callback can validate and order live links once. It consumes the trial with `trial.forces(...)`, which evaluates four stages and produces the private endpoint. The checked workspace sum covers RK4 and the supplied scratch. Use `boundary_with` for a post-motion law that writes a complete candidate velocity table and a model-owned link field. This separate transition can use `ConnectionImpulses::velocities_for` with the same physical view. See the [coupled three-particle test](../tests/particle_motion.rs). These Rust callbacks use the host. A required GPU placement fails during preparation.

**Mass access** · `Particles::masses()` now returns a borrowed `MassValues` view in place of a typed slice. Use `get(i)` or `iter()` for typed values. This lets the same force and impulse laws read native masses and a bound real vector without a per-step copy, a type cast or a second numerical identity.

## Measuring and advancing the same law

The default build includes the [borrowed particle view](../src/particles.rs), [force laws](../src/particle_forces.rs) and [native stepper](../src/particle_rk4.rs). This example starts with a persistent link outside the geometric cutoff. The spring contributes throughout the step. The pair also enters geometric range during the step.

```rust
use staged_physics::{
    Connection, ConnectionId, ConnectionImage, ConnectionOrder, Force, ForceSum,
    LinearSpring, Mass, ParticleForces, ParticleRk4, Particles, TimeStep,
    math::{CartesianSpace, PairMode, PairWorkspace},
};

let space = CartesianSpace::open()?;
let pair = PairMode::Unordered.pair(0, 1).unwrap();
let links = [Connection::new(ConnectionId(12), pair, ConnectionImage::Nearest)];
let mut order = ConnectionOrder::default();
let active = order.by_id(&links)?;
let mut search = PairWorkspace::new(2)?;
let spring = LinearSpring::new(3.0)?;
let mut law = |sum: &mut ForceSum<'_, 1>| {
    sum.indexed_neighbors(&space, 1.0, PairMode::Unordered, &mut search, |hit| {
        Ok(spring.pair_force(hit.displacement))
    })?;
    sum.connections(&space, active, |_, d| Ok(spring.pair_force(d)))
};

let mut x = [[-1.0], [1.0]];
let mut v = [[1.0], [-1.0]];
let masses = [Mass(2.0); 2];
let state = Particles::new(&x, &v, &masses)?;
let mut forces = ParticleForces::new(2)?;
let total = forces.evaluate(state, 0.0, &mut law)?;
assert_eq!(total, [[Force(6.0)], [Force(-6.0)]]);

let mut rk = ParticleRk4::new(2)?;
let next = rk.advance(state, 0.0, TimeStep(1.0), &mut law)?;
// This model has fixed membership and no impulses.
x.copy_from_slice(next.positions);
v.copy_from_slice(next.velocities);
```

For body forces, read `sum.time()` and `sum.particles()`, then call `sum.add(i, force)?`. Use `PairForce::balanced` or specify each endpoint explicitly. A direct scan uses `sum.neighbors` without an index. A paired experiment uses `order.paired_by_id` with the paired rows. Propagate law errors with `?`.

**Setup** · Allocate the stepper and any optional observation and search storage once for a fixed particle count. The stepper reserves six tables of $N D$ binary64 components each. It reuses two for the stage and endpoint motion, three for earlier accelerations and one for the current force. The separate measurement uses one more table only when requested. The connection index grows with its largest active set. Rebuild its order after changing the rows.

**Each step** · Four force evaluations read four stage states. Each indexed geometric term rebuilds its spatial index on each evaluation. Each persistent term traverses the ordered links. The stepper reconstructs the two intermediate velocities from the stored accelerations in the original arithmetic order. The caller decides when to copy the endpoint into authoritative storage. These storage counts and operation counts are independent of measured performance. The [host checks](../verification/w04/README.md#coupled-particle-motion) include a changing connection set and a restart.

## Per-run storage

With the `particles` or `chain` feature, a host operation can supply a [workspace declaration](https://github.com/dingyisun0101/staged-compute/blob/412a5f840ddf23ce06754442507a48bc7d9c8270/docs/CONTRACT.md#per-run-host-workspaces). Query the required storage without creating a trial run. The initializer creates a fresh stepper for each host run. The operation borrows it exclusively for each call.

```rust
use staged_physics::{
    LinearSpring, Mass, ParticleRk4, Particles, TimeStep,
    compute::{Error, ExecutionContext, Field, Inputs, Program, Transition, Workspace},
    math::{CartesianSpace, PairMode},
};

let mut x = Field::<f64>::new([2, 1])?;
let mut v = Field::<f64>::new([2, 1])?;
let space = CartesianSpace::<1>::open()?;
let spring = LinearSpring::new(3.0)?;
let bytes = ParticleRk4::<1>::storage_bytes(2)?;
let work = Workspace::new(bytes, || {
    ParticleRk4::<1>::new(2).map_err(|_| Error::AllocationFailed)
});
let motion = Transition::simultaneous((&mut x, &mut v), |(mut x, mut v)| {
    x.overwrite_pair_with_workspace(&mut v, "motion", (), work,
        move |(x, v), (), (qx, qv), _, rk| {
            let state = Particles::new(x.as_chunks::<1>().0, v.as_chunks::<1>().0, &[Mass(2.0); 2])
                .map_err(|_| Error::Kernel("particle inputs"))?;
            let next = rk.advance(state, 0.0, TimeStep(1.0), |sum| {
                sum.neighbors(&space, 1.0, PairMode::Unordered, |hit| {
                    Ok(spring.pair_force(hit.displacement))
                })
            }).map_err(|_| Error::Kernel("motion"))?;
            qx.copy_from_slice(next.positions.as_flattened());
            qv.copy_from_slice(next.velocities.as_flattened());
            Ok(())
        })
})?;

let plan = Program::declare().transition(motion)
    .prepare(&ExecutionContext::declare().memory_limit(160))?;
assert_eq!(plan.storage_bytes(), 160);
let mut inputs = Inputs::new();
inputs.bind_shaped(&x, [2, 1], [1.0, -1.0])?;
inputs.bind_shaped(&v, [2, 1], [-1.0, 1.0])?;
let mut run = plan.instantiate(inputs)?;
run.execute()?;
assert_eq!(run.observe(&x)?, [-0.5, 0.5]);
assert_eq!(run.observe(&v)?, [-2.0, 2.0]);
```

The example uses 32 bytes for the two fields, 32 for private outputs and 96 for the six RK4 tables. Its direct search needs no index. The force has no time dependence, so the stage times are relative to the start of this step.

For larger laws, combine checked counts with `checked_add`. Include all caller-owned row and candidate tables. Query `PairWorkspace::storage_bytes` for indexed traversal. For a bounded set of links use `ConnectionOrder::bounded` and `ConnectionBoundary::bounded` with the same counts as their `storage_bytes` queries. The latter includes ordering, the selector and its [matching solver](https://github.com/dingyisun0101/staged-math/blob/413a403a05fb90517e36c47073b85aece2b7c781/docs/CONTRACT.md#fixed-matching-storage). Charge `ConnectionImpulses::storage_bytes` separately when needed. The [coupled example](../tests/particle_motion.rs) shows all of these together.

When active links and formation proposals compete for the same space, combine the fixed workspace with [`ScratchPool::workspace(bytes)`](https://github.com/dingyisun0101/staged-compute/blob/2485f6c2bb84c502bbb0082271a9bd38e5655dbc/docs/CONTRACT.md#variable-host-tables) using `zip`. Reserve the largest possible simultaneous mix. Use `pool.table::<Connection<D>>(active)?` and `pool.table::<FormationCandidate>(possible)?` for the current mix. A table starts empty. Push only valid rows, then pass the occupied slices to the solver. In the [three-pair check](../verification/w04/README.md#host-workspace-admission), at most three slots are live across both tables. The pool can retain or evict idle tables as occupancy changes.

A workspace bound limits the implementation. It never chooses which particles may interact. Reject excess demand before adding rows or evaluating predicates. The host discards a failed proposal. In-place restoration reuses scratch and a new run reconstructs it. Keep every quantity that affects future motion in the model inputs or checkpoint fields.
