# Particle motion

## State and equations

A native particle view borrows three independent tables in logical particle order. Particle $i$ has an unwrapped position $x_i$, velocity $v_i$ and constant positive mass $m_i$. The first two tables have the same positive component count $D$. All values are finite binary64 in consistent physical units or in a single dimensionless convention. The view performs no rescaling. A provider that reorders storage must restore the logical correspondence at this interface.

For an interval with fixed active connections $L$, the continuous equations are

$$\dot x_i=v_i,\qquad \dot v_i=F_i(t,x,v,L)/m_i.$$

Each force evaluation starts at zero and adds contributions in law order. A single-particle term supplies a vector. A pair term supplies a vector per endpoint. For a balanced interaction the first receives the negative of the force on the second. A directed interaction may act on either or both endpoints. For a spring of stiffness $k$ and ordered displacement $d$ the second endpoint receives $-kd$. This spring has zero rest length. Choose the law explicitly for each term. Including a geometric and a persistent term on the same pair adds both.

Geometric terms visit distinct pairs at distance at most the supplied radius in increasing logical pair order, with the reverse orientation immediately after the forward one for directed terms. Use the nearest periodic image in a periodic box. Direct and indexed searches use identical arithmetic order. Rebuild the index from the current stage coordinates. For a persistent term, visit every active lifetime by increasing local ID, including repeated endpoint pairs and those outside geometric range. Use its [declared image](CONNECTIONS.md#displacement-of-a-persistent-connection). Establish the ID order once per membership revision and reuse it for every stage. A paired experiment uses the same physical ordering.

## Integration and acceptance

Evaluate the same force law independently or at each classical RK4 stage. For $y=(x,v)$ and $f=(v,F/m)$, use $k_1=f(t,y)$, $k_2=f(t+h/2,y+hk_1/2)$, $k_3=f(t+h/2,y+hk_2/2)$ and $k_4=f(t+h,y+hk_3)$. The candidate is $y+(h/6)(k_1+2k_2+2k_3+k_4)$. The caller supplies the starting time and a positive finite step. The starting, midpoint and ending times must be distinguishable. Force laws may reuse scratch and must read all live quantities at the supplied stage. They must leave the physical inputs and event progression unchanged.

Keep the weighted endpoint private while resolving [connection changes](CONNECTIONS.md#formation-and-breakage-at-a-boundary) and optional [impulses](CONNECTIONS.md#impulses-on-accepted-connection-changes). A failed law, duplicate active ID, invalid shape, invalid mass, invalid time or non-finite input, contribution, partial sum, derivative or endpoint invalidates the proposal. Only publish motion with the corresponding identity, membership and event state after every check succeeds. A retry begins at the same time and state. No crossing search or error control is implied. The order of accuracy on smooth equations does not guarantee that order at a force cutoff.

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
