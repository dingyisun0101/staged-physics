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

Enable `particles` for [independent declarations](../src/particle_fields.rs) and [prescribed evolution](../src/particle_dynamics.rs). Positions and velocities each own a separate rank-two real tensor in particle then component order. Masses own a real vector on that same particle axis. Reuse an axis or a clone of it. Equal lengths cannot establish correspondence. The collection checks both ordered identities, distinct particle and component axes, the mass axis and the component count $D$ before preparing work.

`ParticleFields` borrows the mutable position and velocity declarations and the shared mass declaration. Each remains the original handle for input binding, observation and checkpoint registration. Creating the collection adds no storage to a run. The laws use one dimensional convention selected by the model. Bind finite position, velocity and time values in that convention. In dimensional mode bind masses as `Mass` and prescribe a `TimeStep`. In dimensionless mode supply binary64 values directly. Neither mode converts units. Mixed conventions and exchanged roles fail to compile.

```rust
use staged_physics::{
    Axis, Dimensionless, LinearSpring, Masses, Model, ParticleFields, Positions, RungeKutta4,
    SimulationTime, Velocities,
    compute::{ExecutionContext, Inputs, Program},
    math::CartesianSpace,
};

let model = Model::resolve(manifest, Dimensionless)?;
let sites = Axis::with_length(2)?;
let components = Axis::with_length(1)?;
let mut x = Positions::declare(&model, &sites, &components)?;
let mut v = Velocities::declare(&model, &sites, &components)?;
let m = Masses::declare(&model, &sites)?;
let mut time = SimulationTime::declare(&model)?;

let space = CartesianSpace::open()?;
let spring = LinearSpring::new(3.0)?.within(space, 1.0)?;
let mut particles = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
let kinetic = particles.kinetic_energy();
let motion = particles
    .radial_dynamics(&mut time, spring)
    .integrate(RungeKutta4, 1.0)?;
let plan = manifest.program()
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

## Radial interactions

Use one [radial law](../src/radial.rs) for a balanced central force in open or periodic space. For unwrapped positions $x_i,x_j$ with $i<j$, let $d$ be the displacement from $i$ to $j$ and $r$ its Cartesian distance v1 length. If $r$ is at most the radius, add $g(r)d$ to the force on $j$ and its negative to the force on $i$. The coefficient has units of force per length. A zero-rest-length spring has $g(r)=-k$. The example above declares this law using `LinearSpring::within`. A coefficient defined at zero also supports coincident points.

For a distance-dependent coefficient, use a typed [scalar law](https://github.com/dingyisun0101/staged-math/blob/c9111fd5914235939996c6c072002880093d0ec3/src/law.rs). This dimensionless example evaluates $g(r)=r-6$ at the inclusive radius of five.

```rust
use staged_physics::{
    Force, Mass, ParticleForces, Particles, RadialInteraction,
    math::{CartesianSpace, law::Law},
};

let coefficient = Law::<f64>::input().scalar_subtraction(6.0).finish().unwrap();
let law = RadialInteraction::new(CartesianSpace::open()?, 5.0, coefficient)?;
let state = Particles::new(&[[0.0, 0.0], [3.0, 4.0]], &[[0.0; 2]; 2], &[Mass(1.0); 2])?;
let mut work = ParticleForces::new(2)?;
let forces = work.evaluate(state, 0.0, |sum| law.apply(sum))?;
assert_eq!(forces[1], [Force(-3.0), Force(-4.0)]);
```

The native construction needs no features. Use `particles.radial_dynamics(&mut time, law).integrate(RungeKutta4, step)?` for a portable transition. For a host law with other contributions, call `law.apply(sum)?` at the intended point in the callback. Use the same call inside `particles.forces` to observe the force on the host.

For a periodic box with at least three particles and a cutoff below half the first period, the host transition reserves one [pair workspace](../src/particle_dynamics.rs) per run. At each RK4 stage it rebuilds the first-axis index from the trial positions. It visits accepted pairs in the same logical order as a direct scan. The storage grant includes `PairWorkspace::storage_bytes(n)?`. The device path omits this host workspace. Open space, one or two particles and wider cutoffs keep direct traversal. This rule can save work for a dispersed cloud. If the first coordinates cluster, the sort can cost more than the pairs it excludes.

Standalone callers can choose `law.apply_indexed(sum, &mut index)?` or `law.apply(sum)?` directly. For an explicitly direct host transition with no index storage, use `particles.dynamics(&mut time, move |sum| law.apply(sum))`.

### Resident CUDA motion

Enable `particles,cuda` and grant a GPU in the compute context. The [provider](../src/cuda_particles.rs) offers a single typed radial RK4 transition with live or initial kinetic energy. It supports positive particle counts, one through 32 components and at most 214,748,364 position entries. The component limit bounds per-lane arrays and the entry limit keeps scratch indexing in range. The planner rejects an unsupported required device schedule, including arbitrary Rust callbacks, a following connection boundary, or a retained force table. The CPU path remains independently usable.

Preparation binds the field identities and compiles the law only for the selected device. Each run uploads the starting fields and captures one CUDA graph for a complete RK4 step and another for kinetic energy. The graphs use that run's private stream and fixed buffer addresses. Each step replays four [stages](../src/particles.cu) in order. At each stage particle $i$ gathers its own contributions in ascending order of partner, using the canonical displacement even when $i$ is second. This evaluates an unordered pair twice and preserves each particle's host addition order without concurrent force writes. Each stage uses the current positions. The final stage advances the clock once. A batch reads one failure flag at completion. A failed device batch invalidates the run until checkpoint restoration.

For $n$ particles and $D$ components the device allocation uses $8(7nD+n+1)+4$ numerical bytes. Positions and velocities use two full tables, stage positions alternate between two more, and three store accelerations. Masses, the clock and an error flag account for the rest. Energy observations reuse the position scratch and the math layer's 256-lane reduction tree. Compute charges the host bindings and any retained initial result separately. Restoring a checkpoint rebuilds the private buffers and recaptures the graphs. The numerical budget excludes driver metadata.

A [live scalar read](https://github.com/dingyisun0101/staged-compute/blob/7e56812c4f7540bc884c779c924c87c90689c3d8/docs/CONTRACT.md#execute-observe-and-restore) returns directly through a typed result slot. Initial readings have their own snapshot. The [allocation checks](../verification/w04/README.md#cuda-launch-and-observation-storage) distinguish first use of the dynamically loaded driver from recurring calls on the Rust caller. The [matched graph comparison](W04-GRAPH-RESULTS.md) includes setup and recurring costs for both particle providers with corresponding native graphs.

The [correctness checks](../verification/w04/README.md#resident-radial-motion) compare host and device results including restart and [verified provider migration](CONTRACT.md#migration-between-cpu-and-cuda). The device uses direct search. The projection normalizes both implementations to $n^2$ partner slots, including the diagonal check. Supply a per-slot rate for a complete RK4 step at the intended dimension, law and density. Account for observation cadence in recurring costs. The host visits each unordered pair once per stage. The device gathers from each endpoint separately. The correctness checks use synthetic placement estimates. The earlier [timing comparison](W04-RESULTS.md) uses measured costs from an excluded diagnostic at both tested loads.

Validate placement near the predicted switch on independent sizes. With the graph costs fitted at 64 and 512 particles, [Automatic chose CUDA](W04-HOLDOUT-RESULTS.md#radial-motion) at 68, 84 and 88 while indexed CPU still had the lowest recurring median. CUDA was faster at 128 on the tested machine. These samples leave the exact switch unresolved.

## Device cost profiles

For a measured workload, pass a [cost profile](https://github.com/dingyisun0101/staged-compute/blob/274eccffbcd0ebd500a2a8b11142d29f0ff930bc/docs/CONTRACT.md#device-cost-profiles) in the execution context. Both particle providers declare $n^2$ work items. Each point supplies total recurring picoseconds per step, including the amortized observations. This example uses two adjacent entries from the [radial table](../verification/w04/profiles/radial.json) for the interval from 88 to 128 particles on the measured machine.

```rust
use staged_physics::compute::{Automatic, CostPoint, CostProfile, ExecutionContext, Gpu};

let profile = CostProfile::new(Gpu, "cuda-particle-rk4", [
    CostPoint { items: 88 * 88, cpu_step_ps: 639_933_313, gpu_step_ps: 773_210_523 },
    CostPoint { items: 128 * 128, cpu_step_ps: 1_378_074_883, gpu_step_ps: 1_238_816_984 },
])?;
let context = ExecutionContext::declare()
    .grant_gpu_profile(profile)
    .select_device(Automatic);
```

Prepare the same program with this context. The planner interpolates once using the two neighboring points. Inspect `plan.projected_costs()` for the CPU and resident estimates. When a cost comparison is necessary, a different provider, placement class or a size outside the profile returns `MissingCostEvidence`. Keep the existing `grant_gpu(Projection)` for workloads with a known linear cost.

For persistent springs use `Mixed`, provider `"cuda-rk4-host-connections"` and the [network table](../verification/w04/profiles/network.json) with its separate `with_transfer_cost` prices. Include host selection in the resident time and remove the charge for observed transfers before constructing the profile. Compute adds the declared exchange bound after interpolation.

The [validation](W04-PROFILE-RESULTS.md) uses seven calibration points per model and ten new sizes on a single caller and an RTX 4090. The tables are specific to that environment, numerical law, input family and observation cadence. Collect new evidence when those conditions change.

## Serial and parallel CPU placement

With the `parallel` feature, the [compute planner](https://github.com/dingyisun0101/staged-compute/blob/8c8c99534577ce9be3923e9b950b81ab81a58158/docs/CONTRACT.md#planner-managed-cpu-execution) compares the serial caller and profiled worker counts within a ceiling before device placement. The context and its clones share one pool. A plan can select fewer workers for a smaller workload. This example uses illustrative whole-step costs in picoseconds for radial motion.

```rust
use staged_physics::{
    RADIAL_RK4_WORKLOAD,
    compute::{CpuCostPoint, CpuProfile, ExecutionContext},
};

let points = |small, large| [
    CpuCostPoint { items: 64 * 64, serial_step_ps: 300_000_000, parallel_step_ps: small },
    CpuCostPoint { items: 256 * 256, serial_step_ps: 5_000_000_000, parallel_step_ps: large },
];
let two = CpuProfile::new(RADIAL_RK4_WORKLOAD, 2.try_into()?, points(240_000_000, 3_400_000_000))?;
let four = CpuProfile::new(RADIAL_RK4_WORKLOAD, 4.try_into()?, points(350_000_000, 3_000_000_000))?;
let context = ExecutionContext::declare().grant_cpu_profiles(4.try_into()?, [two, four])?;
```

At 64 particles the planner selects two workers. At 256 particles it selects four. With a ceiling of three only the caller and two workers are eligible. Use the same item counts and serial measurements for each profile. Measure each worker count under the intended pool size, law, hardware and observation schedule. `grant_cpu_profile(profile)` compares the caller with one count. `cpu_workers(count)` retains fixed execution.

Use `NETWORK_RK4_WORKLOAD` and separate measurements for persistent springs. Add the corresponding device grant and, where needed, transfer prices to admit accelerator execution. `Required(Cpu)` permits all eligible CPU strategies. Inspect `cpu_estimates()` for the ranked list, `projected_cpu_costs()` for the serial and best pooled costs when both exist, and `cpu_workers()` for the chosen count. A device plan has no host executor pool. Costs for one transition cannot rank an extended program.

At each of the four RK4 stages the [parallel implementation](../src/radial.rs) partitions the force table into disjoint contiguous regions. The selected worker count determines their size. Keep eight-row regions for fields with fewer than sixteen particles or more than sixteen rows per selected worker. This preserves the earlier split on small fields after a [regression at 12 particles](W04-ADAPTIVE-RESULTS.md). In between, round the row count per worker up. For shares up to eight, use that size with a minimum of four. For shares from nine to sixteen, halve the share and round up. The last region may be short.

With 16 particles the selected limits of two, three and four now produce regions of eight, six and four rows respectively. The three-worker plan sees groups of six, six and four. The shared pool still enforces the selected concurrency and joins the pass before publication. Recalibrate CPU profiles for the changed partitioning before relying on their ranking.

Each endpoint gathers incident contributions in ascending partner order, retaining canonical pair orientation. Each geometric pair is evaluated twice. After the join, live springs still contribute in lifetime order. Stage integration, exact connection selection and impulse updates remain serial. Both host paths reserve the same scratch, including the serial search index where applicable. That index is idle during the parallel pass. Custom force callbacks keep their existing execution rules.

The [radial tests](../tests/radial.rs) compare open and periodic motion with a nonconstant law, uneven rows and restart across 12, 15, 16, 17, 20, 28, 37 and 65 sites. The [network tests](../tests/spring_network.rs) exercise serial, two-worker and four-worker selection, overlapping lifetimes, rollback on ID exhaustion and checkpoint recovery. A separate CUDA check changes the worker ceiling to switch between pooled and mixed execution. These checks use synthetic estimates.

The [earlier four-worker measurements](W04-PARALLEL-RESULTS.md) compare a fixed pool, `Required(Cpu)` and `Automatic` against independent native drivers. The pool had the lowest native recurring median at all five validation sizes for both models. Those measurements predate selection among multiple worker counts. The [protocol](../verification/w04/PARALLEL.md) gives calibration, resource and replay requirements.

The [worker ceiling study](W04-WORKER-CEILING-RESULTS.md) compared shared limits of two, three and four with standalone pools of the same sizes. Automatic matched the fastest native strategy in ten of twelve cases. Both exceptions were at 16 particles. The fixed eight-row implementation in that study sent the same two regions to all three concurrency limits. At 512 network particles, mixed execution had the lowest recurring median. Its higher setup and completion costs made the four-worker CPU run faster in total over 128 steps.

In the [16-particle diagnostic](W04-SMALL-RESULTS.md), four-row regions gave the four-worker plan four independent jobs. Both narrower limits folded these into two jobs and retained network overhead. Lowering the grant ceiling to the selected width reduced recurring time with eight-row regions. A profile for that smaller executor cannot predict a narrower plan in a larger pool reliably.

The [adaptive CPU check](W04-ADAPTIVE-RESULTS.md) compared the new rule with the old split and two native controls. At 16 particles the four-worker upper bounds against adaptive native were +5.34% and +8.30%. Two and three workers missed at least one native reference in each model. The check forces individual selections and leaves device and Automatic qualification open.

The [dispatch study](W04-DISPATCH-RESULTS.md) measured how pool capacity changes recurring time and callback overlap. At 60 network particles the narrower shared plans took longer even with identical balanced regions in both pools. Use profile data collected under the intended worker grant.

In a [second comparison](W04-EXPLICIT-RESULTS.md), joins and targeted broadcast each improved a different network case at 60 particles. Both slowed the narrower radial plans at that size by 15–19%. The current dispatcher stayed in place. The measured cost of a narrower plan varied between studies.

The [capacity-specific experiment](W04-ACTUAL-RESULTS.md) fitted the serial caller and every eligible width in two-, three- and four-thread pools. Automatic matched each ranking. Five cases missed the performance bound against another staged width, all with three selected in a pool of four. No measured width met every native bound at 8 or 12 network particles. Use the recorded profiles as evidence for this build and machine only.

## Persistent spring networks

A [spring network](../src/network.rs) combines the radial force with a second zero-rest-length linear spring for each live connection. It follows the [boundary and identity rules](CONNECTIONS.md) in the same physical convention as the particle fields. The initial connections and the last issued ID are inputs. This declaration uses deterministic thresholds, unordered endpoints and nearest images. Use the existing host callbacks for continuous images, arbitrary event predicates, paired draws or directed site limits.

Give each possible connection a stable slot. Slot order gives the event ranking, even when two slots have the same endpoints. The state field has one entry per slot and one final issue counter. Zero means absent. Positive IDs must be unique and no greater than the counter. The live set must respect the incident limits. Give the checkpoint schema a new model identity or revision if the slot mapping, order, rule, geometry, impulses or other numerical parameters change.

For each positive RK4 step, hold the starting membership fixed. At each stage accumulate the radial law on its current neighbors, then the live springs in ascending lifetime ID, even outside the radial cutoff. For a displacement $d$ from first endpoint to second, a live spring contributes $-kd$ to the second and its opposite to the first. Use the weighted endpoint for the following decisions.

1. For radii `[formation, release]`, retire active slots strictly beyond the release radius. Only slots absent at the start of this step can attempt formation. They qualify at or below the formation radius.
2. Reserve sites for survivors. Resolve attempts with the declared [selection rule](CONNECTIONS.md#selecting-new-connections). Priority takes each feasible slot in rank order. Maximum cardinality maximizes count first and uses that order for ties.
3. Issue consecutive IDs to winners. Sum any fixed endpoint impulses, first by increasing retired ID and then by formation rank. Apply the total divided by each mass once. Commit the new clock, positions, velocities and IDs together. With no events there is no velocity adjustment.

This consumer runs the [three-particle reference](../verification/w04/README.md#coupled-particle-motion) with just the `particles` feature. The slot order is AC, AB, BC. Accepting AC alone would block the two simultaneous formations.

```rust
use staged_physics::{
    Axis, Dimensionless, FormationRule, Impulse, LinearSpring, Masses, Model,
    PairImpulse, ParticleFields, Positions, RungeKutta4, SimulationTime,
    SpringNetwork, Velocities,
    compute::{ExecutionContext, Field, Inputs, Program},
    math::{CartesianSpace, PairMode},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::resolve(manifest, Dimensionless)?;
    let sites = Axis::with_length(3)?;
    let axis = Axis::with_length(1)?;
    let mut x = Positions::declare(&model, &sites, &axis)?;
    let mut v = Velocities::declare(&model, &sites, &axis)?;
    let masses = Masses::declare(&model, &sites)?;
    let mut time = SimulationTime::declare(&model)?;
    let mut particles = ParticleFields::<_, 1>::new(&mut x, &mut v, &masses)?;

    let spring = LinearSpring::new(3.0)?;
    let contact = spring.within(CartesianSpace::open()?, 1.0)?;
    let slots = [(0, 2), (0, 1), (1, 2)]
        .into_iter()
        .map(|(i, j)| PairMode::Unordered.pair(i, j).unwrap())
        .collect();
    let network = SpringNetwork::new(
        contact, spring, [1.0, 1.5], FormationRule::MaximumCardinality,
        slots, vec![1, 2, 1],
    )?.with_impulses(
        PairImpulse::balanced([Impulse(-0.5)]),
        PairImpulse::balanced([Impulse(0.5)]),
    )?;
    let mut ids = manifest.field(staged_physics::compute::Counter, [network.state_len()])?;
    let step = particles
        .connected_dynamics(&mut time, &mut ids, network)
        .integrate(RungeKutta4, 0.5)?;
    let program = manifest.program().transition(step);
    let plan = program.prepare(&ExecutionContext::declare())?;
    let mut input = Inputs::new();
    x.bind(&mut input, [-2.0, 0.0, 2.0])?;
    v.bind(&mut input, [3.0, 0.0, -3.0])?;
    masses.bind(&mut input, [1.0; 3])?;
    time.bind(&mut input, 0.0)?;
    input.bind(&ids, [0, 0, 0, 0])?;
    let mut run = plan.instantiate(input)?;
    run.execute()?;
    assert_eq!(run.observe(&ids)?, [0, 1, 2, 2]);
    run.execute_steps(2)?;
    assert_eq!(run.observe(&ids)?, [0, 0, 0, 2]);
    Ok(())
}
```

### Host connection storage

Motion and event selection each reconstruct live rows from the same ID field. The [host implementation](../src/network_dynamics.rs) pairs each workspace with a [fixed table](https://github.com/dingyisun0101/staged-compute/blob/9c84529e126e56db254ecca113cd0aca0ba9c7e1/docs/CONTRACT.md#fixed-host-tables) declared as `FixedTable::<Connection<D>>::workspace(k)?` for $k$ slots. A run allocates both tables at instantiation if the grant allows. When private storage exceeds the limit, the two operations can reuse one buffer because all four RK4 stages finish before selection starts. Each call begins with an empty table. The order index, RK4 and matching workspaces stay private.

The [allocation and restart checks](../verification/w04/README.md#connection-order-and-host-storage) cover both memory layouts. The table contents never enter a checkpoint.

### Mixed execution

With `particles,cuda`, the same declaration offers the [mixed implementation](../src/cuda_network.rs) when it covers the whole program. Use the [compute placement contract](https://github.com/dingyisun0101/staged-compute/blob/9df1574d1555e2c7c3d92f057d537aaf143d773d/docs/CONTRACT.md#mixed-placement). Give `grant_gpu` the workload projection including host matching and scheduled observations. Call `with_transfer_cost` with the two byte rates and synchronization cost. `Automatic` considers the full cost before selecting CPU or mixed execution. `Required(Mixed)` requires the split. `Required(Gpu)` rejects it. No public model change is needed to change placement.

The mixed provider keeps the motion tables and clock on CUDA. Each lane sums partners in logical order and then gathers incident links in lifetime order. The CPU downloads endpoint positions and a status word, solves the boundary with the same [exact selector](../src/boundary.rs), and uploads new partner lists only on change. The provider captures a separate graph for the checked velocity update. A nonzero momentum total is copied into idle RK4 storage before replay. With no impulse, the provider skips this graph. A failed device batch invalidates the run until restoration. The host path rolls back the failed step. Both rebuild ordered connections from the ID field after restoration.

For $n$ particles in $D$ components and $k$ slots the adjacency table has $n+1+2k$ signed 32-bit entries. The CPU keeps one preallocated table of live rows in slot order for the exact solver. It rebuilds these rows and the ordered adjacency together at initialization, on restore and after each membership change. The planner charges that row table, both adjacency copies, both ID buffers, the position download buffer, index construction, matching and impulse scratch, and the resident motion buffers. The exchange bound per step is $8nD+8$ bytes down, $8nD+4(n+1+2k)$ bytes up, and two explicit synchronizations. Stable membership requires only the first download and wait. This scheme suits a fixed list of eligible links. Declaring every possible pair can need quadratic space. The [mixed tests](../verification/w04/README.md#mixed-spring-networks) check correctness and routing with synthetic costs. The earlier [network timing comparison](W04-NETWORK-RESULTS.md) uses measured placement and transfer costs. With one CPU caller and an RTX 4090, Automatic selected indexed CPU at 64 particles and mixed execution at 512.

In the [network holdout](W04-HOLDOUT-RESULTS.md#persistent-springs), the graph projection chose mixed execution too early at 88 particles. Replacing the transfer bound with observed traffic at the same prices would have reduced the projected cost further. The measured native mixed path took 108.01 ms versus 96.36 ms for indexed CPU.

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

let mut x = fields.real([2, 1])?;
let mut v = fields.real([2, 1])?;
let space = CartesianSpace::<1>::open()?;
let spring = LinearSpring::new(3.0)?;
let bytes = ParticleRk4::<1>::storage_bytes(2)?;
let work = Workspace::new(bytes, || {
    ParticleRk4::<1>::new(2).map_err(|_| Error::AllocationFailed)
});
let motion = manifest.simultaneous((&mut x, &mut v), |(mut x, mut v)| {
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

let plan = manifest.program().transition(motion)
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

When active links and formation proposals compete for the same space, combine the fixed workspace with [`ScratchPool::workspace(bytes)`](https://github.com/dingyisun0101/staged-compute/blob/83c2a079c3fb00784e082eaaf659a6f140baad7d/docs/CONTRACT.md#variable-host-tables) using `zip`. Reserve the largest possible simultaneous mix. Use `pool.table::<Connection<D>>(active)?` and `pool.table::<FormationCandidate>(possible)?` for the current mix. A table starts empty. Push only valid rows, then pass the occupied slices to the solver. In the [three-pair check](../verification/w04/README.md#host-workspace-admission), at most three slots are live across both tables. The pool can retain or evict idle tables as occupancy changes.

In that fixture, motion also uses a managed table for active rows. After the four stages, it releases those rows before the boundary reads the same lifetimes. Under a tight grant, compute can [share the backing cache](https://github.com/dingyisun0101/staged-compute/blob/83c2a079c3fb00784e082eaaf659a6f140baad7d/docs/CONTRACT.md#sharing-host-tables-under-memory-pressure) across the two operations. Each local limit still applies. The RK4 and matching workspaces stay private. For predictable slot counts, see the [fixed tables in `SpringNetwork`](#host-connection-storage).

A workspace bound limits the implementation. It never chooses which particles may interact. Reject excess demand before adding rows or evaluating predicates. The host discards a failed proposal. In-place restoration reuses scratch and a new run reconstructs it. Keep every quantity that affects future motion in the model inputs or checkpoint fields.
