# Impulses and Langevin dynamics

For discrete changes to the interaction graph, see [formation and breakage at a boundary](CONNECTIONS.md#formation-and-breakage-at-a-boundary). Those trials have separate sampling purposes from mechanical forcing.

These two laws can act on the same site. Each has its own physical parameters, sampling purpose and place in the evolution. The deterministic [open spring chain](CONTRACT.md) supplies the mass, conservative forces, initial conditions and boundary convention. In one spatial dimension write $q_i$ for displacement, $v_i$ for velocity, $m>0$ for mass and $F_i(q)$ for the net spring force. The laws also apply to a single free component.

## A discrete change of momentum

At a declared boundary the model supplies a signed impulse $J_i$ in momentum units. Apply the jump once after the completed integration interval, before observing the new state.

$$q_i^+=q_i^-,\qquad v_i^+=v_i^-+J_i/m.$$

The sampler and amplitude belong to the declared impulse law. There is no automatic factor of elapsed time, damping or temperature. The mechanical energy change at the jump is $J_i v_i^-+J_i^2/(2m)$. At fixed impulse distribution, changing the frequency of the jumps changes the forcing per unit time. A zero impulse leaves velocity unchanged. For [connection impulses](CONNECTIONS.md#impulses-on-accepted-connection-changes), use the sum of all accepted contributions at this particle for $J_i$. This includes cross terms in the kinetic energy change.

## A continuous heat bath

For a constant relaxation rate $\gamma\ge0$ in inverse time and thermal energy $\theta=k_B T\ge0$, use independent standard Wiener processes $W_i$ for each site. Use consistent scales for energy, mass, time and length. A dimensional model supplies thermal energy directly. A dimensionless model supplies the corresponding reduced values.

$$dq_i=v_i\,dt,\qquad dv_i=\left(F_i(q)/m-\gamma v_i\right)dt+\sqrt{2\gamma\theta/m}\,dW_i.$$

Over a bath subinterval of duration $h>0$, freeze displacement and evolve just damping and diffusion. With a fresh standard normal $Z_i$ independent of the incoming velocity, the [Ornstein–Uhlenbeck update](https://docs.lammps.org/stable/fix_baoab.html) is

$$a=e^{-\gamma h},\qquad b=\sqrt{(1-e^{-2\gamma h})\theta/m},\qquad v_i'=a v_i+b Z_i.$$

This substep is exact in distribution for the isolated bath. A finite step combining the bath with spring forces is a numerical approximation. With the bath alone, the conditional mean is $a v_i$ and the conditional variance is $b^2$. An incoming equilibrium velocity with variance $\theta/m$ retains that variance. At zero relaxation the bath is the identity. At zero thermal energy only damping remains. Mechanical energy can change under either forcing law.

## Full Langevin integration with BAOAB

The prescribed [BAOAB splitting](https://docs.lammps.org/stable/fix_baoab.html) advances the complete Langevin equation above over one positive, finite time increment $h$. The spring law supplies the acceleration $f_i(q)=F_i(q)/m$. Prepare the decay $a$ and scale $b$ for the full interval $h$ once. Let $d=h/2$. For each site, use the following order.

| Stage | Update |
| --- | --- |
| B | $u_i=v_i+d f_i(q)$ |
| A | $r_i=q_i+d u_i$ |
| O | $w_i=a u_i+b Z_i$ |
| A | $q_i'=r_i+d w_i$ |
| B | $v_i'=w_i+d f_i(q')$ |

Both force evaluations use the open-chain boundary convention. The second one reads the complete new displacement field, including both neighbors where present. Use the two drift additions in the stated order even at zero relaxation. In that limit the equations reduce to velocity Verlet. Rounding can differ from a single full drift. Thermal energy zero with positive relaxation retains damping.

One successful step uses one registered binary64 standard normal per site at the current bath event and component zero. The event advances once even when the amplitude vanishes. On the host a failed stage leaves both fields, the event number and the completed step count at their last accepted values. A failed CUDA batch invalidates the run until restoration. A discrete impulse may follow the final B with its own purpose. All effects in one program step publish together. The elapsed time per completed step remains $h$.

The model owner selects a stable step for the force law and records the method, $h$, mass, stiffness, relaxation rate, thermal energy, arithmetic policy and event mapping. Positive finite inputs alone do not establish stability. A checkpoint at a completed boundary needs no intermediate stage or pending draw. Retain the coupling, both state fields, any initial observations, resolved seed and next event with the experiment identity.

The [verification cases](#running-the-complete-model) address individual trajectories and reproducible draws. The [W03 equilibrium study](W03-RESULTS.md) separately checks stationary and finite-time moments on CPU and CUDA. For a harmonic mode of squared angular frequency $\omega^2$, the stable BAOAB velocity second moment at the end of the full step has a factor $1-h^2\omega^2/4$ relative to the continuous thermal target. The position second moment retains its thermal value. Use the [stationary covariance reference](../verification/w03/PROTOCOL.md#independent-reference) when interpreting coarse-step kinetic energies. Extra impulses change the prediction.

## Sampling and replay

The caller owns the indexed experiment record. A jump and a bath draw at the same step and site use distinct purposes. Use global site indices and logical components, independent of the execution order. A step with two different draws for the same component must distinguish their coordinates. Keep the next event coordinate with accepted state. Observations and failed attempts cannot consume an event. A retry of the same prescribed step reuses its draws.

The [standalone laws](../src/forcing.rs) consume explicit impulses or standard normal values. They have no generator state. They use finite binary64 values and reject invalid parameters or unrepresentable updates. The bath prepares the decay and velocity scale once per choice of mass, rate, thermal energy and interval. It uses the exponential minus one directly for the variance factor to retain weak coupling. No change to the existing RK4 method is implied.

The [component tests](../tests/forcing.rs) check momentum and energy jumps, conditional moments, zero limits and small positive relaxation independently. They exercise the local identities with supplied values. Scheduling and integration require separate checks.

## Scheduled events in the spring chain

The model can declare a jump, a bath interval or both as separate transitions. A single ordered program publishes all fields and counters together. For one jump per integration step, bind the first event to zero and append the jump after integration. The first event then acts on the velocity at the end of the first interval. For a bath operation, supply its own interval and a registered binary64 standard normal. A fresh event belongs to each invocation of the bath, including each substep if the integrator splits the interval. Reuse the same event sequence for successive substeps of a single bath.

The [indexed vector operation](https://github.com/dingyisun0101/staged-math/blob/3cb112a8d66dfeb47b70d08988c329ddb9564097/docs/RANDOM.md#indexed-vector-transitions) stores a resolved seed and an unsigned 64-bit event number for each sequence. The map is fixed when declaring the program. Bindings select the replicate and starting coordinates for each independent run. Register both event fields in the checkpoint, including when the current amplitude is zero. Preserve the sampling record and include phase order, interval lengths, impulse law and bath parameters in the model identity.

For the discrete verification case, the chain has unit mass and tether stiffness, coupling 0.25, time increment 1/64 and three sites. Initially only the first site is displaced by one unit and all velocities are zero. After each RK4 step apply a signed impulse of magnitude 1/32 per site. The high bit of indexed word zero chooses positive for one and negative for zero. This is a test law. The caller supplies a typed expression and the impulse scale.

For a separate bath check, choose mass 2, thermal energy 6, relaxation rate twice the natural logarithm of 2 and duration 1/2. Each call halves the incoming velocity and adds 1.5 times a standard normal. Follow it with an impulse of magnitude 1/4, giving a velocity change of magnitude 1/8. Check the bath and impulse purposes independently. This test uses frozen positions to isolate the bath and jump from the conservative integrator.

## Typed impulse laws

Use `chain.impulses(&mut v, &mut events, scale, |sample| expression)`. The closure builds a [typed scalar law](https://github.com/dingyisun0101/staged-math/blob/3cb112a8d66dfeb47b70d08988c329ddb9564097/docs/CONTRACT.md#typed-scalar-laws) once. Its dimensionless result multiplies the supplied momentum scale. The velocity then changes by that product divided by mass. Supply `Impulse(value)` in dimensional mode and a binary64 value in reduced units. A zero jump preserves the incoming velocity bits. A non-finite scale or expression constant fails at declaration.

For a word, `word.bit::<63>().select(1.0, -1.0)` gives a sign without a numeric conversion. For a binary64 uniform, `u.scalar_multiplication(2.0).scalar_subtraction(1.0)` centers the draw. The sample can be reused in multiple subexpressions without another draw. The selected branch alone is evaluated. Each evaluated arithmetic intermediate must be finite.

The earlier three-argument Rust callback is now `chain.host_impulses(&mut v, &mut events, callback)`. It returns the complete signed impulse directly. An arbitrary Rust callback requires host execution. Include the formula, scale and event schedule in the model revision used for restart. The provider name alone cannot distinguish different formulas.

### Recurring execution

For a single host law, a worker reuses global site coordinates for up to 16 steps and checks every intermediate value. In a composed plan the host joins each pass in declaration order. A failed host group replays from the last publication to locate the first failing step. CUDA local laws share the step and purpose prefix within a block for up to 128 steps. Every site keeps its own draw coordinates and velocity. Each synchronized boundary checks the device failure flag.

The [W02 protocol](../verification/w02/QUALIFICATION.md) measures each schedule with separate setup, recurring and completion timers. The [results](W02-RESULTS.md) cover eight fixed schedules and all four resource grants.

## Declaring the two effects

Enable the `chain` feature. The first program advances the chain and applies an impulse. The second one exercises the isolated bath from the same initial velocities. The two runs own independent state.

```rust
use staged_physics::{
    Axis, Dimensionless, Displacement, Model, RungeKutta4, Velocity,
    compute::{ExecutionContext, Inputs, Program},
    math::random::{ExperimentRng, NormalTransform, Purpose, Stream},
};

let model = Model::resolve(manifest, Dimensionless)?;
let chain = model.spring_chain(1.0, 1.0)?;
let axis = Axis::with_length(3)?;
let mut q = Displacement::declare(&model, &axis)?;
let mut v = Velocity::declare(&model, &axis)?;
let evolution = chain.dynamics(&mut q, &mut v)?.integrate(RungeKutta4, 1.0 / 64.0)?;
let mut inputs = Inputs::new();
q.bind(&mut inputs, [1.0, 0.0, 0.0])?;
v.bind(&mut inputs, [0.0; 3])?;
chain.bind_coupling(&mut inputs, 0.25)?;
let context = ExecutionContext::declare();

let sign = Purpose::named("chain.sign.v1").word(0);
let normal = Purpose::named("chain.bath.v1").standard_normal_f64(NormalTransform::Host);
let experiment = ExperimentRng::splitmix64_v1(
    17, [Stream::independent("chain", 0)], [sign.purpose(), normal.purpose()],
)?;
let mut jumps = sign.events(manifest)?;
let kick = chain.impulses(&mut v, &mut jumps, 1.0 / 32.0, |word| word.bit::<63>().select(1.0, -1.0))?;
let driven = manifest.program().transition(evolution).transition(kick);
jumps.bind(&mut inputs, &experiment, "chain", 0, 0)?;
let mut run = driven.prepare(&context)?.instantiate(&inputs)?;
run.execute_steps(64)?;
assert_eq!(run.observe(jumps.next_event())?, [64]);
```

For a thermal substep declare a separate sequence. In this dimensionless example the rate is 0.5, the thermal energy is 2 and the bath duration is 1/64.

```rust
let mut heat = normal.events(manifest)?;
let bath = chain.bath_step(&mut v, &mut heat, 0.5, 2.0, 1.0 / 64.0)?;
heat.bind(&mut inputs, &experiment, "chain", 0, 0)?;
let thermal = manifest.program().transition(bath).prepare(&context)?;
let mut other = thermal.instantiate(&inputs)?;
other.execute()?;
assert_eq!(other.observe(heat.next_event())?, [1]);
assert_eq!(run.observe(jumps.next_event())?, [64]);
```

The bath advances only velocity and its event coordinate. Its place relative to drift and conservative force updates belongs to the integration method. BAOAB schedules that substep between its two half drifts. A dimensional chain requires `Impulse`, `FrictionRate`, `ThermalEnergy` and `TimeStep` at the corresponding boundaries. A uniform draw cannot stand in for the required normal even if both use binary64.

The [schedule tests](../tests/support/forcing.rs) compare all 64 post-jump states and energies against independent RK4 and direct indexed words. A step-19 restart must produce the same final archive as an uninterrupted batch. For the separate thermal test, paired runs use identical draws and different observation schedules. Both must match the analytic recurrence within rounding error and finish with identical archive bytes. Failure of the last operation must preserve the previous state and both event coordinates.

## Running the complete model

The [Langevin example](../examples/langevin.rs) combines the continuous heat bath and a signed impulse in every step. After the two declarations above, a third independent program can use the same fields and bindings. Recreate the impulse transition because the earlier program owns its declaration.

```rust
use staged_physics::Baoab;
let step = chain.dynamics(&mut q, &mut v)?
    .langevin(0.5, 2.0)?
    .integrate(Baoab, 1.0 / 64.0, &mut heat)?;
let kick = chain.impulses(&mut v, &mut jumps, 1.0 / 32.0, |word| word.bit::<63>().select(1.0, -1.0))?;
let plan = manifest.program().transition(step).transition(kick).prepare(&context)?;
let mut combined = plan.instantiate(&inputs)?;
combined.execute_steps(64)?;
assert_eq!(combined.observe(heat.next_event())?, [64]);
assert_eq!(combined.observe(jumps.next_event())?, [64]);
```

Omit the second transition to integrate only the Langevin equation. The [mathematical method](https://github.com/dingyisun0101/staged-math/blob/3cb112a8d66dfeb47b70d08988c329ddb9564097/docs/CONTRACT.md#baoab-splitting) evaluates the stages in two passes using the two unpublished output fields. Physics supplies the conservative force and prepares the bath coefficients once. There is no per-step allocation of a noise array.

The executable uses a fixed experiment and the v2 schema for a same-provider restart. The schema checks the canonical experiment record and both active purposes. Use a fresh directory and compare the full final archives in separate processes.

```sh
python3 tools/limited_run.py --record target/langevin-build.json -- cargo build --locked --features chain --example langevin
d=$(mktemp -d)
bin=target/debug/examples/langevin
"$bin" reference > "$d/uninterrupted"
"$bin" save "$d/step19"
"$bin" resume "$d/step19" > "$d/resumed"
cmp "$d/uninterrupted" "$d/resumed"
```

The [BAOAB tests](../tests/support/baoab.rs) use a separate five-pass implementation with unit mass and stiffness, coupling 1/4 and interval 1/16. Setting $\gamma h=\log 2$ and $\theta=1$ gives $a=1/2$ and $b=\sqrt{3/4}$. The reference visits each bond once and applies these known coefficients directly. The tests compare the exact displacement, velocity and energy bits after each of 64 steps for lengths 1, 2, 3 and 257. They check a step-19 restart against uninterrupted paired runs, including cases with post-step impulses. Exhausting the impulse counter after the bath must roll back both counters and both fields.

A dimensional check with mass 2 and thermal energy 6 exercises the non-unit noise scale. The undamped unit oscillator starts at rest at displacement 1. At physical time 1, halving the increment from 1/16 to 1/32 and then to 1/64 must reduce the joint position and velocity error by a factor between 3.95 and 4.05 each time.

## Resident CUDA execution

Enable `cuda` and use `events_for` to resolve the sampling constraint before placement. The original `events()` form keeps the host implementation. For the independent case above the context can choose either device. This example requires a GPU and uses illustrative projection rates. Supply measured workload rates before using automatic placement for performance comparisons.

```rust
use staged_physics::compute::{Gpu, Projection, Required};
let mut thermal_events = normal.events_for(manifest, &experiment, "chain", 0)?;
let thermal_step = chain.dynamics(&mut q, &mut v)?
    .langevin(0.5, 2.0)?
    .integrate(Baoab, 1.0 / 64.0, &mut thermal_events)?;
let gpu = ExecutionContext::declare().grant_gpu(Projection {
    cpu_ps: 10, gpu_ps: 1, cpu_fixed_ns: 0, gpu_fixed_ns: 0,
}).select_device(Required(Gpu));
let mut jump_events = sign.events_for(manifest, &experiment, "chain", 0)?;
let impulse = chain.impulses(&mut v, &mut jump_events, 1.0 / 32.0, |word| {
    word.bit::<63>().select(1.0, -1.0)
})?;
let plan = manifest.program().transition(thermal_step).transition(impulse).prepare(&gpu)?;
assert_eq!(plan.provider(), "cuda-baoab-impulse");
jump_events.bind(&mut inputs, &experiment, "chain", 0, 5)?;
thermal_events.bind(&mut inputs, &experiment, "chain", 0, 0)?;
let mut thermal_run = plan.instantiate(&inputs)?;
thermal_run.execute_steps(131)?;
assert_eq!(thermal_run.observe(thermal_events.next_event())?, [131]);
assert_eq!(thermal_run.observe(jump_events.next_event())?, [136]);
```

A paired normal requires the transform registered for its purpose. A paired CUDA normal therefore requires CUDA. A paired host normal stays on CPU. A compatible replicate may reuse the plan with its own seed and initial event. Both coordinates retain all 64 integer bits. Native host and CUDA normals can differ. For bitwise replay, keep the same transform, hardware and numerical environment.

The [BAOAB provider](../src/cuda.rs) prepares the force, bath, indexed sampler and energy code once. A run captures 64 steps in one graph. Each step reads its current device counter. Only the final kick increments it, after all sites have sampled. The [isolated bath](../src/cuda_local.rs) takes the same event declaration through `chain.bath_step`. Its [kernel](../src/local.cu) advances up to 128 independent intervals per site in each launch. The provider supplies the starting coordinate by value and publishes the final coordinate after the batch completes. Both paths reject counter exhaustion before dispatch. A failed batch requires restoring a saved checkpoint.

The [schedule matcher](../src/cuda_stage.rs) recognizes an impulse alone or immediately after RK4, BAOAB or an isolated bath. A combined schedule needs the same velocity field on both stages and distinct event counters. Each stage must have an eligible device description. Other schedules can use a compatible host implementation. A required device that cannot execute the complete sequence fails preparation.

The [post-step kernel](../src/impulse.cu) runs on the same stream as the chain. A separate one-thread launch increments the jump counter after all sites finish reading it. For local programs one kernel advances both laws in order, with separate seeds and starting events. Neither path transfers the field between the two laws. The [impulse checks](../tests/support/impulse_cuda.rs) compare both clocks and both physical fields to independently evaluated draws and verify a step-19 restart through step 131. They also check an inactive division by zero and an evaluated failure followed by a comparison.

To run the combined example on CUDA, build it with `--features cuda` and supply `--cuda` before each of the `reference`, `save` and `resume` commands above. Use a new checkpoint path. The example records the selected transform in its experiment and rejects a cross-provider restart.

The [hardware checks](../tests/support/baoab_cuda.rs) start at event $2^{55}+3$. They generate normals in an independent CUDA launch and feed them to the native solver. The checks compare all 257 sites after each of 131 steps, then compare entire archives after graph replay and restart. They also exercise a cold bath, automatic placement, an overflowing counter, a non-finite stage and an isolated bath crossing a launch boundary. The W01 timing results apply only to the deterministic workloads.
