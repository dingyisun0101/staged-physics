# Impulses and Langevin dynamics

These two laws can act on the same site. Each has its own physical parameters, sampling purpose and place in the evolution. The deterministic [open spring chain](CONTRACT.md) supplies the mass, conservative forces, initial conditions and boundary convention. In one spatial dimension write $q_i$ for displacement, $v_i$ for velocity, $m>0$ for mass and $F_i(q)$ for the net spring force. The laws also apply to a single free component.

## A discrete change of momentum

At a declared boundary the model supplies a signed impulse $J_i$ in momentum units. Apply the jump once after the completed integration interval, before observing the new state.

$$q_i^+=q_i^-,\qquad v_i^+=v_i^-+J_i/m.$$

The sampler and amplitude belong to the declared impulse law. There is no automatic factor of elapsed time, damping or temperature. The mechanical energy change at the jump is $J_i v_i^-+J_i^2/(2m)$. At fixed impulse distribution, changing the frequency of the jumps changes the forcing per unit time. A zero impulse leaves velocity unchanged.

## A continuous heat bath

For a constant relaxation rate $\gamma\ge0$ in inverse time and thermal energy $\theta=k_B T\ge0$, use independent standard Wiener processes $W_i$ for each site. Use consistent scales for energy, mass, time and length. A dimensional model supplies thermal energy directly. A dimensionless model supplies the corresponding reduced values.

$$dq_i=v_i\,dt,\qquad dv_i=\left(F_i(q)/m-\gamma v_i\right)dt+\sqrt{2\gamma\theta/m}\,dW_i.$$

Over a bath subinterval of duration $h>0$, freeze displacement and evolve just damping and diffusion. With a fresh standard normal $Z_i$ independent of the incoming velocity, the [Ornstein–Uhlenbeck update](https://docs.lammps.org/stable/fix_baoab.html) is

$$a=e^{-\gamma h},\qquad b=\sqrt{(1-e^{-2\gamma h})\theta/m},\qquad v_i'=a v_i+b Z_i.$$

This substep is exact in distribution for the isolated bath. A finite step combining the bath with spring forces is a numerical approximation. With the bath alone, the conditional mean is $a v_i$ and the conditional variance is $b^2$. An incoming equilibrium velocity with variance $\theta/m$ retains that variance. At zero relaxation the bath is the identity. At zero thermal energy only damping remains. Mechanical energy can change under either forcing law.

## Sampling and replay

The caller owns the indexed experiment record. A jump and a bath draw at the same step and site use distinct purposes. Use global site indices and logical components, independent of the execution order. A step with two different draws for the same component must distinguish their coordinates. Keep the next event coordinate with accepted state. Observations and failed attempts cannot consume an event. A retry of the same prescribed step reuses its draws.

The [standalone laws](../src/forcing.rs) consume explicit impulses or standard normal values. They have no generator state. They use finite binary64 values and reject invalid parameters or unrepresentable updates. The bath prepares the decay and velocity scale once per choice of mass, rate, thermal energy and interval. It uses the exponential minus one directly for the variance factor to retain weak coupling. No change to the existing RK4 method is implied.

The [component tests](../tests/forcing.rs) check momentum and energy jumps, conditional moments, zero limits and small positive relaxation independently. They exercise the local identities with supplied values. Scheduling and integration require separate checks.

## Scheduled events in the spring chain

The host model can declare a jump, a bath interval or both as separate transitions. A single ordered program publishes all fields and counters together. For one jump per integration step, bind the first event to zero and append the jump after integration. The first event then acts on the velocity at the end of the first interval. For a bath operation, supply its own interval and a registered binary64 standard normal. A fresh event belongs to each invocation of the bath, including each substep if the integrator splits the interval. Reuse the same event sequence for successive substeps of a single bath.

The [indexed vector operation](https://github.com/dingyisun0101/staged-math/blob/78aa039a94ce7ef3c11c7b58e783a2f3df9060cd/docs/RANDOM.md#indexed-vector-transitions) stores a resolved seed and an unsigned 64-bit event number for each sequence. The map is fixed when declaring the program. Bindings select the replicate and starting coordinates for each independent run. Register both event fields in the checkpoint, including when the current amplitude is zero. Preserve the sampling record and include phase order, interval lengths, impulse law and bath parameters in the model identity.

For the discrete verification case, the chain has unit mass and tether stiffness, coupling 0.25, time increment 1/64 and three sites. Initially only the first site is displaced by one unit and all velocities are zero. After each RK4 step apply a signed impulse of magnitude 1/32 per site. The high bit of indexed word zero chooses positive for one and negative for zero. This is a test law. Callers supply their own map from the registered sample to signed impulse.

For a separate bath check, choose mass 2, thermal energy 6, relaxation rate twice the natural logarithm of 2 and duration 1/2. Each call halves the incoming velocity and adds 1.5 times a standard normal. Follow it with an impulse of magnitude 1/4, giving a velocity change of magnitude 1/8. Check the bath and impulse purposes independently. This test uses frozen positions to isolate the bath and jump from the conservative integrator.

## Declaring the two effects

Enable the `chain` feature. The first program advances the chain and applies an impulse. The second one exercises the isolated bath from the same initial velocities. The two runs own independent state.

```rust
use staged_physics::{
    Axis, Dimensionless, Displacement, Model, RungeKutta4, Velocity,
    compute::{ExecutionContext, Inputs, Program},
    math::random::{ExperimentRng, NormalTransform, Purpose, Stream},
};

let model = Model::declare(Dimensionless);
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
let mut jumps = sign.events()?;
let kick = chain.impulses(&mut v, &mut jumps, |word| {
    if word >> 63 == 0 { -1.0 / 32.0 } else { 1.0 / 32.0 }
})?;
let driven = Program::declare().transition(evolution).transition(kick);
jumps.bind(&mut inputs, &experiment, "chain", 0, 0)?;
let mut run = driven.prepare(&context)?.instantiate(&inputs)?;
run.execute_steps(64)?;
assert_eq!(run.observe(jumps.next_event())?, [64]);
```

For a thermal substep declare a separate sequence. In this dimensionless example the rate is 0.5, the thermal energy is 2 and the bath duration is 1/64.

```rust
let mut heat = normal.events()?;
let bath = chain.bath_step(&mut v, &mut heat, 0.5, 2.0, 1.0 / 64.0)?;
heat.bind(&mut inputs, &experiment, "chain", 0, 0)?;
let thermal = Program::declare().transition(bath).prepare(&context)?;
let mut other = thermal.instantiate(&inputs)?;
other.execute()?;
assert_eq!(other.observe(heat.next_event())?, [1]);
assert_eq!(run.observe(jumps.next_event())?, [64]);
```

The bath advances only velocity and its event coordinate. Its place relative to drift and conservative force updates belongs to the integration method. The current operations expose the bath substep and leave that ordering explicit. A dimensional chain requires `Impulse`, `FrictionRate`, `ThermalEnergy` and `TimeStep` at the corresponding boundaries. A uniform draw cannot stand in for the required normal even if both use binary64.

The [schedule tests](../tests/support/forcing.rs) compare all 64 post-jump states and energies against independent RK4 and direct indexed words. A step-19 restart must produce the same final archive as an uninterrupted batch. For the separate thermal test, paired runs use identical draws and different observation schedules. Both must match the analytic recurrence within rounding error and finish with identical archive bytes. Failure of the last operation must preserve the previous state and both event coordinates.

These new transitions run on the CPU. Requiring a GPU for a program containing them fails preparation. The existing CUDA RK4 and indexed sampling tests cover separate operations. The W01 timing results apply to the deterministic workloads only.
