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
