//! Independent local and neighboring force contributions for the W01 chain.

use crate::{
    Baoab, Convention, Displacement, Error, LangevinBath, LinearSpring, Mass, Model, Result,
    RungeKutta4, TimeStep, Velocity,
    compute::{CheckpointSchema, Inputs, Measurement, Transition},
    math::law::{self, SampleValue, Term},
    math::random::{IndexedEvents, RandomEvent},
    math::{NewObject, Real, ResultIn, Scalar},
};
use std::marker::PhantomData;

/// Fixed numerical coefficients. The coupling strength remains a per-run input.
#[derive(Clone, Copy)]
struct Law {
    mass: f64,
    tether: LinearSpring,
}

impl Law {
    /// In a missing neighbor slot the displacement repeats the local value.
    #[inline]
    fn acceleration(self, [left, x, right]: [f64; 3], c: f64) -> f64 {
        let link = LinearSpring(c);
        let local = self.tether.force(x);
        let from_left = link.force(x - left);
        let from_right = link.force(x - right);
        (local + from_left + from_right) / self.mass
    }
    /// Assign each connecting spring to its left endpoint exactly once.
    #[inline]
    fn energy(self, [_left, x, right]: [f64; 3], v: f64, c: f64) -> f64 {
        0.5 * (self.mass * (v * v)
            + self.tether.twice_potential(x)
            + LinearSpring(c).twice_potential(right - x))
    }
}

/// An open chain with a local spring at every site and one spring per adjacent pair.
/// It defines the law independently of the displacement and velocity fields.
pub struct SpringChain<M: Convention> {
    law: Law,
    coupling: Scalar<Real>,
    key: crate::compute::ReductionKey<f64>,
    mode: PhantomData<M>,
}
impl<M: Convention> Model<M> {
    /// Fix positive mass and restoring stiffness when declaring the equations.
    pub fn spring_chain(&self, mass: M::Mass, tether: M::Stiffness) -> Result<SpringChain<M>> {
        let mass = M::mass(mass);
        let tether = M::stiffness(tether);
        if !mass.is_finite() || mass <= 0.0 || !tether.is_finite() || tether <= 0.0 {
            return Err(Error::Kernel(
                "mass and tether stiffness must be finite and positive",
            ));
        }
        Ok(SpringChain {
            law: Law {
                mass,
                tether: LinearSpring(tether),
            },
            coupling: self.0.scalar()?,
            key: Default::default(),
            mode: PhantomData,
        })
    }
}

impl<M: Convention> SpringChain<M> {
    /// Bind a finite nonnegative connection stiffness. Zero decouples the sites.
    pub fn bind_coupling(&self, inputs: &mut Inputs, c: M::Stiffness) -> Result<()> {
        let link =
            LinearSpring::new(M::stiffness(c)).map_err(|_| Error::Kernel("invalid coupling"))?;
        self.coupling.bind(inputs, link.0)
    }

    /// Register this chain's per-run coupling in a portable snapshot without
    /// exposing its private field for unchecked binding. The model revision
    /// must also identify the fixed mass, tether, units and integration rule.
    pub fn checkpoint_coupling(&self, schema: &mut CheckpointSchema, key: &str) -> Result<()> {
        schema.field(key, self.coupling.field())
    }

    /// Apply a custom dimensionless sample law multiplied by a signed
    /// momentum scale. Build the expression once. Each site evaluates it
    /// on one draw at the selected boundary, keeping displacement fixed.
    ///
    /// ```compile_fail
    /// use staged_physics::{Axis,Model,Mass,Dimensional,Stiffness,Velocity,math::random::Purpose};
    /// let model = Model::resolve(staged_physics::compute::Precision::Double.prepare(|m|m),Dimensional).unwrap();
    /// let mut v = Velocity::declare(&model, &Axis::with_length(1).unwrap()).unwrap();
    /// let chain = model.spring_chain(Mass(1.0), Stiffness(1.0)).unwrap();
    /// let mut events = Purpose::named("sign").word(0).events(staged_physics::compute::Precision::Double.prepare(|m|m)).unwrap();
    /// chain.impulses(&mut v, &mut events, 0.25, |w| w.bit::<63>().select(1.,-1.)).unwrap();
    /// ```
    pub fn impulses<F, S, N>(
        &self,
        velocity: &mut Velocity<M>,
        events: &mut IndexedEvents<'_, F>,
        scale: M::Impulse,
        build: impl FnOnce(law::Law<S>) -> law::Law<S, N>,
    ) -> Result<Transition>
    where
        F: Fn(RandomEvent) -> S + Copy + Send + Sync + 'static,
        S: SampleValue,
        N: Term<S, Value = f64>,
    {
        let scale = M::impulse(scale).0;
        if !scale.is_finite() {
            return Err(Error::Kernel("invalid impulse scale"));
        }
        let law = build(law::Law::input())
            .finish()
            .ok_or(Error::Kernel("invalid impulse law"))?;
        let mass = Mass(self.law.mass);
        // Specialize outside the site loop. Preserve signed zero when the
        // momentum increment is exactly zero, including a rounded product.
        let step = if mass.0 == 1.0 {
            events.finite_transition(&mut velocity.0, "momentum impulse", move |v, sample| {
                let j = scale * law.evaluate(sample)?;
                Some(if j == 0.0 { v } else { v + j })
            })?
        } else {
            events.finite_transition(&mut velocity.0, "momentum impulse", move |v, sample| {
                crate::Impulse(scale * law.evaluate(sample)?)
                    .apply(mass, v)
                    .ok()
            })?
        };
        #[cfg(feature = "cuda")]
        let step = if let Some(events) = events.cuda(1) {
            crate::cuda_stage::impulse(
                step,
                velocity.field(),
                events,
                scale,
                mass.0,
                law.cuda_source(),
            )?
        } else {
            step
        };
        Ok(step)
    }

    /// Run an arbitrary host callback that returns momentum in model units.
    /// A required GPU placement rejects this transition during preparation.
    pub fn host_impulses<F, S>(
        &self,
        velocity: &mut Velocity<M>,
        events: &mut IndexedEvents<'_, F>,
        law: impl Fn(S) -> M::Impulse + Send + Sync + 'static,
    ) -> Result<Transition>
    where
        F: Fn(RandomEvent) -> S + Copy + Send + Sync + 'static,
    {
        let mass = Mass(self.law.mass);
        events.transition(&mut velocity.0, "momentum impulse", move |v, sample| {
            M::impulse(law(sample))
                .apply(mass, v)
                .map_err(|_| Error::Kernel("invalid momentum impulse or velocity"))
        })
    }

    /// Evolve only the Langevin bath for the supplied interval. A complete
    /// integrator also schedules deterministic motion. The indexed sampler
    /// must declare a binary64 standard normal. Each call advances its own
    /// event number once, even when the noise amplitude is zero.
    pub fn bath_step<F>(
        &self,
        velocity: &mut Velocity<M>,
        events: &mut IndexedEvents<'_, F>,
        rate: M::Rate,
        energy: M::ThermalEnergy,
        interval: M::Step,
    ) -> Result<Transition>
    where
        F: Fn(RandomEvent) -> f64 + Copy + Send + Sync + 'static,
    {
        if events.normal_transform_f64().is_none() {
            return Err(Error::Kernel("Langevin bath requires standard normal f64"));
        }
        let bath = LangevinBath::new(M::rate(rate), M::thermal(energy))
            .and_then(|b| b.velocity_step(Mass(self.law.mass), TimeStep(M::step(interval))))
            .map_err(|_| Error::Kernel("invalid Langevin bath parameters"))?;
        let (decay, scale) = bath.coefficients();
        let step = if scale == 0. {
            events.finite_transition(&mut velocity.0, "Langevin bath", move |v, z| {
                z.is_finite().then_some(decay * v)
            })?
        } else {
            events.finite_transition(&mut velocity.0, "Langevin bath", move |v, z| {
                Some(decay * v + scale * z)
            })?
        };
        #[cfg(feature = "cuda")]
        let step = if let Some(sampler) = events.cuda(0) {
            crate::cuda_stage::bath(step, velocity.field(), sampler, bath)?
        } else {
            step
        };
        Ok(step)
    }

    /// Derive a live scalar without advancing either field. Retain its
    /// at_initialization() handle for this run's original energy.
    pub fn energy(&self, x: &Displacement<M>, v: &Velocity<M>) -> Result<Measurement<f64>> {
        let law = self.law;
        (&x.0, &v.0)
            .result_in(NewObject)
            .sum_sites(&self.coupling, move |window, speed, c| {
                law.energy(window, speed, c)
            })
            .finish()
            .map(|m| m.with_device_reduction(&self.key))
    }

    /// Declare the equations x' = v and v' = total force / mass before choosing the method.
    ///
    /// ```compile_fail
    /// use staged_physics::{Axis,Displacement,Velocity,Dimensionless,Model};
    /// let model=Model::resolve(staged_physics::compute::Precision::Double.prepare(|m|m),Dimensionless).unwrap();
    /// let chain=model.spring_chain(1.0,1.0).unwrap();
    /// let axis=Axis::with_length(3).unwrap();
    /// let mut q=Displacement::declare(&model,&axis).unwrap();
    /// let mut v=Velocity::declare(&model,&axis).unwrap();
    /// chain.dynamics(&mut v,&mut q).unwrap();
    /// ```
    pub fn dynamics<'a>(
        &'a self,
        x: &'a mut Displacement<M>,
        v: &'a mut Velocity<M>,
    ) -> Result<Dynamics<'a, M>> {
        x.0.check_alignment(&v.0)?;
        Ok(Dynamics { chain: self, x, v })
    }
}

/// The open-chain equations and their authorized state, independent of the step size.
pub struct Dynamics<'a, M: Convention> {
    chain: &'a SpringChain<M>,
    x: &'a mut Displacement<M>,
    v: &'a mut Velocity<M>,
}
impl<M: Convention> Dynamics<'_, M> {
    /// Lower one prescribed step to a coupled transition using the declared method.
    pub fn integrate(self, method: RungeKutta4, step: M::Step) -> Result<Transition> {
        let law = self.chain.law;
        let dt = M::step(step);
        let transition = self.x.0.simultaneous_with(&mut self.v.0, |pair| {
            if law.mass == 1.0 && law.tether.0 == 1.0 {
                // The unit law has no division. Specialize at declaration, never per site.
                crate::chain_rk4::integrate(
                    pair,
                    method,
                    dt,
                    &self.chain.coupling,
                    |[l, x, r], c| -x + c * (l - x) + c * (r - x),
                )
            } else {
                crate::chain_rk4::integrate(
                    pair,
                    method,
                    dt,
                    &self.chain.coupling,
                    move |window, c| law.acceleration(window, c),
                )
            }
        })?;
        #[cfg(feature = "cuda")]
        let transition = crate::cuda_stage::chain(
            transition,
            &self.chain.key,
            (self.x.field(), self.v.field(), self.chain.coupling.field()),
            (law.mass, law.tether.0, dt),
            None,
        )?;
        Ok(transition)
    }
}

/// A spring chain coupled to a constant Langevin bath. Selecting the law
/// leaves the time discretization and indexed event sequence to integration.
pub struct LangevinDynamics<'a, M: Convention> {
    dynamics: Dynamics<'a, M>,
    bath: LangevinBath,
}

impl<'a, M: Convention> Dynamics<'a, M> {
    /// Add linear drag and thermal diffusion to the conservative equations.
    /// The rate has units of reciprocal time. Energy is k_B T.
    ///
    /// ```compile_fail
    /// use staged_physics::{Axis, Dimensional, Displacement, Mass, Model, Stiffness,
    ///     ThermalEnergy, FrictionRate, Velocity};
    /// let m = Model::resolve(staged_physics::compute::Precision::Double.prepare(|m|m),Dimensional).unwrap();
    /// let chain = m.spring_chain(Mass(1.0), Stiffness(1.0)).unwrap();
    /// let axis = Axis::with_length(1).unwrap();
    /// let mut q = Displacement::declare(&m, &axis).unwrap();
    /// let mut v = Velocity::declare(&m, &axis).unwrap();
    /// chain.dynamics(&mut q, &mut v).unwrap()
    ///     .langevin(ThermalEnergy(2.0), FrictionRate(0.5)).unwrap();
    /// ```
    pub fn langevin(
        self,
        rate: M::Rate,
        energy: M::ThermalEnergy,
    ) -> Result<LangevinDynamics<'a, M>> {
        let bath = LangevinBath::new(M::rate(rate), M::thermal(energy))
            .map_err(|_| Error::Kernel("invalid Langevin bath parameters"))?;
        Ok(LangevinDynamics {
            dynamics: self,
            bath,
        })
    }
}

impl<M: Convention> LangevinDynamics<'_, M> {
    /// Declare a complete prescribed BAOAB step. One registered normal
    /// belongs to each site and event, including in the zero-amplitude limit.
    /// The returned transition can precede a separate discrete impulse.
    pub fn integrate<F>(
        self,
        method: Baoab,
        step: M::Step,
        events: &mut IndexedEvents<'_, F>,
    ) -> Result<Transition>
    where
        F: Fn(RandomEvent) -> f64 + Copy + Send + Sync + 'static,
    {
        let Dynamics { chain, x, v } = self.dynamics;
        let law = chain.law;
        let dt = M::step(step);
        let method = method
            .prepare(dt)
            .map_err(|_| Error::Kernel("invalid BAOAB interval"))?;
        let bath = self
            .bath
            .velocity_step(Mass(law.mass), TimeStep(dt))
            .map_err(|_| Error::Kernel("invalid Langevin bath parameters"))?;
        let apply = move |velocity, draw| bath.apply(velocity, draw).ok();
        let transition = if law.mass == 1. && law.tether.0 == 1. {
            method.transition(
                (&mut x.0, &mut v.0),
                &chain.coupling,
                events,
                |[l, x, r], c| -x + (-c) * (x - l) + (-c) * (x - r),
                apply,
            )?
        } else {
            method.transition(
                (&mut x.0, &mut v.0),
                &chain.coupling,
                events,
                move |window, c| law.acceleration(window, c),
                apply,
            )?
        };
        #[cfg(feature = "cuda")]
        let transition = if let Some(sampler) = events.cuda(0) {
            crate::cuda_stage::chain(
                transition,
                &chain.key,
                (x.field(), v.field(), chain.coupling.field()),
                (law.mass, law.tether.0, dt),
                Some((sampler, bath)),
            )?
        } else {
            transition
        };
        Ok(transition)
    }
}

#[test]
fn initial_acceleration_at_open_ends() {
    let law = Law {
        mass: 1.0,
        tether: LinearSpring(1.0),
    };
    let windows = [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0; 3]];
    assert_eq!(windows.map(|w| law.acceleration(w, 1.0)), [-2.0, 1.0, 0.0]);
    assert_eq!(windows.map(|w| law.acceleration(w, 0.0)), [-1.0, 0.0, 0.0]);
}
