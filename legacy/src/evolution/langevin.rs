//! Exact Ornstein-Uhlenbeck velocity update with checkpointed random coordinates.
use crate::{
    native::{
        IntegerKind, Real, RealOperation, Values, domain_error, integer_kind, lower_real,
        read_counter, require, write_counter,
    },
    state::Particles,
};
use staged_math::{
    Result,
    algorithm::random::IndexedRng,
    domain::Real as RealDomain,
    execution::Update,
    kernel::{KernelBinding, KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    scalar::{IntegerBounds, Scalar},
};
/// Thermal bath with immutable indexed random identity and a numerical counter.
/// Thermal energy is k_B T, not an implicitly unit-converted temperature.
pub struct LangevinThermostat {
    friction: Scalar,
    thermal_energy: Scalar,
    counter: Scalar,
    random: IndexedRng,
    domain: u64,
}
impl LangevinThermostat {
    /// Declares a bath. Use math's `random::domain("model::bath")` for the explicit
    /// random purpose. The coordinate mapping is (counter, domain, particle, component).
    pub fn declare(random: IndexedRng, domain: u64) -> Result<Self> {
        let counter =
            Scalar::declare()?.with_integer_bounds(IntegerBounds::inclusive(0_u64..=u64::MAX)?)?;
        Ok(Self {
            friction: Scalar::declare()?.with_domain::<RealDomain>()?,
            thermal_energy: Scalar::declare()?.with_domain::<RealDomain>()?,
            counter,
            random,
            domain,
        })
    }
    /// Nonnegative friction coefficient in reciprocal time units.
    pub fn friction(&self) -> &Scalar {
        &self.friction
    }
    /// Initialization and first-binding access to friction.
    pub fn friction_mut(&mut self) -> &mut Scalar {
        &mut self.friction
    }
    /// Nonnegative bath thermal energy k_B T.
    pub fn thermal_energy(&self) -> &Scalar {
        &self.thermal_energy
    }
    /// Initialization and first-binding access to thermal energy.
    pub fn thermal_energy_mut(&mut self) -> &mut Scalar {
        &mut self.thermal_energy
    }
    /// Exact completed thermostat-call coordinate, automatically retained in checkpoints.
    pub fn counter(&self) -> &Scalar {
        &self.counter
    }
    /// Initialization and first-binding access to the exact stochastic coordinate.
    pub fn counter_mut(&mut self) -> &mut Scalar {
        &mut self.counter
    }
    /// Describes one velocity/counter update. Dead and rigid particles retain velocity.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn thermalize(&mut self, particles: &mut Particles, time_step: &Scalar) -> Result<Update> {
        particles.validate_schema()?;
        let mut kernel = KernelUpdate::declare("Langevin Ornstein-Uhlenbeck thermostat")?;
        let velocity = kernel.read(particles.velocities());
        let inverse_mass = kernel.read(particles.inverse_masses());
        let alive = kernel.read(particles.alive());
        let rigid = kernel.read(particles.rigid());
        let friction = kernel.read(&self.friction);
        let thermal = kernel.read(&self.thermal_energy);
        let step = kernel.read(time_step);
        let counter = kernel.read(&self.counter);
        let next_velocity = kernel.write_result_to(particles.velocities_mut());
        let next_counter = kernel.write_result_to(&mut self.counter);
        require(
            &mut kernel,
            &velocity,
            &[&inverse_mass, &friction, &thermal, &step, &next_velocity],
        )?;
        kernel.require_same_representation(&counter, &next_counter)?;
        lower_real(
            kernel,
            velocity.clone(),
            ThermostatUpdate {
                velocity,
                inverse_mass,
                alive,
                rigid,
                friction,
                thermal,
                step,
                counter,
                next_velocity,
                next_counter,
                kind: IntegerKind::U64,
                dimension: particles.component_axis().len(),
                random: self.random,
                domain: self.domain,
            },
        )
    }
}
/// One prepared thermostat. Its random counter is a declared owner, never hidden here.
#[derive(Clone)]
struct ThermostatUpdate {
    velocity: KernelPort,
    inverse_mass: KernelPort,
    alive: KernelPort,
    rigid: KernelPort,
    friction: KernelPort,
    thermal: KernelPort,
    step: KernelPort,
    counter: KernelPort,
    next_velocity: KernelPort,
    next_counter: KernelPort,
    kind: IntegerKind,
    dimension: usize,
    random: IndexedRng,
    domain: u64,
}
impl RealOperation for ThermostatUpdate {
    fn bind(&mut self, binding: &KernelBinding) -> Result<()> {
        self.kind = integer_kind(binding.argument(&self.counter)?)?;
        Ok(())
    }
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let velocity = inputs.read::<R>(&self.velocity)?;
        let inverse_mass = inputs.read::<R>(&self.inverse_mass)?;
        let alive = inputs.read::<bool>(&self.alive)?;
        let rigid = inputs.read::<bool>(&self.rigid)?;
        let friction = inputs.read::<R>(&self.friction)?.get(0)?;
        let thermal = inputs.read::<R>(&self.thermal)?.get(0)?;
        let step = inputs.read::<R>(&self.step)?.get(0)?;
        if friction < R::zero() || thermal < R::zero() || step <= R::zero() {
            return Err(domain_error(
                "Langevin friction/thermal energy must be nonnegative and time step positive",
            ));
        }
        let decay = (-friction * step).exp();
        decay.validate()?;
        let variance = (R::one() - decay * decay).max(R::zero());
        let counter = read_counter(inputs, &self.counter, self.kind)?;
        let next = counter
            .checked_add(1)
            .ok_or_else(|| domain_error("Langevin random counter exhausted"))?;
        let parameters = ThermalParameters {
            decay,
            variance,
            thermal,
            counter,
        };
        if let (Some(velocity), Some(inverse_mass), Some(alive), Some(rigid)) = (
            velocity.contiguous_values(),
            inverse_mass.contiguous_values(),
            alive.contiguous_values(),
            rigid.contiguous_values(),
        ) {
            self.thermalize::<R, _, _>(
                inputs,
                outputs,
                ThermalReads {
                    velocity,
                    inverse_mass,
                    alive,
                    rigid,
                },
                parameters,
            )?;
        } else {
            self.thermalize::<R, _, _>(
                inputs,
                outputs,
                ThermalReads {
                    velocity: &velocity,
                    inverse_mass: &inverse_mass,
                    alive: &alive,
                    rigid: &rigid,
                },
                parameters,
            )?;
        }
        write_counter(outputs, &self.next_counter, self.kind, next)
    }
}
impl ThermostatUpdate {
    /// One indexed random/arithmetic mapping for all supported input layouts.
    fn thermalize<R: Real, V: Values<R> + Sync, B: Values<bool> + Sync>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
        reads: ThermalReads<V, B>,
        parameters: ThermalParameters<R>,
    ) -> Result<()> {
        let ThermalReads {
            velocity,
            inverse_mass,
            alive,
            rigid,
        } = reads;
        let ThermalParameters {
            decay,
            variance,
            thermal,
            counter,
        } = parameters;
        let fill = |first_particle: usize, result: &mut [R]| -> Result<()> {
            for (offset, row) in result.chunks_exact_mut(self.dimension).enumerate() {
                let particle = first_particle + offset;
                let first = particle * self.dimension;
                if !alive.get(particle)? || rigid.get(particle)? {
                    for (component, out) in row.iter_mut().enumerate() {
                        *out = velocity.get(first + component)?;
                    }
                    continue;
                }
                let mass = inverse_mass.get(particle)?;
                if mass <= R::zero() {
                    return Err(domain_error(format!(
                        "Langevin particle at native ordinal {particle} (zero-based) requires positive inverse mass"
                    )));
                }
                // Every component has the same bath amplitude. Reusing this
                // identical rounded value changes neither arithmetic nor draws.
                let amplitude = (thermal * mass * variance).sqrt();
                amplitude.validate()?;
                for (component, out) in row.iter_mut().enumerate() {
                    let old = velocity.get(first + component)?;
                    *out = decay * old
                        + amplitude
                            * R::normal(
                                self.random,
                                counter,
                                self.domain,
                                particle as u64,
                                component as u64,
                            );
                }
            }
            Ok(())
        };
        outputs.write(&self.next_velocity, |result: &mut [R]| {
            #[cfg(feature = "cpu")]
            if result.len() / self.dimension >= 4096 {
                // Particle streams are independent indexed draws. Borrow the
                // existing admitted scope and retain global particle coordinates.
                // All outputs remain private until every chunk has succeeded.
                let failed = std::sync::Mutex::new(None::<(usize, staged_math::Error)>);
                inputs
                    .context()
                    .cpu_scope(|scope| {
                        let grain = (result.len() / self.dimension)
                            .div_ceil(scope.capacity())
                            .max(1024);
                        let fill = &fill;
                        for (chunk, rows) in result.chunks_mut(grain * self.dimension).enumerate() {
                            let failed = &failed;
                            scope.spawn(move || {
                                if let Err(error) = fill(chunk * grain, rows) {
                                    let mut first = failed
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    if first.as_ref().is_none_or(|(earlier, _)| chunk < *earlier) {
                                        *first = Some((chunk, error));
                                    }
                                }
                            });
                        }
                    })
                    .map_err(crate::native::execution_error)?;
                return match failed
                    .into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                {
                    Some((_, error)) => Err(error),
                    None => Ok(()),
                };
            }
            #[cfg(not(feature = "cpu"))]
            let _ = inputs;
            fill(0, result)
        })
    }
}

/// Borrowed role addressing, fixed independently of the selected real precision.
struct ThermalReads<V, B> {
    velocity: V,
    inverse_mass: V,
    alive: B,
    rigid: B,
}
/// Current bath parameters and the authoritative indexed random coordinate.
struct ThermalParameters<R> {
    decay: R,
    variance: R,
    thermal: R,
    counter: u64,
}
