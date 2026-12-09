//! Acceleration bookkeeping and resistance remain explicit physical operations.
use crate::{
    native::{Real, RealOperation, Values, domain_error, lower_real, require},
    state::Particles,
};
use staged_math::{
    Result,
    execution::Update,
    kernel::{KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    scalar::Scalar,
};
/// Describes one acceleration reset. Call once before composing force contributions.
///
/// Returns a deferred effect. Numerical state changes only when the composed run executes.
pub fn clear_acceleration(particles: &mut Particles) -> Result<Update> {
    particles.validate_schema()?;
    let mut kernel = KernelUpdate::declare("clear particle acceleration")?;
    let result = kernel.write_result_to(particles.accelerations_mut());
    lower_real(kernel, result.clone(), Clear { result })
}
/// Compiled reset; private output slices start at canonical zero by contract.
#[derive(Clone)]
struct Clear {
    result: KernelPort,
}
impl RealOperation for Clear {
    fn apply<R: Real>(
        &self,
        _inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        outputs.write(&self.result, |_: &mut [R]| Ok(()))
    }
}
/// Accumulates -resistance * old_velocity * inverse_mass, then scales old velocity
/// by damping. These are separate effects from integration, so subsequent spring
/// impulses are not accidentally damped. Matches OmniFluid's archived discrete law.
///
/// Returns a deferred effect. Numerical state changes only when the composed run executes.
pub fn linear_drag(
    particles: &mut Particles,
    resistance: &Scalar,
    damping: &Scalar,
) -> Result<Update> {
    particles.validate_schema()?;
    let mut kernel = KernelUpdate::declare("old-velocity resistance and damping")?;
    let velocity = kernel.read(particles.velocities());
    let acceleration = kernel.read(particles.accelerations());
    let inverse_mass = kernel.read(particles.inverse_masses());
    let alive = kernel.read(particles.alive());
    let rigid = kernel.read(particles.rigid());
    let resistance = kernel.read(resistance);
    let damping = kernel.read(damping);
    let next_velocity = kernel.write_result_to(particles.velocities_mut());
    let next_acceleration = kernel.write_result_to(particles.accelerations_mut());
    require(
        &mut kernel,
        &velocity,
        &[
            &acceleration,
            &inverse_mass,
            &resistance,
            &damping,
            &next_velocity,
            &next_acceleration,
        ],
    )?;
    lower_real(
        kernel,
        velocity.clone(),
        Drag {
            velocity,
            acceleration,
            inverse_mass,
            alive,
            rigid,
            resistance,
            damping,
            next_velocity,
            next_acceleration,
            dimension: particles.component_axis().len(),
        },
    )
}
/// Compiled resistance with same-start reads for both coupled destinations.
#[derive(Clone)]
struct Drag {
    velocity: KernelPort,
    acceleration: KernelPort,
    inverse_mass: KernelPort,
    alive: KernelPort,
    rigid: KernelPort,
    resistance: KernelPort,
    damping: KernelPort,
    next_velocity: KernelPort,
    next_acceleration: KernelPort,
    dimension: usize,
}
impl RealOperation for Drag {
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let velocity = inputs.read::<R>(&self.velocity)?;
        let acceleration = inputs.read::<R>(&self.acceleration)?;
        let inverse_mass = inputs.read::<R>(&self.inverse_mass)?;
        let alive = inputs.read::<bool>(&self.alive)?;
        let rigid = inputs.read::<bool>(&self.rigid)?;
        let resistance = inputs.read::<R>(&self.resistance)?.get(0)?;
        let damping = inputs.read::<R>(&self.damping)?.get(0)?;
        if resistance < R::zero() || damping < R::zero() {
            return Err(domain_error(
                "resistance and velocity damping must be nonnegative",
            ));
        }
        if let (Some(velocity), Some(acceleration), Some(inverse_mass), Some(alive), Some(rigid)) = (
            velocity.contiguous_values(),
            acceleration.contiguous_values(),
            inverse_mass.contiguous_values(),
            alive.contiguous_values(),
            rigid.contiguous_values(),
        ) {
            self.accumulate::<R, _, _>(
                outputs,
                DragReads {
                    velocity,
                    acceleration,
                    inverse_mass,
                    alive,
                    rigid,
                },
                resistance,
                damping,
            )
        } else {
            self.accumulate::<R, _, _>(
                outputs,
                DragReads {
                    velocity: &velocity,
                    acceleration: &acceleration,
                    inverse_mass: &inverse_mass,
                    alive: &alive,
                    rigid: &rigid,
                },
                resistance,
                damping,
            )
        }
    }
}
impl Drag {
    /// Coupled same-start arithmetic, shared by dense slices and logical views.
    fn accumulate<R: Real, V: Values<R>, B: Values<bool>>(
        &self,
        outputs: &mut KernelOutputs<'_>,
        reads: DragReads<V, B>,
        resistance: R,
        damping: R,
    ) -> Result<()> {
        let DragReads {
            velocity,
            acceleration,
            inverse_mass,
            alive,
            rigid,
        } = reads;
        for particle in 0..inverse_mass.logical_len() {
            let mass = inverse_mass.get(particle)?;
            if mass < R::zero() {
                return Err(domain_error("inverse mass must be nonnegative"));
            }
        }
        outputs.write(&self.next_acceleration, |result: &mut [R]| {
            for (i, out) in result.iter_mut().enumerate() {
                let p = i / self.dimension;
                *out = if alive.get(p)? && !rigid.get(p)? {
                    acceleration.get(i)? - resistance * velocity.get(i)? * inverse_mass.get(p)?
                } else {
                    acceleration.get(i)?
                };
            }
            Ok(())
        })?;
        outputs.write(&self.next_velocity, |result: &mut [R]| {
            for (i, out) in result.iter_mut().enumerate() {
                let p = i / self.dimension;
                *out = if alive.get(p)? && !rigid.get(p)? {
                    damping * velocity.get(i)?
                } else {
                    velocity.get(i)?
                };
            }
            Ok(())
        })
    }
}

/// Private addressing specialization, with no copied numerical authority.
struct DragReads<V, B> {
    velocity: V,
    acceleration: V,
    inverse_mass: V,
    alive: B,
    rigid: B,
}
