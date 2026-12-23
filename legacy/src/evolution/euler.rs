//! Euler variants share one represented implementation and preserve frozen particles.
use crate::{
    native::{Real, RealOperation, Values, domain_error, lower_real, require, same_axes},
    state::Particles,
};
use staged_math::{
    Result,
    execution::Update,
    kernel::{KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    scalar::Scalar,
};
/// Explicitly selected first-order time-discretization convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EulerScheme {
    /// Position uses the old velocity: r' = r + v dt; v' = v + a dt.
    Explicit,
    /// Position uses the new velocity: v' = v + a dt; r' = r + v' dt.
    SemiImplicit,
}
/// An integration method with no authoritative mutable numerical state.
pub struct Euler {
    scheme: EulerScheme,
}
impl Euler {
    /// Declares the intended scientific integration rule; no execution occurs.
    pub fn declare(scheme: EulerScheme) -> Self {
        Self { scheme }
    }
    /// Describes a coupled position/velocity update. Dead or rigid particles are
    /// unchanged. Acceleration is read without being cleared. Time is advanced separately.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn advance(&self, particles: &mut Particles, time_step: &Scalar) -> Result<Update> {
        particles.validate_schema()?;
        same_axes(particles.positions().axes(), particles.velocities().axes())?;
        same_axes(
            particles.positions().axes(),
            particles.accelerations().axes(),
        )?;
        let mut kernel = KernelUpdate::declare("Euler particle advance")?;
        let position = kernel.read(particles.positions());
        let velocity = kernel.read(particles.velocities());
        let acceleration = kernel.read(particles.accelerations());
        let step = kernel.read(time_step);
        let alive = kernel.read(particles.alive());
        let rigid = kernel.read(particles.rigid());
        let next_position = kernel.write_result_to(particles.positions_mut());
        let next_velocity = kernel.write_result_to(particles.velocities_mut());
        require(
            &mut kernel,
            &position,
            &[
                &velocity,
                &acceleration,
                &step,
                &next_position,
                &next_velocity,
            ],
        )?;
        lower_real(
            kernel,
            position.clone(),
            EulerUpdate {
                position,
                velocity,
                acceleration,
                step,
                alive,
                rigid,
                next_position,
                next_velocity,
                dimension: particles.component_axis().len(),
                scheme: self.scheme,
            },
        )
    }
}
/// Per-operation port capabilities; no argument ordinals leak into the public API.
#[derive(Clone)]
struct EulerUpdate {
    position: KernelPort,
    velocity: KernelPort,
    acceleration: KernelPort,
    step: KernelPort,
    alive: KernelPort,
    rigid: KernelPort,
    next_position: KernelPort,
    next_velocity: KernelPort,
    dimension: usize,
    scheme: EulerScheme,
}
impl RealOperation for EulerUpdate {
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let position = inputs.read::<R>(&self.position)?;
        let velocity = inputs.read::<R>(&self.velocity)?;
        let acceleration = inputs.read::<R>(&self.acceleration)?;
        let alive = inputs.read::<bool>(&self.alive)?;
        let rigid = inputs.read::<bool>(&self.rigid)?;
        let step = inputs.read::<R>(&self.step)?.get(0)?;
        if step <= R::zero() {
            return Err(domain_error("Euler time step must be strictly positive"));
        }
        if let (Some(position), Some(velocity), Some(acceleration), Some(alive), Some(rigid)) = (
            position.contiguous_values(),
            velocity.contiguous_values(),
            acceleration.contiguous_values(),
            alive.contiguous_values(),
            rigid.contiguous_values(),
        ) {
            self.advance_values::<R, _, _>(
                outputs,
                step,
                EulerReads {
                    position,
                    velocity,
                    acceleration,
                    alive,
                    rigid,
                },
            )
        } else {
            self.advance_values::<R, _, _>(
                outputs,
                step,
                EulerReads {
                    position: &position,
                    velocity: &velocity,
                    acceleration: &acceleration,
                    alive: &alive,
                    rigid: &rigid,
                },
            )
        }
    }
}
impl EulerUpdate {
    /// One physical update shared by contiguous slices and checked logical views.
    fn advance_values<R: Real, V: Values<R>, B: Values<bool>>(
        &self,
        outputs: &mut KernelOutputs<'_>,
        step: R,
        reads: EulerReads<V, B>,
    ) -> Result<()> {
        let EulerReads {
            position,
            velocity,
            acceleration,
            alive,
            rigid,
        } = reads;
        outputs.write(&self.next_position, |result: &mut [R]| {
            for (ordinal, result) in result.iter_mut().enumerate() {
                let particle = ordinal / self.dimension;
                let old = position.get(ordinal)?;
                *result = if !alive.get(particle)? || rigid.get(particle)? {
                    old
                } else {
                    let mut value = velocity.get(ordinal)?;
                    if self.scheme == EulerScheme::SemiImplicit {
                        value = value + acceleration.get(ordinal)? * step;
                        value.validate()?;
                    }
                    old + value * step
                };
            }
            Ok(())
        })?;
        outputs.write(&self.next_velocity, |result: &mut [R]| {
            for (ordinal, result) in result.iter_mut().enumerate() {
                let particle = ordinal / self.dimension;
                *result = if !alive.get(particle)? || rigid.get(particle)? {
                    velocity.get(ordinal)?
                } else {
                    velocity.get(ordinal)? + acceleration.get(ordinal)? * step
                };
            }
            Ok(())
        })
    }
}

/// Same physical fields with statically selected addressing.
struct EulerReads<V, B> {
    position: V,
    velocity: V,
    acceleration: V,
    alive: B,
    rigid: B,
}
