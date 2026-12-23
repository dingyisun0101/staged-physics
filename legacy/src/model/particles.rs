//! A small explicit particle composition; applications may assemble different orders.
use crate::{
    evolution::{Euler, EulerScheme, advance_clock},
    interaction::{BoxBoundary, SpringNetwork, clear_acceleration},
    state::{Clock, ParticleSelection, Particles},
};
use staged_math::{Result, execution::UpdatePlan, scalar::Scalar};
/// Spring dynamics with explicit clear -> force -> integration -> boundary -> clock order.
/// Thermostats and project remodeling policies are composed separately when needed.
pub struct ParticleDynamics {
    scheme: EulerScheme,
}
impl ParticleDynamics {
    /// Declares the intended integrator without owning a runtime or worker pool.
    pub fn declare(scheme: EulerScheme) -> Self {
        Self { scheme }
    }
    /// Composes lower-layer public operations, returning an ordinary math plan.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn transition(
        &self,
        particles: &mut Particles,
        springs: &SpringNetwork,
        boundary: Option<&BoxBoundary>,
        clock: &mut Clock,
        time_step: &Scalar,
    ) -> Result<UpdatePlan> {
        let mut updates = vec![
            clear_acceleration(particles)?,
            springs.accumulate_acceleration(particles, ParticleSelection::Alive)?,
            Euler::declare(self.scheme).advance(particles, time_step)?,
        ];
        if let Some(boundary) = boundary {
            updates.push(boundary.enforce(particles)?);
        }
        updates.push(advance_clock(clock, time_step)?);
        Ok(UpdatePlan::ordered(updates))
    }
}
