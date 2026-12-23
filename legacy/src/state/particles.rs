//! Canonical particle roles, without attribute strings or duplicate mass storage.
use staged_math::{
    Result,
    domain::{Axis, Boolean, Real},
    tensor::{Tensor, Vector},
};
/// Physical participation rules. Rigid particles never receive dynamical updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleSelection {
    /// Include all particles, while preserving the operation's rigid-state constraint.
    All,
    /// Include only particles whose alive flag is true.
    Alive,
}
/// Fixed particle/component axes and independent mathematical state identities.
/// Inverse mass is authoritative: zero represents an inertial constraint for forces;
/// kinetic and thermostat operations require positive inverse mass for selected particles.
pub struct Particles {
    particle_axis: Axis,
    component_axis: Axis,
    positions: Tensor,
    velocities: Tensor,
    accelerations: Tensor,
    inverse_masses: Vector,
    alive: Tensor,
    rigid: Tensor,
}
/// Generates a read accessor and a deliberate declaration-editing accessor per role.
macro_rules! role {
    ($read:ident,$edit:ident,$kind:ty,$doc:literal) => {
        #[doc=$doc] pub fn $read(&self) -> &$kind { &self.$read }
        #[doc=concat!("Initialization, first representation selection or explicit mathematical edits for ",$doc," Physical operations revalidate admissibility.")]
        pub fn $edit(&mut self) -> &mut $kind { &mut self.$read }
    };
}
impl Particles {
    /// Declares [particle, component] coordinates. No numbers are filled now.
    pub fn declare(particles: Axis, components: Axis) -> Result<Self> {
        if components.is_empty() {
            return Err(crate::native::domain_error(
                "particle component axis must be nonempty",
            ));
        }
        let axes = [particles.clone(), components.clone()];
        Ok(Self {
            particle_axis: particles.clone(),
            component_axis: components,
            positions: Tensor::declare(axes.clone())?.with_domain::<Real>()?,
            velocities: Tensor::declare(axes.clone())?.with_domain::<Real>()?,
            accelerations: Tensor::declare(axes)?.with_domain::<Real>()?,
            inverse_masses: Vector::declare(particles.clone())?.with_domain::<Real>()?,
            alive: Tensor::declare([particles.clone()])?.with_domain::<Boolean>()?,
            rigid: Tensor::declare([particles])?.with_domain::<Boolean>()?,
        })
    }
    /// Applies one explicit real precision requirement to this particle object's
    /// position, velocity, acceleration and inverse-mass roles. Flags stay Boolean.
    pub fn with_representation<R: staged_math::scalar::Representation<Domain = Real>>(
        mut self,
    ) -> Result<Self> {
        self.positions = self.positions.with_representation::<R>()?;
        self.velocities = self.velocities.with_representation::<R>()?;
        self.accelerations = self.accelerations.with_representation::<R>()?;
        self.inverse_masses = self.inverse_masses.with_representation::<R>()?;
        Ok(self)
    }
    role!(
        positions,
        positions_mut,
        Tensor,
        "positions in the model's length unit."
    );
    role!(
        velocities,
        velocities_mut,
        Tensor,
        "velocities in length/time units."
    );
    role!(
        accelerations,
        accelerations_mut,
        Tensor,
        "accelerations in length/time squared units."
    );
    role!(
        inverse_masses,
        inverse_masses_mut,
        Vector,
        "inverse masses in reciprocal mass units."
    );
    role!(
        alive,
        alive_mut,
        Tensor,
        "Boolean alive flags on the particle axis."
    );
    role!(
        rigid,
        rigid_mut,
        Tensor,
        "Boolean rigid flags on the particle axis."
    );
    /// Fixed particle axis, with its original mathematical labels.
    pub fn particle_axis(&self) -> &Axis {
        &self.particle_axis
    }
    /// Fixed physical component axis, with its original mathematical labels.
    pub fn component_axis(&self) -> &Axis {
        &self.component_axis
    }
    /// Rejects raw mathematical edits that changed a physical role's declared axes.
    pub(crate) fn validate_schema(&self) -> Result<()> {
        let expected = [self.particle_axis.clone(), self.component_axis.clone()];
        crate::native::same_axes(&expected, self.positions.axes())?;
        let axes = self.positions.axes();
        if axes.len() != 2 || axes[1].is_empty() {
            return Err(crate::native::domain_error(
                "particle positions require nonempty component axis and [particle, component] order",
            ));
        }
        for other in [self.velocities.axes(), self.accelerations.axes()] {
            crate::native::same_axes(axes, other)?;
        }
        for other in [
            self.inverse_masses.axes(),
            self.alive.axes(),
            self.rigid.axes(),
        ] {
            crate::native::same_axes(&axes[..1], other)?;
        }
        Ok(())
    }
}
