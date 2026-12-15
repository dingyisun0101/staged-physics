//! Kinetic energy and k_B T normalization with explicit participation semantics.
use crate::{
    native::{Real, RealOperation, domain_error, lower_real, require},
    state::{ParticleSelection, Particles},
};
use staged_math::{
    Result,
    execution::Update,
    kernel::{KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    scalar::Scalar,
};
/// The physical scalar computed from selected nonrigid particle velocities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KineticQuantity {
    /// Sum of m |v|^2 / 2 in particle/component order.
    Energy,
    /// 2 E / (selected particles * components), i.e. k_B T without COM subtraction.
    ThermalEnergy,
}
/// The same physical reduction can be bound as a read-only measurement. Its
/// private scalar result is created only when observed, not on every transition.
impl TryFrom<KineticObservable<'_>>
    for staged_math::execution::ObservationDefinition<staged_math::scalar::ScalarObservation>
{
    type Error = staged_math::Error;
    fn try_from(observable: KineticObservable<'_>) -> Result<Self> {
        let mut result = Scalar::declare()?;
        result.with_initializer(staged_math::real!(0))?;
        Self::declare(observable.write_result_to(&mut result)?, &result)
    }
}
/// A destination-free physical measurement description.
pub struct KineticObservable<'state> {
    particles: &'state Particles,
    selection: ParticleSelection,
    quantity: KineticQuantity,
}
impl<'state> KineticObservable<'state> {
    /// Declares the measurement. Empty selection has energy zero; temperature is undefined.
    pub fn declare(
        particles: &'state Particles,
        selection: ParticleSelection,
        quantity: KineticQuantity,
    ) -> Self {
        Self {
            particles,
            selection,
            quantity,
        }
    }
    /// Describes a scalar observation update, with no requirement to construct evolution.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn write_result_to(self, destination: &mut Scalar) -> Result<Update> {
        self.particles.validate_schema()?;
        let mut kernel = KernelUpdate::declare("particle kinetic observable")?;
        let velocity = kernel.read(self.particles.velocities());
        let inverse_mass = kernel.read(self.particles.inverse_masses());
        let alive = kernel.read(self.particles.alive());
        let rigid = kernel.read(self.particles.rigid());
        let result = kernel.write_result_to(destination);
        require(&mut kernel, &velocity, &[&inverse_mass, &result])?;
        lower_real(
            kernel,
            velocity.clone(),
            Kinetic {
                velocity,
                inverse_mass,
                alive,
                rigid,
                result,
                dimension: self.particles.component_axis().len(),
                selection: self.selection,
                quantity: self.quantity,
            },
        )
    }
}
/// Ordered native reduction. Rounding order is documented rather than implicitly parallelized.
#[derive(Clone)]
struct Kinetic {
    velocity: KernelPort,
    inverse_mass: KernelPort,
    alive: KernelPort,
    rigid: KernelPort,
    result: KernelPort,
    dimension: usize,
    selection: ParticleSelection,
    quantity: KineticQuantity,
}
impl RealOperation for Kinetic {
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let velocity = inputs.read::<R>(&self.velocity)?;
        let inverse_mass = inputs.read::<R>(&self.inverse_mass)?;
        let alive = inputs.read::<bool>(&self.alive)?;
        let rigid = inputs.read::<bool>(&self.rigid)?;
        let mut energy = R::zero();
        let mut selected = 0_usize;
        let two = R::one() + R::one();
        for particle in 0..inverse_mass.len() {
            if rigid.get(particle)?
                || (self.selection == ParticleSelection::Alive && !alive.get(particle)?)
            {
                continue;
            }
            let inverse = inverse_mass.get(particle)?;
            if inverse <= R::zero() {
                return Err(domain_error(
                    "kinetic observable requires strictly positive inverse mass for selected particles",
                ));
            }
            selected += 1;
            let mut squared = R::zero();
            for component in 0..self.dimension {
                let v = velocity.get(particle * self.dimension + component)?;
                squared = squared + v * v;
            }
            squared.validate()?;
            energy = energy + (R::one() / inverse) * squared / two;
            energy.validate()?;
        }
        let value = if self.quantity == KineticQuantity::Energy {
            energy
        } else {
            if selected == 0 {
                return Err(domain_error(
                    "kinetic temperature is undefined for an empty selection",
                ));
            }
            let degrees = selected
                .checked_mul(self.dimension)
                .ok_or_else(|| domain_error("kinetic degrees of freedom overflow"))?;
            let degrees = R::from_usize(degrees)
                .ok_or_else(|| domain_error("degrees of freedom cannot be represented"))?;
            two * energy / degrees
        };
        outputs.write(&self.result, |result: &mut [R]| {
            result[0] = value;
            Ok(())
        })
    }
}
