//! Signed radial laws, evaluated in the final bound precision.
use crate::native::{Real, RealOperation, domain_error, lower_real, require};
use staged_math::{
    Result,
    domain::Real as RealDomain,
    execution::Update,
    kernel::{KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    scalar::Scalar,
};

/// Hooke law: signed outward force is -stiffness * (distance - rest_length).
/// A negative stiffness is allowed, as in PiP; its physical meaning belongs to the model.
pub struct Spring {
    stiffness: Scalar,
    rest_length: Scalar,
}
impl Spring {
    /// Declares uninitialized law parameters with Real domains and unresolved precision.
    pub fn declare() -> Result<Self> {
        Ok(Self {
            stiffness: Scalar::declare()?.with_domain::<RealDomain>()?,
            rest_length: Scalar::declare()?.with_domain::<RealDomain>()?,
        })
    }
    /// Stiffness, in force/length units.
    pub fn stiffness(&self) -> &Scalar {
        &self.stiffness
    }
    /// Initializer and first-representation access to stiffness.
    pub fn stiffness_mut(&mut self) -> &mut Scalar {
        &mut self.stiffness
    }
    /// Nonnegative unstretched distance, in length units.
    pub fn rest_length(&self) -> &Scalar {
        &self.rest_length
    }
    /// Initializer and first-representation access to rest length.
    pub fn rest_length_mut(&mut self) -> &mut Scalar {
        &mut self.rest_length
    }
    /// Describes a signed radial force; complete it with an explicit destination.
    pub fn radial_force(&self, distance: &Scalar) -> RadialEvaluation {
        RadialEvaluation {
            distance: distance.clone(),
            coefficient: self.stiffness.clone(),
            parameter: self.rest_length.clone(),
            spring: true,
        }
    }
}
/// Signed power law: outward radial force is strength / distance.powf(exponent).
pub struct PowerLaw {
    strength: Scalar,
    exponent: Scalar,
}
impl PowerLaw {
    /// Declares Real parameters without choosing a representation or filling values.
    pub fn declare() -> Result<Self> {
        Ok(Self {
            strength: Scalar::declare()?.with_domain::<RealDomain>()?,
            exponent: Scalar::declare()?.with_domain::<RealDomain>()?,
        })
    }
    /// Signed strength; its units depend on the exponent and intended law.
    pub fn strength(&self) -> &Scalar {
        &self.strength
    }
    /// Initializer and first-representation access to strength.
    pub fn strength_mut(&mut self) -> &mut Scalar {
        &mut self.strength
    }
    /// Dimensionless exponent.
    pub fn exponent(&self) -> &Scalar {
        &self.exponent
    }
    /// Initializer and first-representation access to exponent.
    pub fn exponent_mut(&mut self) -> &mut Scalar {
        &mut self.exponent
    }
    /// Describes a force at a strictly positive separation.
    pub fn radial_force(&self, distance: &Scalar) -> RadialEvaluation {
        RadialEvaluation {
            distance: distance.clone(),
            coefficient: self.strength.clone(),
            parameter: self.exponent.clone(),
            spring: false,
        }
    }
}
/// An unevaluated radial force with no destination and no side effects.
#[must_use = "choose a result destination"]
pub struct RadialEvaluation {
    distance: Scalar,
    coefficient: Scalar,
    parameter: Scalar,
    spring: bool,
}
impl RadialEvaluation {
    /// Produces a retained update to an existing scalar. All law parameters are
    /// revalidated on execution, including after externally authored math updates.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn write_result_to(self, destination: &mut Scalar) -> Result<Update> {
        let mut kernel = KernelUpdate::declare(if self.spring {
            "Hooke radial force"
        } else {
            "power-law radial force"
        })?;
        let distance = kernel.read(&self.distance);
        let coefficient = kernel.read(&self.coefficient);
        let parameter = kernel.read(&self.parameter);
        let result = kernel.write_result_to(destination);
        require(&mut kernel, &distance, &[&coefficient, &parameter, &result])?;
        lower_real(
            kernel,
            distance.clone(),
            Evaluation {
                distance,
                coefficient,
                parameter,
                result,
                spring: self.spring,
            },
        )
    }
}
/// Private represented radial evaluation.
#[derive(Clone)]
struct Evaluation {
    distance: KernelPort,
    coefficient: KernelPort,
    parameter: KernelPort,
    result: KernelPort,
    spring: bool,
}
impl RealOperation for Evaluation {
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let distance = inputs.read::<R>(&self.distance)?.get(0)?;
        let coefficient = inputs.read::<R>(&self.coefficient)?.get(0)?;
        let parameter = inputs.read::<R>(&self.parameter)?.get(0)?;
        if distance < R::zero() || (self.spring && parameter < R::zero()) {
            return Err(domain_error(
                "distance and spring rest length must be nonnegative",
            ));
        }
        let force = if self.spring {
            -coefficient * (distance - parameter)
        } else {
            if distance <= R::zero() {
                return Err(domain_error(
                    "power-law force is singular at zero separation",
                ));
            }
            let denominator = distance.powf(parameter);
            denominator.validate()?;
            if denominator == R::zero() {
                return Err(domain_error("power-law denominator underflowed to zero"));
            }
            coefficient / denominator
        };
        outputs.write(&self.result, |result: &mut [R]| {
            result[0] = force;
            Ok(())
        })
    }
}
/// Shared Hooke-law vector scale, preserving the PiP recurrence and singularity exclusion.
#[cfg(feature = "particles")]
pub(crate) fn hooke_scale<R: Real>(squared_distance: R, stiffness: R, rest_length: R) -> Result<R> {
    squared_distance.validate()?;
    stiffness.validate()?;
    rest_length.validate()?;
    if rest_length < R::zero() {
        return Err(domain_error("spring rest length must be nonnegative"));
    }
    if squared_distance <= R::epsilon() {
        return Ok(R::zero());
    }
    let distance = squared_distance.sqrt();
    let scale = -stiffness * (distance - rest_length) / distance;
    scale.validate()?;
    Ok(scale)
}
