//! A central, balanced force with an explicit geometric cutoff.
//! The same typed coefficient can run directly, in a host callback or
//! inside a resident device stage.

use crate::{
    Force, ForceSum, LinearSpring, PairForce, ParticleError,
    math::{
        CartesianSpace, Neighbor, PairMode,
        law::{CompiledLaw, Law, Term},
    },
};

/// For displacement d from the first point to the second, the second
/// receives coefficient(length(d)) times d. The first receives its negative.
/// The coefficient has units of force per length in the caller's convention.
#[derive(Clone, Copy)]
pub struct RadialInteraction<const D: usize, N> {
    pub(super) space: CartesianSpace<D>,
    pub(super) radius: f64,
    pub(super) coefficient: CompiledLaw<f64, N>,
}

impl<const D: usize, N: Term<f64, Value = f64>> RadialInteraction<D, N> {
    /// Declare an inclusive cutoff and a checked law over binary64 distance.
    /// The law must also be defined at zero if distinct points can coincide.
    pub fn new(
        space: CartesianSpace<D>,
        radius: f64,
        coefficient: CompiledLaw<f64, N>,
    ) -> Result<Self, ParticleError> {
        space.neighbors(&[], radius)?;
        Ok(Self {
            space,
            radius,
            coefficient,
        })
    }

    fn contribution(&self, hit: Neighbor<D>) -> Result<PairForce<D>, ParticleError> {
        let factor = self
            .coefficient
            .evaluate(hit.distance)
            .ok_or(ParticleError::Law("invalid radial coefficient"))?;
        Ok(PairForce::balanced(
            hit.displacement.map(|d| Force(factor * d)),
        ))
    }

    /// Accumulate this interaction once per unordered neighbor pair.
    pub fn apply(&self, sum: &mut ForceSum<'_, D>) -> Result<(), ParticleError> {
        sum.neighbors(&self.space, self.radius, PairMode::Unordered, |hit| {
            self.contribution(hit)
        })
    }
}

impl LinearSpring {
    /// Apply the zero-rest-length spring within a fixed inclusive radius.
    pub fn within<const D: usize>(
        self,
        space: CartesianSpace<D>,
        radius: f64,
    ) -> Result<RadialInteraction<D, f64>, ParticleError> {
        let coefficient = Law::<f64>::constant(-self.0)
            .finish()
            .expect("finite spring stiffness");
        RadialInteraction::new(space, radius, coefficient)
    }
}
