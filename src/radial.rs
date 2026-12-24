//! A central, balanced force with an explicit geometric cutoff.
//! The same typed coefficient can run directly, in a host callback or
//! inside a resident device stage.

use crate::{
    Force, ForceSum, LinearSpring, PairForce, ParticleError,
    math::{
        CartesianSpace, Neighbor, PairMode, PairWorkspace,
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

    // A first-axis index cannot discard any pairs at or above
    // half the first period. Open space has no declared extent.
    #[cfg(feature = "particles")]
    pub(super) fn index_on_host(&self, n: usize) -> bool {
        n > 2
            && self
                .space
                .periods()
                .is_some_and(|p| self.radius < p[0] - self.radius)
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

    #[cfg(feature = "particles")]
    pub(super) fn apply_host(
        &self,
        sum: &mut ForceSum<'_, D>,
        index: Option<&mut PairWorkspace>,
        partitions: &crate::compute::Partitions,
    ) -> Result<(), ParticleError> {
        if !partitions.is_parallel() {
            return match index {
                Some(index) => self.apply_indexed(sum, index),
                None => self.apply(sum),
            };
        }
        // Each row sees lower partners and then higher partners in the same
        // order as a serial scatter. Only this row's owner writes its total.
        let state = sum.particles();
        let view = self.space.neighbors(state.positions(), self.radius)?;
        let sites = std::num::NonZeroUsize::new(8).unwrap();
        partitions.try_for_each(sum.totals, sites, |start, rows| {
            for (offset, total) in rows.iter_mut().enumerate() {
                let i = start + offset;
                for hit in view.incident(i).ok_or(ParticleError::Shape)? {
                    let force = self.contribution(hit)?;
                    let part = if hit.pair.endpoints()[0] == i {
                        force.first
                    } else {
                        force.second
                    };
                    ForceSum::add_row(i, total, part)?;
                }
            }
            Ok(())
        })
    }

    /// Accumulate this interaction once per unordered neighbor pair.
    pub fn apply(&self, sum: &mut ForceSum<'_, D>) -> Result<(), ParticleError> {
        sum.neighbors(&self.space, self.radius, PairMode::Unordered, |hit| {
            self.contribution(hit)
        })
    }
    /// Rebuild a reusable first-axis index from the current positions.
    /// Uses exactly the same pair and addition order as [Self::apply].
    pub fn apply_indexed(
        &self,
        sum: &mut ForceSum<'_, D>,
        index: &mut PairWorkspace,
    ) -> Result<(), ParticleError> {
        sum.indexed_neighbors(
            &self.space,
            self.radius,
            PairMode::Unordered,
            index,
            |hit| self.contribution(hit),
        )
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
