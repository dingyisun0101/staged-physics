//! Ordered, instantaneous force contributions for a single particle state.

use crate::{
    Connection, Force, LinearSpring, OrderedConnections, ParticleError, Particles,
    math::{CartesianSpace, Neighbor, Pair, PairMode, PairWorkspace},
    particles::buffer,
};

/// Forces on a pair in canonical or directed endpoint order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairForce<const D: usize> {
    /// Force on the first endpoint.
    pub first: [Force; D],
    /// Force on the second endpoint.
    pub second: [Force; D],
}

impl<const D: usize> PairForce<D> {
    /// Both endpoints receive zero force.
    pub const NONE: Self = Self {
        first: [Force(0.0); D],
        second: [Force(0.0); D],
    };

    /// Specify the force on the second endpoint and give its negative to the first.
    pub fn balanced(second: [Force; D]) -> Self {
        Self {
            first: second.map(|Force(f)| Force(-f)),
            second,
        }
    }
}

impl LinearSpring {
    /// Zero-rest-length spring for a displacement from first to second.
    pub fn pair_force<const D: usize>(self, displacement: [f64; D]) -> PairForce<D> {
        PairForce::balanced(displacement.map(|dx| Force(self.force(dx))))
    }
}

/// Reusable native storage for one force per logical particle.
pub struct ParticleForces<const D: usize> {
    totals: Vec<[Force; D]>,
}

impl<const D: usize> ParticleForces<D> {
    /// Bytes for a force total per particle, excluding optional law scratch.
    pub fn storage_bytes(particles: usize) -> Result<usize, ParticleError> {
        if D == 0 {
            return Err(ParticleError::Shape);
        }
        std::alloc::Layout::array::<[Force; D]>(particles)
            .map(|layout| layout.size())
            .map_err(|_| ParticleError::AllocationFailed)
    }

    /// Allocate for a fixed particle count. Search and link order are optional
    /// and remain independent of the force accumulator.
    pub fn new(particles: usize) -> Result<Self, ParticleError> {
        Ok(Self {
            totals: buffer(particles, Force(0.0))?,
        })
    }

    /// Evaluate at a single instant, starting from zero even after a failure.
    /// The same law can be supplied to [crate::ParticleRk4::advance].
    pub fn evaluate(
        &mut self,
        particles: Particles<'_, D>,
        time: f64,
        law: impl FnOnce(&mut ForceSum<'_, D>) -> Result<(), ParticleError>,
    ) -> Result<&[[Force; D]], ParticleError> {
        if self.totals.len() != particles.masses().len() {
            return Err(ParticleError::Shape);
        }
        if !time.is_finite() {
            return Err(ParticleError::Time);
        }
        self.totals.fill([Force(0.0); D]);
        law(&mut ForceSum {
            particles,
            time,
            totals: &mut self.totals,
        })?;
        Ok(&self.totals)
    }
}

/// Add forces in the law's arithmetic order. Every contribution reads the
/// same immutable state. Propagate errors to discard a partial sum.
pub struct ForceSum<'a, const D: usize> {
    particles: Particles<'a, D>,
    time: f64,
    pub(super) totals: &'a mut [[Force; D]],
}

impl<'a, const D: usize> ForceSum<'a, D> {
    /// Stage positions, velocities and masses in logical order.
    pub fn particles(&self) -> Particles<'a, D> {
        self.particles
    }

    /// Time of this force evaluation.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Add one body force, such as drag or an imposed external field.
    pub fn add(&mut self, particle: usize, contribution: [Force; D]) -> Result<(), ParticleError> {
        let total = self.totals.get_mut(particle).ok_or(ParticleError::Shape)?;
        Self::add_row(particle, total, contribution)
    }

    pub(super) fn add_row(
        particle: usize,
        total: &mut [Force; D],
        contribution: [Force; D],
    ) -> Result<(), ParticleError> {
        for (Force(sum), Force(f)) in total.iter_mut().zip(contribution) {
            *sum += f;
            if !sum.is_finite() {
                return Err(ParticleError::Force(particle));
            }
        }
        Ok(())
    }

    fn add_pair(&mut self, pair: Pair, force: PairForce<D>) -> Result<(), ParticleError> {
        let [a, b] = pair.endpoints();
        self.add(a, force.first)?;
        self.add(b, force.second)
    }

    /// Apply a geometric law by direct search at this stage's positions.
    pub fn neighbors(
        &mut self,
        space: &CartesianSpace<D>,
        radius: f64,
        mode: PairMode,
        law: impl Fn(Neighbor<D>) -> Result<PairForce<D>, ParticleError>,
    ) -> Result<(), ParticleError> {
        let view = space.neighbors(self.particles.positions(), radius)?;
        self.geometric(view.pairs(mode), law)
    }

    /// Rebuild the supplied index at this stage. The order and membership
    /// match [Self::neighbors], including across periodic boundaries.
    pub fn indexed_neighbors(
        &mut self,
        space: &CartesianSpace<D>,
        radius: f64,
        mode: PairMode,
        index: &mut PairWorkspace,
        law: impl Fn(Neighbor<D>) -> Result<PairForce<D>, ParticleError>,
    ) -> Result<(), ParticleError> {
        let view = space.neighbors(self.particles.positions(), radius)?;
        self.geometric(view.indexed_pairs(mode, index)?, law)
    }

    fn geometric(
        &mut self,
        pairs: impl Iterator<Item = Neighbor<D>>,
        law: impl Fn(Neighbor<D>) -> Result<PairForce<D>, ParticleError>,
    ) -> Result<(), ParticleError> {
        for hit in pairs {
            self.add_pair(hit.pair, law(hit)?)?;
        }
        Ok(())
    }

    /// Apply a law to every active lifetime using its own image, regardless
    /// of search range. Supply the same ordered view throughout a trial.
    pub fn connections(
        &mut self,
        space: &CartesianSpace<D>,
        active: OrderedConnections<'_, D>,
        law: impl Fn(&Connection<D>, [f64; D]) -> Result<PairForce<D>, ParticleError>,
    ) -> Result<(), ParticleError> {
        for link in active.iter() {
            let displacement = link.displacement(space, self.particles.positions())?;
            self.add_pair(link.pair(), law(link, displacement)?)?;
        }
        Ok(())
    }
}
