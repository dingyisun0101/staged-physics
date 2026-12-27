//! Width-generic mechanics on vectors and particle-by-component matrices.
//! Coordinates are unwrapped. Only a periodic pair query uses nearest images.
use crate::{
    BathStep, InvalidForcing, LinearSpring, Mass, ParticleError, RadialTotals, Stiffness, TimeStep,
    math::{
        Axis, Coordinate, CoordinateSpace, PairBuffer, PairMode, SolveError,
        random::{Draws, RandomReal},
        values::{Matrix, Vector},
    },
};
use num_traits::{Float, NumAssign};

/// Force divided by separation, multiplying the displacement towards the second body.
#[derive(Clone, Copy, Debug)]
pub struct ForcePerLength<R>(pub R);
/// Signed radial force. Positive values point away from the other body.
#[derive(Clone, Copy, Debug)]
pub struct OutwardForce<R>(pub R);
impl<R: Float> ForcePerLength<R> {
    /// Restore an outward force from the coefficient at a positive separation.
    pub fn at(self, distance: R) -> Result<OutwardForce<R>, ParticleError> {
        let value = self.0 * distance;
        if !value.is_finite() || distance <= R::zero() {
            return Err(ParticleError::Law("invalid distance or coefficient"));
        }
        Ok(OutwardForce(value))
    }
}
/// Pair energy and signed outward force at one separation.
#[derive(Clone, Copy, Debug)]
pub struct PairValue<R> {
    /// Interaction potential at this distance.
    pub potential: R,
    /// Negative radial derivative of the potential.
    pub force: OutwardForce<R>,
}
impl<R: Float> PairValue<R> {
    /// Subtract the tangent at the cutoff so the potential and force vanish there.
    pub fn force_shifted(self, distance: R, cutoff: R, edge: Self) -> Self {
        Self {
            potential: self.potential - edge.potential + (distance - cutoff) * edge.force.0,
            force: OutwardForce(self.force.0 - edge.force.0),
        }
    }
}

/// A vector position and velocity in the same Cartesian basis.
#[derive(Debug, Clone)]
pub struct Motion<R> {
    /// Position relative to the chosen origin.
    pub position: Vector<R>,
    /// Time derivative of position.
    pub velocity: Vector<R>,
}
fn update<R: Float + NumAssign>(
    target: &mut Vector<R>,
    rate: &Vector<R>,
    TimeStep(h): TimeStep<R>,
) -> Result<(), SolveError> {
    if target.axis() != rate.axis() || !h.is_finite() {
        return Err(SolveError("incompatible component axes or duration"));
    }
    if target
        .iter()
        .zip(rate)
        .any(|(&x, &v)| !(x + h * v).is_finite())
    {
        return Err(SolveError("nonfinite motion"));
    }
    for (x, &v) in target.iter_mut().zip(rate) {
        *x += h * v
    }
    Ok(())
}
impl<R: Float + NumAssign> Motion<R> {
    /// Increment velocity, keeping positions fixed.
    pub fn kick(&mut self, acceleration: Vector<R>, dt: TimeStep<R>) -> Result<(), SolveError> {
        if self.position.axis() != self.velocity.axis() {
            return Err(SolveError("incompatible phase coordinates"));
        }
        update(&mut self.velocity, &acceleration, dt)
    }
    /// Translate without wrapping.
    pub fn drift(&mut self, dt: TimeStep<R>) -> Result<(), SolveError> {
        update(&mut self.position, &self.velocity, dt)
    }
}

/// A linear spring and the mass accelerated by it.
#[derive(Clone, Copy, Debug)]
pub struct SpringMass<R> {
    mass: Mass<R>,
    spring: LinearSpring<R>,
}
impl<R: Float> SpringMass<R> {
    /// Require positive mass and nonnegative stiffness in consistent units.
    pub fn new(mass: Mass<R>, stiffness: Stiffness<R>) -> Result<Self, SolveError> {
        if !mass.0.is_finite() || mass.0 <= R::zero() {
            return Err(SolveError("invalid mass"));
        }
        Ok(Self {
            mass,
            spring: LinearSpring::new(stiffness.0).map_err(|_| SolveError("invalid stiffness"))?,
        })
    }
    /// Signed acceleration relative to equilibrium.
    pub fn acceleration(&self, extension: R) -> R {
        self.spring.force(extension) / self.mass.0
    }
}
impl<R: Float + RandomReal> BathStep<R> {
    /// Compute a velocity proposal with deterministic item addresses.
    /// Publish a complete record with Compute's native state transition.
    pub fn propose(
        self,
        old: &Vector<R>,
        next: &mut Vector<R>,
        draws: Draws,
    ) -> Result<(), InvalidForcing> {
        if old.axis() != next.axis() {
            return Err(InvalidForcing("unrelated ensemble axes"));
        }
        for (i, (&v, w)) in old.iter().zip(next).enumerate() {
            *w = self.apply(v, R::normal(draws.event(i, 0)))?;
        }
        Ok(())
    }
    /// Transition by value for an isolated velocity ensemble.
    pub fn velocities(self, old: &Vector<R>, draws: Draws) -> Result<Vector<R>, InvalidForcing> {
        let mut proposal = old.clone();
        self.propose(old, &mut proposal, draws)?;
        Ok(proposal)
    }
}

/// A periodic cell with fixed particle and component identities and reusable
/// neighborhood storage. An evaluation may use a different cutoff each time.
pub struct PeriodicCell<const D: usize, R> {
    space: CoordinateSpace<D, R>,
    particles: Axis,
    coordinates: Axis,
    search: PairBuffer<R>,
}
impl<const D: usize, R: Coordinate + Default + NumAssign> PeriodicCell<D, R> {
    /// An orthogonal cell with one period per component.
    pub fn new(particles: &Axis, lengths: &Vector<R>) -> Result<Self, ParticleError> {
        if D == 0 || particles == lengths.axis() || lengths.len() != D {
            return Err(ParticleError::Shape);
        }
        let periods = std::array::from_fn(|j| lengths[j]);
        let space = CoordinateSpace::periodic(periods)
            .map_err(|_| ParticleError::Law("invalid periods"))?;
        Ok(Self {
            space,
            particles: particles.clone(),
            coordinates: lengths.axis().clone(),
            search: PairBuffer::new(particles.length())?,
        })
    }
    fn validate(&self, m: &Matrix<R>) -> Result<(), ParticleError> {
        if m.rows() != &self.particles || m.columns() != &self.coordinates {
            return Err(ParticleError::Shape);
        }
        Ok(())
    }
    /// Sum one balanced contribution per unordered pair. Discard the force
    /// proposal after error. A positive force is repulsive.
    pub fn evaluate(
        &mut self,
        position: &Matrix<R>,
        cutoff: R,
        force: &mut Matrix<R>,
        mut law: impl FnMut(R) -> PairValue<R>,
    ) -> Result<RadialTotals<R>, ParticleError> {
        self.validate(position)?;
        self.validate(force)?;
        crate::radial_sum(
            &self.space,
            position.components().as_chunks::<D>().0,
            cutoff,
            &mut self.search,
            force.components_mut().as_chunks_mut::<D>().0,
            |r| {
                let value = law(r);
                Ok((value.potential, value.force.0))
            },
        )
    }
    /// Visit nearest-image distances for each unordered pair in range.
    pub fn distances(
        &mut self,
        position: &Matrix<R>,
        radius: R,
        mut visit: impl FnMut(R),
    ) -> Result<(), ParticleError> {
        self.validate(position)?;
        for hit in self
            .space
            .neighbors(position.components().as_chunks::<D>().0, radius)?
            .indexed_pairs(PairMode::Unordered, &mut self.search)?
        {
            visit(hit.distance)
        }
        Ok(())
    }
    /// Apply a full force field to identical particles at fixed positions.
    pub fn kick(
        &self,
        velocities: &mut Matrix<R>,
        forces: &Matrix<R>,
        Mass(mass): Mass<R>,
        TimeStep(dt): TimeStep<R>,
    ) -> Result<(), ParticleError> {
        self.validate(velocities)?;
        self.validate(forces)?;
        if !mass.is_finite() || mass <= R::zero() {
            return Err(ParticleError::Mass(0));
        }
        crate::splitting::kick(
            velocities.components_mut().as_chunks_mut::<D>().0,
            forces.components().as_chunks::<D>().0,
            dt / mass,
        )
        .map_err(|_| ParticleError::Law("invalid kick"))
    }
    /// Free motion leaves the coordinates unwrapped for transport measurements.
    pub fn drift(
        &self,
        position: &mut Matrix<R>,
        velocity: &Matrix<R>,
        TimeStep(dt): TimeStep<R>,
    ) -> Result<(), ParticleError> {
        self.validate(position)?;
        self.validate(velocity)?;
        crate::splitting::drift(
            position.components_mut().as_chunks_mut::<D>().0,
            velocity.components().as_chunks::<D>().0,
            dt,
        )
        .map_err(|_| ParticleError::Law("invalid drift"))
    }
}
