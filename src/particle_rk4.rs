//! Prescribed steps with private stage data and a separate publication boundary.

use crate::{
    Force, ForceSum, ParticleError, ParticleForces, Particles, TimeStep, math::RungeKutta4,
    particles::buffer,
};

// Reject increments too small for the final RK4 weight as well as stage
// times that collapse at the current absolute time.
pub(super) fn stage_times(time: f64, dt: f64) -> Result<(f64, f64), ParticleError> {
    let mid = time + dt * 0.5;
    let end = time + dt;
    if dt / 6.0 > 0.0 && time.is_finite() && time < mid && mid < end && end.is_finite() {
        Ok((mid, end))
    } else {
        Err(ParticleError::Time)
    }
}

/// Weighted endpoint before any discrete changes. This view borrows only
/// workspace so the caller can publish into the original input tables.
#[derive(Clone, Copy, Debug)]
pub struct ParticleMotion<'a, const D: usize> {
    /// Candidate unwrapped positions.
    pub positions: &'a [[f64; D]],
    /// Candidate pre-impulse velocities.
    pub velocities: &'a [[f64; D]],
}

/// Native classical RK4 workspace for a fixed number of particles.
/// The supplied law owns the force evaluation and has no publication rights.
pub struct ParticleRk4<const D: usize> {
    x: Vec<[f64; D]>,
    v: Vec<[f64; D]>,
    acceleration: [Vec<[f64; D]>; 3],
    forces: ParticleForces<D>,
}

impl<const D: usize> ParticleRk4<D> {
    /// Logical bytes of five stage tables and one force table. Add the
    /// storage of any search, connection or model scratch used by the law.
    pub fn storage_bytes(particles: usize) -> Result<usize, ParticleError> {
        let force = ParticleForces::<D>::storage_bytes(particles)?;
        let stage = std::alloc::Layout::array::<[f64; D]>(particles)
            .map_err(|_| ParticleError::AllocationFailed)?;
        stage
            .size()
            .checked_mul(5)
            .and_then(|n| n.checked_add(force))
            .ok_or(ParticleError::AllocationFailed)
    }

    /// Allocate all stage storage once. Geometric indices belong to the law.
    pub fn new(particles: usize) -> Result<Self, ParticleError> {
        let table = || buffer(particles, 0.0);
        Ok(Self {
            x: table()?,
            v: table()?,
            acceleration: [table()?, table()?, table()?],
            forces: ParticleForces::new(particles)?,
        })
    }

    /// Propose one positive step without changing the inputs. Reuse scratch in
    /// the callback, but keep the same connection membership throughout. Resolve
    /// any events on the weighted endpoint before committing the step.
    pub fn advance(
        &mut self,
        initial: Particles<'_, D>,
        time: f64,
        TimeStep(dt): TimeStep,
        mut law: impl FnMut(&mut ForceSum<'_, D>) -> Result<(), ParticleError>,
    ) -> Result<ParticleMotion<'_, D>, ParticleError> {
        let half = dt * 0.5;
        let (mid, end) = stage_times(time, dt)?;
        if self.x.len() != initial.m.len() {
            return Err(ParticleError::Shape);
        }

        // Each stage is relative to the input. After evaluating its force,
        // overwrite the stage tables with the next position and velocity.
        for (stage, (at, h)) in [(time, half), (mid, half), (mid, dt)]
            .into_iter()
            .enumerate()
        {
            let state = if stage == 0 {
                initial
            } else {
                Particles {
                    x: &self.x,
                    v: &self.v,
                    m: initial.m,
                }
            };
            let forces = self.forces.evaluate(state, at, &mut law)?;
            for (i, force) in forces.iter().enumerate() {
                let mass = initial.m.at(i).0;
                for (d, &Force(f)) in force.iter().enumerate() {
                    let a = f / mass;
                    let v = if stage == 0 {
                        initial.v[i][d]
                    } else {
                        self.v[i][d]
                    };
                    let x_next = initial.x[i][d] + h * v;
                    let v_next = initial.v[i][d] + h * a;
                    if !(a.is_finite() && x_next.is_finite() && v_next.is_finite()) {
                        return Err(ParticleError::Motion(i));
                    }
                    self.acceleration[stage][i][d] = a;
                    self.x[i][d] = x_next;
                    self.v[i][d] = v_next;
                }
            }
        }

        let fourth = Particles {
            x: &self.x,
            v: &self.v,
            m: initial.m,
        };
        let forces = self.forces.evaluate(fourth, end, law)?;
        for (i, force) in forces.iter().enumerate() {
            let mass = initial.m.at(i).0;
            for (d, &Force(f)) in force.iter().enumerate() {
                let [a1, a2, a3] = self.acceleration.each_ref().map(|row| row[i][d]);
                let a4 = f / mass;
                // Reconstruct the two middle velocities in the same arithmetic
                // order to avoid retaining two additional particle tables.
                let v = initial.v[i][d];
                let dx = [v, v + half * a1, v + half * a2, self.v[i][d]];
                let x_next = RungeKutta4.advance(initial.x[i][d], dt, dx);
                let v_next = RungeKutta4.advance(v, dt, [a1, a2, a3, a4]);
                if !(a4.is_finite() && x_next.is_finite() && v_next.is_finite()) {
                    return Err(ParticleError::Motion(i));
                }
                self.x[i][d] = x_next;
                self.v[i][d] = v_next;
            }
        }
        Ok(ParticleMotion {
            positions: &self.x,
            velocities: &self.v,
        })
    }
}
