//! Batched ring layout shared by host and device providers.
use super::{Euler, Mass, RingReal, Stiffness, TimeStep, program};
use crate::compute::{
    Binding, Error, Evolution, ExecutionResult, Executor, Field, Inputs, Program, Result, Run,
};

/// Initial conditions in site-major order. Each column evolves independently.
pub struct Planes<R> {
    /// One position per site and column.
    pub position: Vec<R>,
    /// One velocity per site and column.
    pub velocity: Vec<R>,
}

/// Parameters shared by every site and column of a ring batch.
pub struct Step<R> {
    /// Particle mass.
    pub mass: Mass<R>,
    /// Nearest-neighbor stiffness.
    pub stiffness: Stiffness<R>,
    /// Duration of one integration step.
    pub dt: TimeStep<R>,
    /// Drift ordering.
    pub method: Euler,
}

/// A prepared declaration with the same device eligibility as [super::program].
pub struct Batch<R: RingReal> {
    field: Field<R>,
    inputs: Inputs,
    program: Program,
}

impl<R: RingReal> Step<R> {
    /// Check both plane lengths before packing them into a single resident field.
    pub fn manifest(
        self,
        fields: Binding<R>,
        [sites, columns]: [usize; 2],
        initial: Planes<R>,
    ) -> Result<Batch<R>> {
        let size = sites.checked_mul(columns).ok_or(Error::SizeOverflow)?;
        let Planes {
            mut position,
            velocity,
        } = initial;
        if position.len() != size || velocity.len() != size {
            return Err(Error::LengthMismatch);
        }
        let shape = [2, sites, columns];
        let mut field = fields.real(shape)?;
        let program = program(&mut field, self.mass, self.stiffness, self.dt, self.method)?;
        position.extend(velocity);
        let mut inputs = Inputs::new();
        inputs.bind_shaped(&field, shape, position)?;
        Ok(Batch {
            field,
            inputs,
            program,
        })
    }
}

impl<R: RingReal> Batch<R> {
    /// Start under the caller's admission and reporting policy.
    pub fn start(&self, executor: &dyn Executor) -> ExecutionResult<Box<dyn Evolution>> {
        executor.start(&self.program, &self.inputs)
    }

    /// Read both planes with one observation.
    pub fn sample(&self, run: &Run) -> Result<Snapshot<R>> {
        Ok(Snapshot(run.observe(&self.field)?))
    }
}

/// An owned observation with borrowed views of its two planes.
pub struct Snapshot<R>(Vec<R>);
impl<R> Snapshot<R> {
    /// Site-major displacements.
    pub fn position(&self) -> &[R] {
        &self.0[..self.0.len() / 2]
    }
    /// Site-major velocities.
    pub fn velocity(&self) -> &[R] {
        &self.0[self.0.len() / 2..]
    }
}
