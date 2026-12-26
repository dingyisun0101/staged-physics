//! Batched ring layout shared by host and device providers.
use super::{Boundary, Euler, Mass, RingReal, Stiffness, TimeStep, stencil};
use crate::compute::{Binding, Evolution, ExecutionResult, Executor, Result, Run};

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
pub struct Batch<R: RingReal>(stencil::Batch<R, 2>);

impl<R: RingReal> Step<R> {
    /// Check both plane lengths before packing them into a single resident field.
    pub fn manifest(
        self,
        fields: Binding<R>,
        [sites, columns]: [usize; 2],
        initial: Planes<R>,
    ) -> Result<Batch<R>> {
        let spring = self.spring(sites)?;
        let initial = stencil::Initial::new(spring, [initial.position, initial.velocity]);
        Ok(Batch(initial.manifest(
            fields,
            [sites, columns],
            Boundary::Periodic,
        )?))
    }
}

impl<R: RingReal> Batch<R> {
    /// Start under the caller's admission and reporting policy.
    pub fn start(&self, executor: &dyn Executor) -> ExecutionResult<Box<dyn Evolution>> {
        self.0.launch(executor)
    }

    /// Read both planes with one observation.
    pub fn sample(&self, run: &Run) -> Result<Snapshot<R>> {
        Ok(Snapshot(self.0.sample(run)?))
    }
}

/// An owned observation with borrowed views of its two planes.
pub struct Snapshot<R>(stencil::Snapshot<R, 2>);
impl<R> Snapshot<R> {
    /// Site-major displacements.
    pub fn position(&self) -> &[R] {
        self.0.planes()[0]
    }
    /// Site-major velocities.
    pub fn velocity(&self) -> &[R] {
        self.0.planes()[1]
    }
}
