//! A batched, equal-mass periodic spring chain with no external forces.
use crate::math::stencil::{self, Boundary, Coefficient, Neighborhood, Rule, Variable};
use crate::{
    Mass, Stiffness, TimeStep,
    compute::{Error, Field, Program, Result},
};
mod batch;
pub use batch::{Batch, Planes, Snapshot, Step};

/// Euler updates differ in the velocity used for the position drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Euler {
    /// Use the old velocity.
    Forward,
    /// Kick the velocity first, then drift with the updated value.
    Symplectic,
}

/// Declare one simultaneous step on position and velocity planes with
/// shape `[2, sites, columns]`. Each column is an independent ring.
/// The caller chooses the time step and is responsible for stability.
pub fn program<R: RingReal>(
    field: &mut Field<R>,
    mass: Mass<R>,
    stiffness: Stiffness<R>,
    dt: TimeStep<R>,
    method: Euler,
) -> Result<Program> {
    let &[2, n, _] = field.shape() else {
        return Err(Error::ShapeMismatch);
    };
    let step = Step {
        mass,
        stiffness,
        dt,
        method,
    };
    stencil::program(field, Boundary::Periodic, step.spring(n)?)
}

/// Real components available through the precision manifest.
pub trait RingReal: stencil::Component {}
impl RingReal for f32 {}
impl RingReal for f64 {}

struct Spring<R> {
    omega2: R,
    dt: R,
    method: Euler,
}

impl<R: RingReal> Step<R> {
    fn spring(self, sites: usize) -> Result<Spring<R>> {
        if sites < 3 {
            return Err(Error::ShapeMismatch);
        }
        let Mass(m) = self.mass;
        let Stiffness(k) = self.stiffness;
        let TimeStep(dt) = self.dt;
        let omega2 = k / m;
        if !m.is_finite()
            || m <= R::zero()
            || !omega2.is_finite()
            || k < R::zero()
            || !dt.is_finite()
            || dt <= R::zero()
        {
            return Err(Error::Kernel("invalid periodic spring parameters"));
        }
        Ok(Spring {
            omega2,
            dt,
            method: self.method,
        })
    }
}

impl<R: RingReal> Rule<R, 2> for Spring<R> {
    fn apply<T: Variable<R>>(&self, site: Neighborhood<[T; 2]>) -> [T; 2]
    where
        R: Coefficient<T>,
    {
        let [position, velocity] = site.center;
        let two = R::one() + R::one();
        let laplacian = site.left[0] + site.right[0] - two * position;
        let acceleration = self.omega2 * laplacian;
        let next_velocity = velocity + self.dt * acceleration;
        let drift = match self.method {
            Euler::Forward => velocity,
            Euler::Symplectic => next_velocity,
        };
        [position + self.dt * drift, next_velocity]
    }
}
