//! A batched, equal-mass periodic spring chain with no external forces.
use crate::{
    Mass, Stiffness, TimeStep,
    compute::{Error, Field, Program, Result},
};
mod batch;
#[cfg(feature = "cuda")]
mod resident;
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
    Mass(m): Mass<R>,
    Stiffness(k): Stiffness<R>,
    TimeStep(h): TimeStep<R>,
    method: Euler,
) -> Result<Program> {
    let &[2, n, columns] = field.shape() else {
        return Err(Error::ShapeMismatch);
    };
    if n < 3 || columns == 0 {
        return Err(Error::ShapeMismatch);
    }
    let omega2 = k / m;
    if !m.is_finite()
        || m <= R::zero()
        || !omega2.is_finite()
        || k < R::zero()
        || !h.is_finite()
        || h <= R::zero()
    {
        return Err(Error::Kernel("invalid periodic spring parameters"));
    }
    let size = n.checked_mul(columns).ok_or(Error::SizeOverflow)?;
    let step = field.manifest().ordered(&mut *field, |mut dst| {
        dst.update("periodic kick and drift", move |old, out| {
            let (q, v) = old.split_at(size);
            let (next_q, next_v) = out.split_at_mut(size);
            for j in 0..size {
                let a = omega2
                    * (q[(j + size - columns) % size] + q[(j + columns) % size]
                        - (R::one() + R::one()) * q[j]);
                next_v[j] = v[j] + h * a;
                next_q[j] = q[j]
                    + h * if method == Euler::Forward {
                        v[j]
                    } else {
                        next_v[j]
                    };
                if !next_v[j].is_finite() || !next_q[j].is_finite() {
                    return Err(Error::Kernel("nonfinite periodic state"));
                }
            }
            Ok(())
        })
    })?;
    let p = field.manifest().program().transition(step);
    #[cfg(feature = "cuda")]
    let p = R::offer(p, field, n, columns, h, omega2, method)?;
    Ok(p)
}

/// Real components with both a host kernel and the enabled device implementation.
pub trait RingReal: num_traits::Float + crate::compute::Element + private::Provider {}
impl RingReal for f32 {}
impl RingReal for f64 {}
mod private {
    #[cfg(feature = "cuda")]
    use super::*;
    pub trait Provider: Sized {
        #[cfg(feature = "cuda")]
        fn offer(
            program: Program,
            field: &Field<Self>,
            n: usize,
            columns: usize,
            h: Self,
            omega2: Self,
            method: Euler,
        ) -> Result<Program>
        where
            Self: RingReal;
    }
    #[cfg(not(feature = "cuda"))]
    impl Provider for f32 {}
    #[cfg(not(feature = "cuda"))]
    impl Provider for f64 {}
}
