//! A batched, equal-mass periodic spring chain with no external forces.
use crate::{
    Mass, Stiffness, TimeStep,
    compute::{Error, Field, Program, Result, Transition},
};
#[cfg(feature = "cuda")]
mod resident;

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
pub fn program(
    field: &mut Field<f64>,
    Mass(m): Mass,
    Stiffness(k): Stiffness,
    TimeStep(h): TimeStep,
    method: Euler,
) -> Result<Program> {
    let &[2, n, columns] = field.shape() else {
        return Err(Error::ShapeMismatch);
    };
    if n < 3 || columns == 0 {
        return Err(Error::ShapeMismatch);
    }
    let omega2 = k / m;
    if !m.is_finite() || m <= 0. || !omega2.is_finite() || k < 0. || !h.is_finite() || h <= 0. {
        return Err(Error::Kernel("invalid periodic spring parameters"));
    }
    let size = n.checked_mul(columns).ok_or(Error::SizeOverflow)?;
    let step = Transition::ordered(&mut *field, |mut dst| {
        dst.update("periodic kick and drift", move |old, out| {
            let (q, v) = old.split_at(size);
            let (next_q, next_v) = out.split_at_mut(size);
            for j in 0..size {
                let a =
                    omega2 * (q[(j + size - columns) % size] + q[(j + columns) % size] - 2. * q[j]);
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
    let p = Program::declare().transition(step);
    #[cfg(feature = "cuda")]
    let p = resident::offer(p, field, n, columns, h, omega2, method)?;
    Ok(p)
}
