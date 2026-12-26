//! Native kick and drift maps for separable Hamiltonian systems.
//! Adapted from staged-physics v0.1.0. Copyright (c) 2026 dingyisun0101, MIT.
use crate::math::SolveError;
type Result<T> = std::result::Result<T, SolveError>;
fn add<const D: usize, R: num_traits::Float + std::ops::AddAssign>(
    to: &mut [[R; D]],
    from: &[[R; D]],
    dt: R,
) -> Result<()> {
    if D == 0 || to.len() != from.len() || !dt.is_finite() {
        return Err(SolveError("invalid step or incompatible state dimensions"));
    }
    if to
        .iter()
        .flatten()
        .zip(from.iter().flatten())
        .any(|(a, b)| !(*a + dt * *b).is_finite())
    {
        return Err(SolveError("non-finite particle update"));
    }
    for (a, b) in to.iter_mut().flatten().zip(from.iter().flatten()) {
        *a += dt * *b;
    }
    Ok(())
}
/// Hold positions fixed and change velocity by acceleration times the signed duration.
pub fn kick<const D: usize, R: num_traits::Float + std::ops::AddAssign>(
    velocities: &mut [[R; D]],
    accelerations: &[[R; D]],
    dt: R,
) -> Result<()> {
    add(velocities, accelerations, dt)
}
/// Translate positions by velocity times the signed duration without wrapping.
pub fn drift<const D: usize, R: num_traits::Float + std::ops::AddAssign>(
    positions: &mut [[R; D]],
    velocities: &[[R; D]],
    dt: R,
) -> Result<()> {
    add(positions, velocities, dt)
}

/// Kick a single velocity, leaving the input unchanged on failure.
pub fn kick_one<const D: usize, R: num_traits::Float + std::ops::AddAssign>(
    mut velocity: [R; D],
    acceleration: [R; D],
    dt: R,
) -> Result<[R; D]> {
    kick(std::slice::from_mut(&mut velocity), &[acceleration], dt)?;
    Ok(velocity)
}

/// Drift a single position without applying a boundary condition.
pub fn drift_one<const D: usize, R: num_traits::Float + std::ops::AddAssign>(
    mut position: [R; D],
    velocity: [R; D],
    dt: R,
) -> Result<[R; D]> {
    drift(std::slice::from_mut(&mut position), &[velocity], dt)?;
    Ok(position)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_acceleration_and_invalid_update() -> Result<()> {
        let u = kick_one([1f32, 0.], [0., -2.], 0.25)?;
        assert_eq!(drift_one([0., 1.], u, 0.5)?, [0.5, 0.75]);
        assert!(kick_one(u, [f32::INFINITY, 0.], 1.).is_err());
        let mut x = [[0., 1.]];
        let mut v = [[1., 0.]];
        let a = [[0., -2.]];
        kick(&mut v, &a, 0.25)?;
        drift(&mut x, &v, 0.5)?;
        kick(&mut v, &a, 0.25)?;
        assert_eq!(x, [[0.5, 0.75]]);
        assert_eq!(v, [[1., -1.]]);
        assert!(drift(&mut x, &[[2., f64::NAN]], 1.).is_err());
        assert_eq!(x, [[0.5, 0.75]]);
        Ok(())
    }
}
