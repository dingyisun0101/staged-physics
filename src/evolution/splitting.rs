//! Native kick and drift maps for separable Hamiltonian systems.
use crate::{Error, ErrorKind, Result};
fn add<const D: usize>(to: &mut [[f64; D]], from: &[[f64; D]], dt: f64) -> Result<()> {
    if D == 0 || to.len() != from.len() || !dt.is_finite() {
        return Err(Error::new(
            ErrorKind::Domain,
            "invalid step or incompatible state dimensions",
        ));
    }
    if to
        .iter()
        .flatten()
        .zip(from.iter().flatten())
        .any(|(a, b)| !(a + dt * b).is_finite())
    {
        return Err(Error::new(
            ErrorKind::NonFinite,
            "non-finite particle update",
        ));
    }
    for (a, b) in to.iter_mut().flatten().zip(from.iter().flatten()) {
        *a += dt * b;
    }
    Ok(())
}
/// Hold positions fixed and change velocity by acceleration times the signed duration.
pub fn kick<const D: usize>(
    velocities: &mut [[f64; D]],
    accelerations: &[[f64; D]],
    dt: f64,
) -> Result<()> {
    add(velocities, accelerations, dt)
}
/// Translate positions by velocity times the signed duration without wrapping.
pub fn drift<const D: usize>(
    positions: &mut [[f64; D]],
    velocities: &[[f64; D]],
    dt: f64,
) -> Result<()> {
    add(positions, velocities, dt)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_acceleration_and_invalid_update() -> Result<()> {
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
