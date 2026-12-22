//! Continuous force and energy for a finite-range reduced Lennard-Jones pair.
use crate::{Error, ErrorKind, Result};

/// Pair potential in reduced units with unit energy and distance scales.
#[derive(Clone, Copy, Debug)]
pub struct ShiftedLennardJones {
    cutoff: f64,
    energy: f64,
    force: f64,
}

fn raw(r: f64) -> (f64, f64) {
    let x = r.recip().powi(6);
    (4. * x * (x - 1.), 24. * x * (2. * x - 1.) / r)
}
impl ShiftedLennardJones {
    /// Validate the cutoff and store its unshifted energy and radial force.
    pub fn new(cutoff: f64) -> Result<Self> {
        let (energy, force) = raw(cutoff);
        if !cutoff.is_finite() || cutoff <= 0. || !force.is_finite() || !energy.is_finite() {
            return Err(Error::new(ErrorKind::Domain, "invalid cutoff"));
        }
        Ok(Self {
            cutoff,
            energy,
            force,
        })
    }
    /// Maximum interacting distance (exclusive).
    pub fn cutoff(self) -> f64 {
        self.cutoff
    }
    /// Return potential and signed outward radial force for a positive separation.
    pub fn evaluate(self, r: f64) -> Result<(f64, f64)> {
        if !r.is_finite() || r <= 0. {
            return Err(Error::new(ErrorKind::Domain, "invalid pair separation"));
        }
        if r >= self.cutoff {
            return Ok((0., 0.));
        }
        let (u, f) = raw(r);
        let out = (
            u - self.energy + (r - self.cutoff) * self.force,
            f - self.force,
        );
        if !out.0.is_finite() || !out.1.is_finite() {
            return Err(Error::new(ErrorKind::Overflow, "singular pair"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn force_is_negative_gradient() -> Result<()> {
        let potential = ShiftedLennardJones::new(2.5)?;
        for r in [0.95, 1.2, 1.9, 2.3] {
            let h = 1e-6;
            let gradient = (potential.evaluate(r + h)?.0 - potential.evaluate(r - h)?.0) / (2. * h);
            assert!((gradient + potential.evaluate(r)?.1).abs() < 1e-7);
        }
        assert_eq!(potential.evaluate(2.5)?, (0., 0.));
        assert!(potential.evaluate(2.5 - 1e-9)?.1.abs() < 1e-8);
        assert!(potential.evaluate(0.).is_err());
        Ok(())
    }
}
