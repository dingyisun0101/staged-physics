//! Periodic pair forces with simultaneous pair energy and virial.
use crate::{Error, ErrorKind, Result, law::shifted::ShiftedLennardJones};

/// Pair reductions counting each unordered pair once.
#[derive(Debug)]
pub struct PairForces {
    /// Net force on each particle in original order.
    pub forces: Vec<[f64; 3]>,
    /// Total shifted pair energy.
    pub potential: f64,
    /// Sum of the displacement dotted with its force over unique pairs.
    pub virial: f64,
}

/// Rebuild cubic minimum-image neighbors and accumulate both sides of each interaction.
pub fn periodic_forces(
    points: &[[f64; 3]],
    side: f64,
    law: ShiftedLennardJones,
) -> Result<PairForces> {
    let mut out = PairForces {
        forces: vec![[0.; 3]; points.len()],
        potential: 0.,
        virial: 0.,
    };
    staged_math::structure::periodic::pairs(points, side, law.cutoff(), |p| {
        let r = p.squared.sqrt();
        let (u, f) = law.evaluate(r)?;
        for k in 0..3 {
            let component = f * (p.displacement[k] / r);
            out.forces[p.i][k] += component;
            out.forces[p.j][k] -= component;
        }
        out.potential += u;
        out.virial += r * f;
        Ok(())
    })?;
    if !out.potential.is_finite()
        || !out.virial.is_finite()
        || out.forces.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(Error::new(ErrorKind::Overflow, "pair reduction overflow"));
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn periodic_newton_pair() -> Result<()> {
        let law = ShiftedLennardJones::new(2.5)?;
        let result = periodic_forces(&[[0., 0., 0.], [5., 0., 0.]], 6., law)?;
        let (u, f) = law.evaluate(1.)?;
        assert_eq!(result.forces, [[f, 0., 0.], [-f, 0., 0.]]);
        assert_eq!((result.virial, result.potential), (f, u));
        Ok(())
    }
}
