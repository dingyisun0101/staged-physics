//! Consistent mechanical observations from a single symmetric pair traversal.
use crate::{
    ParticleError,
    math::{CoordinateSpace, PairBuffer, PairMode},
};

/// Extensive observables for all unique pairs inside the interaction radius.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RadialTotals<R = f64> {
    /// Sum of the pair energies, in the units supplied by the law.
    pub potential: R,
    /// Sum of distance times outward radial force, without volume or dimension factors.
    pub virial: R,
}

/// Reset forces and add equal and opposite contributions from each unordered
/// pair. The callback returns (energy, outward force) at positive distance.
/// The cutoff is inclusive. Discard the output force buffer after any error.
pub fn radial_sum<const D: usize, R: crate::math::Coordinate + Default + num_traits::NumAssign>(
    space: &CoordinateSpace<D, R>,
    positions: &[[R; D]],
    cutoff: R,
    scratch: &mut PairBuffer<R>,
    forces: &mut [[R; D]],
    mut law: impl FnMut(R) -> Result<(R, R), ParticleError>,
) -> Result<RadialTotals<R>, ParticleError> {
    if D == 0 || positions.len() != forces.len() {
        return Err(ParticleError::Shape);
    }
    let pairs = space.neighbors(positions, cutoff)?;
    let pairs = pairs.indexed_pairs(PairMode::Unordered, scratch)?;
    forces.fill([R::zero(); D]);
    let mut sums: RadialTotals<R> = RadialTotals::default();
    for hit in pairs {
        let [i, j] = hit.pair.endpoints();
        let r = hit.distance;
        if r <= R::zero() || !r.is_finite() {
            return Err(ParticleError::Law("invalid radial distance"));
        }
        let (u, f) = law(r)?;
        sums.potential += u;
        sums.virial += r * f;
        if !sums.potential.is_finite() || !sums.virial.is_finite() {
            return Err(ParticleError::Law("nonfinite energy or virial"));
        }
        for (k, d) in hit.displacement.into_iter().enumerate() {
            let v = f * d / r;
            forces[i][k] -= v;
            forces[j][k] += v;
            if !forces[i][k].is_finite() {
                return Err(ParticleError::Force(i));
            }
            if !forces[j][k].is_finite() {
                return Err(ParticleError::Force(j));
            }
        }
    }
    Ok(sums)
}
