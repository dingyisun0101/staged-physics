//! Borrowed particle state in logical order. The three quantities remain
//! independent so a force measurement and an integration use the same data.

use crate::{ConnectionError, Mass, math::NeighborError};
use std::{error, fmt};

/// Invalid physical state or a failed force evaluation. Discard the proposal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParticleError {
    /// Expected matching particle counts and at least one component.
    Shape,
    /// The requested workspace cannot be represented or allocated.
    AllocationFailed,
    /// The named particle needs a finite positive mass.
    Mass(usize),
    /// A particle's position, velocity or acceleration is non-finite.
    Motion(usize),
    /// A contribution or intermediate sum is non-finite at this endpoint.
    Force(usize),
    /// The time is non-finite or the step cannot resolve distinct stage times.
    Time,
    /// A geometric search failed.
    Search(NeighborError),
    /// A persistent link has an invalid endpoint or image.
    Connection(ConnectionError),
    /// A model-specific condition failed.
    Law(&'static str),
}

impl From<NeighborError> for ParticleError {
    fn from(error: NeighborError) -> Self {
        Self::Search(error)
    }
}

impl From<ConnectionError> for ParticleError {
    fn from(error: ConnectionError) -> Self {
        Self::Connection(error)
    }
}

impl fmt::Display for ParticleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape => f.write_str("expected matching particle counts and positive dimension"),
            Self::AllocationFailed => f.write_str("cannot allocate particle workspace"),
            Self::Mass(i) => write!(f, "invalid mass at particle {i}"),
            Self::Motion(i) => write!(f, "non-finite motion at particle {i}"),
            Self::Force(i) => write!(f, "non-finite force at particle {i}"),
            Self::Time => f.write_str("invalid time or unresolvable step"),
            Self::Search(e) => e.fmt(f),
            Self::Connection(e) => e.fmt(f),
            Self::Law(reason) => f.write_str(reason),
        }
    }
}
impl error::Error for ParticleError {}

/// A read-only view. Row i refers to the same logical particle in all tables.
/// Positions are unwrapped even in a periodic space. Use one consistent
/// physical or dimensionless convention throughout a calculation.
#[derive(Clone, Copy, Debug)]
pub struct Particles<'a, const D: usize> {
    pub(super) x: &'a [[f64; D]],
    pub(super) v: &'a [[f64; D]],
    pub(super) m: &'a [Mass],
}

impl<'a, const D: usize> Particles<'a, D> {
    /// Check the supplied tables without copying or rescaling them.
    pub fn new(
        positions: &'a [[f64; D]],
        velocities: &'a [[f64; D]],
        masses: &'a [Mass],
    ) -> Result<Self, ParticleError> {
        if D == 0 || positions.len() != masses.len() || velocities.len() != masses.len() {
            return Err(ParticleError::Shape);
        }
        for (i, &Mass(m)) in masses.iter().enumerate() {
            if !m.is_finite() || m <= 0.0 {
                return Err(ParticleError::Mass(i));
            }
            if !positions[i]
                .iter()
                .chain(&velocities[i])
                .all(|x| x.is_finite())
            {
                return Err(ParticleError::Motion(i));
            }
        }
        Ok(Self {
            x: positions,
            v: velocities,
            m: masses,
        })
    }

    /// Positions at the time of this evaluation.
    pub fn positions(self) -> &'a [[f64; D]] {
        self.x
    }
    /// Velocities at the same time as the positions.
    pub fn velocities(self) -> &'a [[f64; D]] {
        self.v
    }
    /// Constant inertial masses.
    pub fn masses(self) -> &'a [Mass] {
        self.m
    }
}

// Native workspaces allocate predictable storage once for a fixed point set.
pub(super) fn buffer<T: Copy, const D: usize>(
    n: usize,
    zero: T,
) -> Result<Vec<[T; D]>, ParticleError> {
    if D == 0 {
        return Err(ParticleError::Shape);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|_| ParticleError::AllocationFailed)?;
    values.resize(n, [zero; D]);
    Ok(values)
}
