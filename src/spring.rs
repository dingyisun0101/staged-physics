use std::{error, fmt};

/// A spring coefficient must be finite and nonnegative.
#[derive(Debug, PartialEq, Eq)]
pub struct InvalidStiffness;
impl fmt::Display for InvalidStiffness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("stiffness must be finite and nonnegative")
    }
}
impl error::Error for InvalidStiffness {}

/// Hooke's law in consistent units supplied by the caller. A zero coefficient
/// disables this interaction.
///
/// ```
/// use staged_physics::LinearSpring;
/// let spring = LinearSpring::new(2.0).unwrap();
/// assert_eq!(spring.force(0.25), -0.5);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct LinearSpring(pub(crate) f64);
impl LinearSpring {
    /// Set the stiffness without a model or an integrator.
    pub fn new(stiffness: f64) -> Result<Self, InvalidStiffness> {
        if stiffness.is_finite() && stiffness >= 0.0 {
            Ok(Self(stiffness))
        } else {
            Err(InvalidStiffness)
        }
    }
    /// Restoring force on an endpoint displaced relative to its partner.
    #[inline]
    pub fn force(self, displacement: f64) -> f64 {
        -self.0 * displacement
    }
    /// Twice the elastic potential. The chain applies the common one-half after summing terms.
    #[inline]
    pub fn twice_potential(self, displacement: f64) -> f64 {
        self.0 * (displacement * displacement)
    }
}
