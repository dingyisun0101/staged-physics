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
pub struct LinearSpring<R = f64>(pub(crate) R);
impl<R: num_traits::Float> LinearSpring<R> {
    /// Set the stiffness without a model or an integrator.
    pub fn new(stiffness: R) -> Result<Self, InvalidStiffness> {
        if stiffness.is_finite() && stiffness >= R::zero() {
            Ok(Self(stiffness))
        } else {
            Err(InvalidStiffness)
        }
    }
    /// Restoring force on an endpoint displaced relative to its partner.
    #[inline]
    pub fn force(self, displacement: R) -> R {
        -self.0 * displacement
    }
    /// Twice the elastic potential. The chain applies the common one-half after summing terms.
    #[inline]
    pub fn twice_potential(self, displacement: R) -> R {
        self.0 * (displacement * displacement)
    }
}
