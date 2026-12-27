//! Component laws for a jump in momentum and continuous thermal forcing.
//! Sampling and scheduling are independent of these numerical maps.

use crate::{FrictionRate, Impulse, Mass, ThermalEnergy, TimeStep};
use std::{error, fmt};

/// A physical parameter, sample or resulting velocity is outside its domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidForcing(pub(crate) &'static str);
impl fmt::Display for InvalidForcing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl error::Error for InvalidForcing {}

/// Both laws require strictly positive finite inertial mass.
fn check_mass<R: num_traits::Float>(m: R) -> Result<(), InvalidForcing> {
    if m.is_finite() && m > R::zero() {
        Ok(())
    } else {
        Err(InvalidForcing("mass must be finite and positive"))
    }
}

/// Prevent non-finite data from entering a subsequent stage.
#[inline]
fn finite<R: num_traits::Float>(v: R) -> Result<R, InvalidForcing> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(InvalidForcing("non-finite velocity or forcing"))
    }
}

impl Impulse {
    /// Apply a signed momentum jump at fixed displacement. The caller chooses
    /// the event time and the distribution of the impulse.
    ///
    /// ```
    /// use staged_physics::{Impulse, Mass};
    /// assert_eq!(Impulse(-3.0).apply(Mass(2.0), 1.0).unwrap(), -0.5);
    /// ```
    #[inline]
    pub fn apply(self, Mass(m): Mass, velocity: f64) -> Result<f64, InvalidForcing> {
        check_mass(m)?;
        if self.0 == 0.0 {
            return finite(velocity);
        }
        finite(velocity + self.0 / m)
    }
}

/// Isotropic Langevin bath with constant relaxation rate and thermal energy.
#[derive(Clone, Copy, Debug)]
pub struct LangevinBath<R = f64> {
    rate: R,
    thermal: R,
}

impl<R: num_traits::Float> LangevinBath<R> {
    /// Specify the velocity relaxation rate and k_B T in consistent units.
    pub fn new(
        FrictionRate(rate): FrictionRate<R>,
        ThermalEnergy(thermal): ThermalEnergy<R>,
    ) -> Result<Self, InvalidForcing> {
        if !rate.is_finite() || rate < R::zero() || !thermal.is_finite() || thermal < R::zero() {
            return Err(InvalidForcing(
                "rate and thermal energy must be finite and nonnegative",
            ));
        }
        Ok(Self { rate, thermal })
    }

    /// Prepare the exact velocity update of the isolated bath for one interval.
    /// Keep the same coefficients across components of equal mass. The enclosing
    /// integrator determines when the bath acts relative to conservative forces.
    ///
    /// ```
    /// use staged_physics::{FrictionRate, LangevinBath, Mass, ThermalEnergy, TimeStep};
    /// let bath = LangevinBath::new(FrictionRate(0.5_f64), ThermalEnergy(2.0))?;
    /// let step = bath.velocity_step(Mass(1.0), TimeStep(0.25))?;
    /// let velocity = step.apply(1.0, -0.75)?;
    /// assert!(velocity.is_finite());
    /// # Ok::<(), staged_physics::InvalidForcing>(())
    /// ```
    pub fn velocity_step(
        self,
        Mass(m): Mass<R>,
        TimeStep(h): TimeStep<R>,
    ) -> Result<BathStep<R>, InvalidForcing> {
        check_mass(m)?;
        if !h.is_finite() || h <= R::zero() {
            return Err(InvalidForcing("bath duration must be finite and positive"));
        }
        let x = self.rate * h;
        let decay = (-x).exp();
        // Avoid subtracting nearly equal numbers for a weak bath. Split
        // square roots keep the energy/mass ratio from overflowing first.
        let fraction = -(-(R::one() + R::one()) * x).exp_m1();
        let scale = if self.rate == R::zero() || self.thermal == R::zero() {
            R::zero()
        } else {
            let b = self.thermal.sqrt() * fraction.sqrt() / m.sqrt();
            if !b.is_finite() || b == R::zero() {
                return Err(InvalidForcing("unrepresentable thermal velocity scale"));
            }
            b
        };
        Ok(BathStep { decay, scale })
    }
}

/// Prepared Ornstein–Uhlenbeck velocity map. Holds no evolving state.
#[derive(Clone, Copy, Debug)]
pub struct BathStep<R = f64> {
    /// Velocity multiplier exp(−γ h).
    decay: R,
    /// Standard deviation of the independent velocity increment.
    scale: R,
}
impl<R: num_traits::Float> BathStep<R> {
    /// Share the prepared decay and noise scale with the chain kernels.
    #[cfg(feature = "chain")]
    pub(crate) fn coefficients(self) -> (R, R) {
        (self.decay, self.scale)
    }

    /// Apply the bath to one component using a supplied standard normal.
    /// A zero scale preserves pure damping, including the zero-rate identity.
    #[inline]
    pub fn apply(self, velocity: R, standard_normal: R) -> Result<R, InvalidForcing> {
        finite(standard_normal)?;
        let mean = self.decay * velocity;
        if self.scale == R::zero() {
            return finite(mean);
        }
        finite(mean + self.scale * standard_normal)
    }
}

impl<R: num_traits::Float + crate::math::random::RandomReal> BathStep<R> {
    /// Apply independent kicks using global item indices, preserving the same
    /// stream for any partition of a velocity array. Inputs remain unchanged.
    /// Discard the destination on an invalid velocity or failed update.
    pub fn apply_indexed(
        self,
        velocities: &[R],
        next: &mut [R],
        draws: crate::math::random::RandomStep,
        first: u64,
        component: u64,
    ) -> Result<(), InvalidForcing> {
        if velocities.len() != next.len() {
            return Err(InvalidForcing("incompatible velocity buffers"));
        }
        if !velocities.is_empty() && first.checked_add((velocities.len() - 1) as u64).is_none() {
            return Err(InvalidForcing("global velocity index overflow"));
        }
        for (i, (old, new)) in velocities.iter().zip(next).enumerate() {
            *new = self.apply(*old, R::normal(draws.event(first + i as u64, component)))?;
        }
        Ok(())
    }
}
