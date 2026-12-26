//! Component laws for a jump in momentum and continuous thermal forcing.
//! Sampling and scheduling are independent of these numerical maps.

use crate::{FrictionRate, Impulse, Mass, ThermalEnergy, TimeStep};
use std::{error, fmt};

/// A physical parameter, sample or resulting velocity is outside its domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidForcing(&'static str);
impl fmt::Display for InvalidForcing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl error::Error for InvalidForcing {}

/// Both laws require strictly positive finite inertial mass.
fn check_mass(m: f64) -> Result<(), InvalidForcing> {
    if m.is_finite() && m > 0.0 {
        Ok(())
    } else {
        Err(InvalidForcing("mass must be finite and positive"))
    }
}

/// Prevent non-finite data from entering a subsequent stage.
#[inline]
fn finite(v: f64) -> Result<f64, InvalidForcing> {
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
pub struct LangevinBath {
    rate: f64,
    thermal: f64,
}

impl LangevinBath {
    /// Specify the velocity relaxation rate and k_B T in consistent units.
    pub fn new(
        FrictionRate(rate): FrictionRate,
        ThermalEnergy(thermal): ThermalEnergy,
    ) -> Result<Self, InvalidForcing> {
        if !rate.is_finite() || rate < 0.0 || !thermal.is_finite() || thermal < 0.0 {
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
    /// let bath = LangevinBath::new(FrictionRate(0.5), ThermalEnergy(2.0))?;
    /// let step = bath.velocity_step(Mass(1.0), TimeStep(0.25))?;
    /// let velocity = step.apply(1.0, -0.75)?;
    /// assert!(velocity.is_finite());
    /// # Ok::<(), staged_physics::InvalidForcing>(())
    /// ```
    pub fn velocity_step(
        self,
        Mass(m): Mass,
        TimeStep(h): TimeStep,
    ) -> Result<BathStep, InvalidForcing> {
        check_mass(m)?;
        if !h.is_finite() || h <= 0.0 {
            return Err(InvalidForcing("bath duration must be finite and positive"));
        }
        let x = self.rate * h;
        let decay = (-x).exp();
        // Avoid subtracting nearly equal numbers for a weak bath. Split
        // square roots keep the energy/mass ratio from overflowing first.
        let fraction = -(-2.0 * x).exp_m1();
        let scale = if self.rate == 0.0 || self.thermal == 0.0 {
            0.0
        } else {
            let b = self.thermal.sqrt() * fraction.sqrt() / m.sqrt();
            if !b.is_finite() || b == 0.0 {
                return Err(InvalidForcing("unrepresentable thermal velocity scale"));
            }
            b
        };
        Ok(BathStep { decay, scale })
    }
}

/// Prepared Ornstein–Uhlenbeck velocity map. Holds no evolving state.
#[derive(Clone, Copy, Debug)]
pub struct BathStep {
    /// Velocity multiplier exp(−γ h).
    decay: f64,
    /// Standard deviation of the independent velocity increment.
    scale: f64,
}
impl BathStep {
    /// Share the prepared decay and noise scale with the chain kernels.
    #[cfg(feature = "chain")]
    pub(crate) fn coefficients(self) -> (f64, f64) {
        (self.decay, self.scale)
    }

    /// Apply the bath to one component using a supplied standard normal.
    /// A zero scale preserves pure damping, including the zero-rate identity.
    #[inline]
    pub fn apply(self, velocity: f64, standard_normal: f64) -> Result<f64, InvalidForcing> {
        finite(standard_normal)?;
        let mean = self.decay * velocity;
        if self.scale == 0.0 {
            return finite(mean);
        }
        finite(mean + self.scale * standard_normal)
    }
}

impl BathStep {
    /// Apply independent kicks using global item indices, preserving the same
    /// stream for any partition of a velocity array. Inputs remain unchanged.
    /// Discard the destination on an invalid velocity or failed update.
    pub fn apply_indexed(
        self,
        velocities: &[f64],
        next: &mut [f64],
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
            *new = self.apply(
                *old,
                draws
                    .event(first + i as u64, component)
                    .standard_normal_f64(),
            )?;
        }
        Ok(())
    }
}
