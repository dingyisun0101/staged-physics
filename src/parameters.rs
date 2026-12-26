//! Physical roles shared by standalone laws and typed model declarations.

/// A mass magnitude in the model's consistent system of units.
#[derive(Clone, Copy, Debug)]
pub struct Mass<R = f64>(pub R);
/// A spring stiffness in mass per time squared.
#[derive(Clone, Copy, Debug)]
pub struct Stiffness<R = f64>(pub R);
/// A physical time increment.
#[derive(Clone, Copy, Debug)]
pub struct TimeStep<R = f64>(pub R);

/// A signed component of force in mass times length per time squared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Force(pub f64);
/// A signed change in momentum, in mass times length per time.
#[derive(Clone, Copy, Debug)]
pub struct Impulse(pub f64);
/// Velocity relaxation rate in reciprocal time units.
#[derive(Clone, Copy, Debug)]
pub struct FrictionRate<R = f64>(pub R);
/// Thermal energy k_B T in the supplied energy units.
#[derive(Clone, Copy, Debug)]
pub struct ThermalEnergy<R = f64>(pub R);
