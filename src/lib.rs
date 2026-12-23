//! Physical laws and typed state for the open, tethered spring chain.
//! The standalone spring law needs no execution context.

mod spring;
pub use spring::{InvalidStiffness, LinearSpring};
/// Shared mathematical types, including the selected runtime when enabled.
pub use staged_math as math;

#[cfg(feature = "chain")]
mod chain;
#[cfg(feature = "chain")]
mod state;
#[cfg(feature = "chain")]
pub use chain::{Dynamics, SpringChain};
#[cfg(feature = "chain")]
pub use math::{Axis, Error, Result, RungeKutta4, compute};
#[cfg(feature = "chain")]
pub use state::{
    Convention, Dimensional, Dimensionless, Displacement, Mass, Model, Stiffness, TimeStep,
    Velocity,
};

#[cfg(feature = "cuda")]
mod cuda;
