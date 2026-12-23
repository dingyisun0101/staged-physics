//! Layer 1: physical state schemas backed exclusively by mathematical owners.
mod clock;
pub use clock::Clock;
#[cfg(feature = "particles")]
mod particles;
#[cfg(feature = "particles")]
pub use particles::{ParticleSelection, Particles};
#[cfg(feature = "categorical")]
mod categorical;
#[cfg(feature = "categorical")]
pub use categorical::CategoricalState;
