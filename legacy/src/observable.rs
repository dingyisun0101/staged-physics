//! Physical observables depend only on the state and laws they actually require.
#[cfg(feature = "particles")]
mod kinetic;
#[cfg(feature = "particles")]
pub use kinetic::{KineticObservable, KineticQuantity};
#[cfg(feature = "networks")]
mod ising;
#[cfg(feature = "networks")]
pub use ising::IsingEnergy;
