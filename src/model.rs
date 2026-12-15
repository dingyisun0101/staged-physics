//! Layer 5: optional composition of the same public lower-layer operations.
#[cfg(feature = "particles")]
mod linear_springs;
#[cfg(feature = "particles")]
pub use linear_springs::LinearSpringNetwork;
#[cfg(feature = "particles")]
mod particles;
#[cfg(feature = "particles")]
pub use particles::ParticleDynamics;
#[cfg(feature = "networks")]
mod network;
#[cfg(feature = "networks")]
pub use network::network_transition;
