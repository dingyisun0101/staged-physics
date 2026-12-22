//! Layer 2: physical laws independent of particles, interactions and evolution.
mod radial;
#[cfg(feature = "particles")]
pub(crate) use radial::hooke_scale;
pub use radial::{PowerLaw, RadialEvaluation, Spring};
#[cfg(feature = "particles")]
pub mod shifted;
