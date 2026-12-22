//! Layer 3: laws applied to physical entities, using mathematical topology.
#[cfg(feature = "particles")]
mod springs;
#[cfg(feature = "particles")]
pub use springs::SpringNetwork;
#[cfg(feature = "particles")]
mod acceleration;
#[cfg(feature = "particles")]
pub use acceleration::{clear_acceleration, linear_drag};
#[cfg(feature = "particles")]
mod remodeling;
#[cfg(feature = "particles")]
pub use remodeling::SpringRemodeling;
#[cfg(feature = "categorical")]
mod replacement;
#[cfg(feature = "categorical")]
pub use replacement::OrderedReplacement;
#[cfg(feature = "networks")]
mod threshold;
#[cfg(feature = "networks")]
pub use threshold::ThresholdDynamics;

#[cfg(feature = "particles")]
mod boundary;
#[cfg(feature = "particles")]
pub use boundary::{BoundaryCondition, BoxBoundary};
#[cfg(feature = "particles")]
pub mod pairs;
