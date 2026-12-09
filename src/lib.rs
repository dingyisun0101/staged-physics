//! Independently usable physical state, laws, interactions and evolution.
//!
//! Numerical objects and execution use the unchanged staged-math lifecycle.
//! See the repository's docs/CONTRACT.md for scientific and ownership contracts.
//! Implementation modules are not extension points:
//!
//! ```compile_fail
//! use staged_physics::native::IntegerKind;
//! ```
pub mod evolution;
pub mod interaction;
pub mod law;
pub mod model;
mod native;
pub mod observable;
pub mod prelude;
pub mod state;
/// The underlying mathematical API, with the original type identities.
pub use staged_math as math;
pub use staged_math::{Error, ErrorKind, Result};
