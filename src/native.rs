//! Private specialization and admission helpers; no physical model dependencies.
mod integer;
#[cfg(feature = "particles")]
mod pair_validation;
mod real;
#[cfg(feature = "particles")]
pub(crate) use pair_validation::PairValidation;
mod validation;
#[cfg(feature = "particles")]
mod values;
#[cfg(feature = "particles")]
pub(crate) use values::Values;
#[cfg(all(
    not(feature = "cpu"),
    any(feature = "particles", feature = "categorical", feature = "networks")
))]
mod workspace;
#[cfg(any(feature = "networks", feature = "particles"))]
pub(crate) use integer::read_integer_vector;
#[cfg(any(feature = "particles", feature = "categorical"))]
pub(crate) use integer::with_integer;
#[cfg(feature = "networks")]
pub(crate) use integer::write_integer_scalar;
pub(crate) use integer::{IntegerKind, integer_kind, read_counter, write_counter};
pub(crate) use real::{Real, RealOperation, lower_real};
pub(crate) use validation::{domain_error, require};
#[cfg(any(feature = "particles", feature = "categorical", feature = "networks"))]
pub(crate) use validation::{execution_error, same_axes};
#[cfg(all(
    not(feature = "cpu"),
    any(feature = "particles", feature = "categorical", feature = "networks")
))]
pub(crate) use workspace::HostWorkspace;
