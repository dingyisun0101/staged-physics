//! Private specialization and admission helpers; no physical model dependencies.
mod integer;
mod real;
mod validation;
#[cfg(all(
    not(feature = "cpu"),
    any(feature = "particles", feature = "categorical", feature = "networks")
))]
mod workspace;
#[cfg(any(feature = "particles", feature = "categorical", feature = "networks"))]
pub(crate) use integer::with_integer;
pub(crate) use integer::{IntegerKind, integer_kind, read_counter, write_counter};
#[cfg(feature = "networks")]
pub(crate) use integer::{read_integer_vector, write_integer_scalar};
pub(crate) use real::{Real, RealOperation, lower_real};
pub(crate) use validation::{domain_error, require};
#[cfg(any(feature = "particles", feature = "categorical", feature = "networks"))]
pub(crate) use validation::{execution_error, same_axes};
#[cfg(all(
    not(feature = "cpu"),
    any(feature = "particles", feature = "categorical", feature = "networks")
))]
pub(crate) use workspace::HostWorkspace;
