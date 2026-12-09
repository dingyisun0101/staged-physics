//! Metadata and physical-domain checks shared by lower layers.
use staged_math::{Error, ErrorKind, Result, kernel::KernelPort, kernel::KernelUpdate};
/// Creates an equation/domain failure, retaining the kernel's operation context.
pub(crate) fn domain_error(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Domain, message)
}
/// Converts the execution owner's admission error without concealing its cause.
#[cfg(any(feature = "particles", feature = "categorical", feature = "networks"))]
pub(crate) fn execution_error(error: impl std::fmt::Display) -> Error {
    Error::new(ErrorKind::Unsupported, error.to_string())
}
/// Checks ordered mathematical labels, not merely array cardinality.
#[cfg(any(feature = "particles", feature = "categorical", feature = "networks"))]
pub(crate) fn same_axes(
    left: &[staged_math::domain::Axis],
    right: &[staged_math::domain::Axis],
) -> Result<()> {
    if left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.index_set() == right.index_set())
    {
        Ok(())
    } else {
        Err(Error::new(
            ErrorKind::Indices,
            "physical quantities have incompatible mathematical axes",
        ))
    }
}
/// Joins first-binding requirements without imposing shape equality or a cast.
pub(crate) fn require(
    kernel: &mut KernelUpdate,
    anchor: &KernelPort,
    ports: &[&KernelPort],
) -> Result<()> {
    for port in ports {
        kernel.require_same_representation(anchor, port)?;
    }
    Ok(())
}
