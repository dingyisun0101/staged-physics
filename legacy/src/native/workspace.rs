//! Definition-only builds must compile without enabling CPU allocation machinery.
use staged_math::{
    Error, ErrorKind, Result,
    kernel::{HostAllocation, KernelContext},
};
/// The CPU backend supplies an inherent method of this name. Without that feature,
/// this private capability stub permits metadata-only physical definitions to compile.
/// It never runs an initializer, reserves memory or simulates a backend.
pub(crate) trait HostWorkspace {
    /// Reports the missing CPU execution capability before invoking the producer.
    fn allocate_host<T>(
        &self,
        bytes: usize,
        initialize: impl FnOnce() -> Result<T>,
    ) -> Result<HostAllocation<T>>;
}
impl HostWorkspace for KernelContext<'_> {
    fn allocate_host<T>(
        &self,
        _bytes: usize,
        _initialize: impl FnOnce() -> Result<T>,
    ) -> Result<HostAllocation<T>> {
        Err(Error::new(
            ErrorKind::Unsupported,
            "native physical workspace requires the cpu feature",
        ))
    }
}
