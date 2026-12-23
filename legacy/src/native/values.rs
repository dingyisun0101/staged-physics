//! Layout specialization shared by physical loops, without allocating or casting.
use staged_math::{Error, ErrorKind, Result, kernel::KernelValues, scalar::Representation};
/// Private layout specialization; it neither allocates nor casts an input.
pub(crate) trait Values<R: Representation> {
    /// Number of logical entries, including any implicit sparse values.
    fn logical_len(&self) -> usize;
    /// Reads a checked native ordinal without allocating or changing the ABI.
    fn get(&self, ordinal: usize) -> Result<R>;
    /// Borrows the existing contiguous source, without packing a logical view.
    fn contiguous_values(&self) -> Option<&[R]> {
        None
    }
    /// Fills an already admitted workspace in logical order. Dense inputs use a
    /// native block copy; views and implicit sparse values retain checked reads.
    fn copy_to(&self, destination: &mut [R]) -> Result<()> {
        if destination.len() != self.logical_len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "workspace shape differs from source",
            ));
        }
        for (ordinal, value) in destination.iter_mut().enumerate() {
            *value = self.get(ordinal)?;
        }
        Ok(())
    }
}
impl<R: Representation> Values<R> for &[R] {
    #[inline]
    fn contiguous_values(&self) -> Option<&[R]> {
        Some(self)
    }
    #[inline]
    fn logical_len(&self) -> usize {
        self.len()
    }
    #[inline]
    fn get(&self, ordinal: usize) -> Result<R> {
        <[R]>::get(self, ordinal).copied().ok_or_else(|| {
            Error::new(
                ErrorKind::Indices,
                "native ordinal exceeds its declared shape",
            )
        })
    }
    #[inline]
    fn copy_to(&self, destination: &mut [R]) -> Result<()> {
        if destination.len() != self.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "workspace shape differs from source",
            ));
        }
        destination.copy_from_slice(self);
        Ok(())
    }
}
impl<R: Representation> Values<R> for &KernelValues<'_, R> {
    #[inline]
    fn contiguous_values(&self) -> Option<&[R]> {
        KernelValues::contiguous_values(self)
    }
    #[inline]
    fn logical_len(&self) -> usize {
        self.len()
    }
    #[inline]
    fn get(&self, ordinal: usize) -> Result<R> {
        KernelValues::get(self, ordinal)
    }
}
