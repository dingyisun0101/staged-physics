//! Per-run derived facts for ordered native endpoint slots, never numerical authority.
#[cfg(not(feature = "cpu"))]
use super::HostWorkspace;
use super::{domain_error, execution_error};
use staged_math::{
    Result,
    kernel::{HostAllocation, KernelContext},
};

/// A validated active-slot superset. Deletions preserve uniqueness; new/changed
/// active pairs must pass full validation before the cache can describe them.
pub(crate) struct PairValidation {
    pairs: Vec<[usize; 2]>,
    active: Vec<bool>,
}
impl PairValidation {
    /// Admitted payload bytes, including the small cache descriptor and alignment.
    fn bytes(slots: usize) -> Result<usize> {
        slots
            .checked_mul(size_of::<[usize; 2]>() + size_of::<bool>())
            .and_then(|bytes| bytes.checked_add(size_of::<Self>() + 64))
            .ok_or_else(|| domain_error("pair validation cache size overflow"))
    }
    /// Allocates a fresh cache through the existing kernel admission scope.
    pub(crate) fn allocate(
        context: &KernelContext<'_>,
        slots: usize,
    ) -> Result<HostAllocation<Self>> {
        context
            .allocate_host(Self::bytes(slots)?, || Ok(Self::new(slots)))
            .map_err(execution_error)
    }
    /// Starts with no validated active pair; an empty topology is vacuously valid.
    fn new(slots: usize) -> Self {
        Self {
            pairs: vec![[0; 2]; slots],
            active: vec![false; slots],
        }
    }
    /// Reads only current source values. A cache hit proves every active slot is
    /// an unchanged member of a previously canonical, unique set. It never supplies
    /// endpoints to the force/remodeling algorithm or changes their traversal.
    pub(crate) fn check(
        &mut self,
        context: &KernelContext<'_>,
        slots: usize,
        mut pair_at: impl FnMut(usize) -> Result<Option<[usize; 2]>>,
    ) -> Result<()> {
        if self.pairs.len() != slots {
            return Err(domain_error(
                "pair validation cache disagrees with fixed slot axes",
            ));
        }
        let mut known = true;
        for slot in 0..slots {
            if let Some(pair) = pair_at(slot)?
                && (!self.active[slot] || self.pairs[slot] != pair)
            {
                known = false;
                break;
            }
        }
        if known {
            return Ok(());
        }
        let bytes = slots
            .checked_mul(size_of::<[usize; 2]>())
            .ok_or_else(|| domain_error("pair validation workspace size overflow"))?;
        let mut work = context
            .allocate_host(bytes, || Ok(Vec::<[usize; 2]>::with_capacity(slots)))
            .map_err(execution_error)?;
        let sorted = context.host_mut(&mut work).map_err(execution_error)?;
        for slot in 0..slots {
            if let Some(pair) = pair_at(slot)? {
                if pair[0] >= pair[1] {
                    return Err(domain_error(
                        "active endpoints must be canonical non-self pairs",
                    ));
                }
                sorted.push(pair);
            }
        }
        sorted.sort_unstable();
        if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(domain_error("duplicate active connection"));
        }
        for slot in 0..slots {
            self.active[slot] = if let Some(pair) = pair_at(slot)? {
                self.pairs[slot] = pair;
                true
            } else {
                false
            };
        }
        Ok(())
    }
}
