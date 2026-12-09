//! Per-run derived facts for ordered native endpoint slots, never numerical authority.
#[cfg(not(feature = "cpu"))]
use super::HostWorkspace;
use super::{domain_error, execution_error};
use staged_math::{
    Result,
    kernel::{HostAllocation, KernelContext},
    scalar::Representation,
};
use std::any::Any;

/// A validated active-slot superset. Deletions preserve uniqueness; new/changed
/// active pairs must pass full validation before the cache can describe them.
pub(crate) struct PairValidation {
    pairs: Vec<[usize; 2]>,
    active: Vec<bool>,
    /// Optional exact native snapshot; its payload has its own admission lease.
    native: Option<Box<dyn Any + Send + Sync>>,
}
impl PairValidation {
    /// Admitted payload bytes, including the small cache descriptor and alignment.
    fn bytes(slots: usize) -> Result<usize> {
        slots
            .checked_mul(size_of::<[usize; 2]>() + size_of::<bool>())
            .and_then(|bytes| {
                bytes.checked_add(size_of::<Self>() + size_of::<HostAllocation<Vec<u8>>>() + 64)
            })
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
            native: None,
        }
    }
    /// Compares current native inputs exactly before reusing their proof. Deletions
    /// preserve the validated superset; a new activation or endpoint edit falls
    /// through full logical validation. No hash or user-maintained revision is used.
    pub(crate) fn check_native<E: Representation + Eq>(
        &mut self,
        context: &KernelContext<'_>,
        endpoints: &[E],
        active: &[bool],
        pair_at: impl FnMut(usize) -> Result<Option<[usize; 2]>>,
    ) -> Result<()> {
        let slots = self.pairs.len();
        if active.len() != slots || slots.checked_mul(2) != Some(endpoints.len()) {
            return Err(domain_error(
                "native endpoint snapshot disagrees with fixed slot axes",
            ));
        }
        if let Some(previous) = self
            .native
            .as_ref()
            .and_then(|previous| previous.downcast_ref::<HostAllocation<Vec<E>>>())
            && context.host(previous).map_err(execution_error)?.as_slice() == endpoints
            && (active == self.active
                || active
                    .iter()
                    .zip(&self.active)
                    .all(|(&current, &previous)| !current || previous))
        {
            return Ok(());
        }
        self.check_logical(context, slots, pair_at)?;
        if let Some(previous) = self
            .native
            .as_mut()
            .and_then(|previous| previous.downcast_mut::<HostAllocation<Vec<E>>>())
        {
            context
                .host_mut(previous)
                .map_err(execution_error)?
                .copy_from_slice(endpoints);
        } else if let Some(bytes) = endpoints.len().checked_mul(size_of::<E>()) {
            // Only an optional snapshot reservation can fail here: the initializer
            // is infallible and full validation has already succeeded. If it is
            // not admitted, retain the checked logical path without this cache.
            self.native = None;
            if let Ok(mut snapshot) = context.allocate_host(bytes, || Ok(Vec::<E>::new())) {
                let values = context.host_mut(&mut snapshot).map_err(execution_error)?;
                if values.try_reserve_exact(endpoints.len()).is_ok() {
                    values.extend_from_slice(endpoints);
                    self.native = Some(Box::new(snapshot));
                }
            }
        }
        // The refreshed native snapshot includes inactive slots as well. Narrow
        // its active proof to the current flags, so editing an inactive endpoint
        // can never authorize a subsequent activation with an old slot's pair.
        self.active.copy_from_slice(active);
        Ok(())
    }
    /// Reads only current source values. A cache hit proves every active slot is
    /// an unchanged member of a previously canonical, unique set. It never supplies
    /// stale endpoints to the algorithm or changes its traversal.
    pub(crate) fn check(
        &mut self,
        context: &KernelContext<'_>,
        slots: usize,
        pair_at: impl FnMut(usize) -> Result<Option<[usize; 2]>>,
    ) -> Result<()> {
        self.native = None;
        self.check_logical(context, slots, pair_at)
    }
    /// Reads the current guarded source and establishes its canonical unique set.
    fn check_logical(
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
    /// Returns an execution address proved equal to the current source. Call only
    /// for an active slot after this invocation's successful check, while its
    /// input guards remain held. The cache is derived, never numerical authority.
    #[inline]
    pub(crate) fn validated_pair(&self, slot: usize) -> Result<[usize; 2]> {
        self.pairs
            .get(slot)
            .copied()
            .ok_or_else(|| domain_error("validated endpoint slot exceeds fixed axes"))
    }
}

/// A declined optional snapshot must retain the original checked algorithm.
#[cfg(all(test, feature = "cpu"))]
#[test]
fn native_snapshot_admission_is_optional() -> Result<()> {
    use staged_math::{
        domain::{Axis, Boolean},
        execution::{CpuResources, ExecutionContext, UpdatePlan},
        kernel::{KernelInputs, KernelOutputs, KernelUpdate, PreparedKernel},
        scalar::Scalar,
        tensor::Tensor,
    };
    // Canonical inputs occupy 100 bytes. The budget admits the cache and its
    // 48-byte sorting workspace, but excludes the 96-byte u128 snapshot.
    let limit = 100 + PairValidation::bytes(3)? + 48 + 8;
    let context = ExecutionContext::builder()
        .cpu_resources(CpuResources::process()?.with_memory_limit(limit))
        .build()?;
    let mut endpoints = Tensor::declare([Axis::with_length(3)?, Axis::with_length(2)?])?
        .with_representation::<u128>()?;
    endpoints.with_initializer(vec![0_u128, 1, 0, 2, 1, 2])?;
    let mut active = Tensor::declare([Axis::with_length(3)?])?.with_domain::<Boolean>()?;
    active.with_initializer(vec![true; 3])?;
    let mut accepted = Scalar::declare()?.with_domain::<Boolean>()?;
    accepted.with_initializer(false)?;
    let mut kernel = KernelUpdate::declare("optional native proof cache")?;
    let endpoint_port = kernel.read(&endpoints);
    let active_port = kernel.read(&active);
    let result = kernel.write_result_to(&mut accepted);
    let update = kernel.with_implementation(move |_| {
        let ports = (endpoint_port.clone(), active_port.clone(), result.clone());
        Ok(PreparedKernel::new(move |initial| {
            let mut cache = PairValidation::allocate(initial.context(), 3)?;
            let (endpoint_port, active_port, result) = ports.clone();
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    let endpoints = inputs.read::<u128>(&endpoint_port)?;
                    let active = inputs.read::<bool>(&active_port)?;
                    let endpoints = endpoints.contiguous_values().expect("dense test fixture");
                    let active = active.contiguous_values().expect("dense test fixture");
                    let cache = inputs
                        .context()
                        .host_mut(&mut cache)
                        .map_err(execution_error)?;
                    cache.check_native(inputs.context(), endpoints, active, |slot| {
                        Ok(active[slot].then(|| {
                            [
                                usize::try_from(endpoints[slot * 2]).expect("fixture endpoint"),
                                usize::try_from(endpoints[slot * 2 + 1]).expect("fixture endpoint"),
                            ]
                        }))
                    })?;
                    assert!(
                        cache.native.is_none(),
                        "optional snapshot unexpectedly admitted"
                    );
                    outputs.write(&result, |values: &mut [bool]| {
                        values[0] = true;
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let mut run = UpdatePlan::ordered((update,))
        .prepare(&context)?
        .instantiate()?;
    for _ in 0..2 {
        run.execute()?;
    }
    assert!(run.observe(&accepted)?.native_value::<bool>()?);
    assert!(context.report().cpu_resident_bytes <= limit);
    Ok(())
}
