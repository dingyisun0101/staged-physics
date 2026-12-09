//! Ordered pairwise replacement preserves exact counts and current-state event reads.
#[cfg(not(feature = "cpu"))]
use crate::native::HostWorkspace;
use crate::{
    native::{
        IntegerKind, Real, RealOperation, domain_error, execution_error, integer_kind, lower_real,
        require, with_integer,
    },
    state::CategoricalState,
};
use num_traits::{PrimInt, ToPrimitive};
use staged_math::{
    Result,
    algorithm::categorical::replace_label,
    execution::Update,
    kernel::{KernelBinding, KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    scalar::Representation,
    tensor::{Matrix, Tensor},
};
/// Ordered categorical copying under a source/target-category probability matrix.
/// Pair generation and model-specific target/seed rules remain composable inputs.
pub struct OrderedReplacement;
impl OrderedReplacement {
    /// Declares the event rule without initializing a population or selecting widths.
    pub fn declare() -> Self {
        Self
    }
    /// Describes one ordered batch. Endpoints are explicit zero-based native site
    /// ordinals, shaped `[event, endpoint]`. Draws are `[event]` in `[0,1)`; probabilities
    /// are `[source category, target category]` in `[0,1]`. Later events see earlier changes.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn apply(
        &self,
        state: &mut CategoricalState,
        endpoint_ordinals: &Tensor,
        probabilities: &Matrix,
        uniform_draws: &Tensor,
    ) -> Result<Update> {
        state.validate_schema()?;
        let pairs = endpoint_ordinals.axes();
        if pairs.len() != 2 || pairs[1].len() != 2 || uniform_draws.axes() != &pairs[..1] {
            return Err(domain_error(
                "replacement endpoints require [event, endpoint=2] axes and matching event draws",
            ));
        }
        let categories = state.counts().axes()[0].index_set();
        if probabilities
            .axes()
            .iter()
            .any(|axis| axis.index_set() != categories)
        {
            return Err(domain_error(
                "replacement probability axes must match the complete category domain",
            ));
        }
        let mut kernel = KernelUpdate::declare("ordered count-conserving categorical replacement")?;
        let labels = kernel.read(state.labels());
        let counts = kernel.read(state.counts());
        let pairs = kernel.read(endpoint_ordinals);
        let probabilities = kernel.read(probabilities);
        let draws = kernel.read(uniform_draws);
        let next_labels = kernel.write_result_to(state.labels_mut());
        let next_counts = kernel.write_result_to(state.counts_mut());
        require(&mut kernel, &probabilities, &[&draws])?;
        kernel.require_same_representation(&labels, &next_labels)?;
        kernel.require_same_representation(&counts, &next_counts)?;
        lower_real(
            kernel,
            probabilities.clone(),
            Replacement {
                labels,
                counts,
                pairs,
                probabilities,
                draws,
                next_labels,
                next_counts,
                label_kind: IntegerKind::U8,
                count_kind: IntegerKind::U8,
                pair_kind: IntegerKind::Usize,
            },
        )
    }
}
/// Fixed-ABI event operation; type selection happens before the event loop.
#[derive(Clone)]
struct Replacement {
    labels: KernelPort,
    counts: KernelPort,
    pairs: KernelPort,
    probabilities: KernelPort,
    draws: KernelPort,
    next_labels: KernelPort,
    next_counts: KernelPort,
    label_kind: IntegerKind,
    count_kind: IntegerKind,
    pair_kind: IntegerKind,
}
impl RealOperation for Replacement {
    fn bind(&mut self, binding: &KernelBinding) -> Result<()> {
        self.label_kind = integer_kind(binding.argument(&self.labels)?)?;
        self.count_kind = integer_kind(binding.argument(&self.counts)?)?;
        self.pair_kind = integer_kind(binding.argument(&self.pairs)?)?;
        Ok(())
    }
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        with_integer!(self.label_kind, Label, {
            with_integer!(self.count_kind, Count, {
                self.typed::<R, Label, Count>(inputs, outputs)
            })
        })
    }
}
impl Replacement {
    /// Decodes native endpoint ordinals once into an admitted temporary buffer.
    /// This avoids 12^3 kernel instantiations and any dtype branch inside the event loop.
    fn pairs(
        &self,
        inputs: &KernelInputs<'_>,
    ) -> Result<staged_math::kernel::HostAllocation<Vec<usize>>> {
        with_integer!(self.pair_kind, Endpoint, {
            let values = inputs.read::<Endpoint>(&self.pairs)?;
            let bytes = values
                .len()
                .checked_mul(std::mem::size_of::<usize>())
                .ok_or_else(|| domain_error("replacement endpoint workspace overflow"))?;
            let mut result = inputs
                .context()
                .allocate_host(bytes, || Ok(vec![0_usize; values.len()]))
                .map_err(execution_error)?;
            let output = inputs
                .context()
                .host_mut(&mut result)
                .map_err(execution_error)?;
            for (out, value) in output.iter_mut().zip(values.iter()) {
                *out = value.to_usize().ok_or_else(|| {
                    domain_error("replacement endpoint must fit a nonnegative native site ordinal")
                })?;
            }
            Ok(result)
        })
    }
    /// Labels and counts keep their independent native widths throughout the batch.
    fn typed<R: Real, L: PrimInt + Representation, C: PrimInt + Representation>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let labels = inputs.read::<L>(&self.labels)?;
        let counts = inputs.read::<C>(&self.counts)?;
        let probabilities = inputs.read::<R>(&self.probabilities)?;
        let draws = inputs.read::<R>(&self.draws)?;
        let pairs = self.pairs(inputs)?;
        let pairs = inputs.context().host(&pairs).map_err(execution_error)?;
        let categories = counts.len();
        let bytes = categories
            .checked_mul(2 * std::mem::size_of::<C>())
            .ok_or_else(|| domain_error("replacement count workspace overflow"))?;
        let mut workspace = inputs
            .context()
            .allocate_host(bytes, || {
                Ok((vec![C::zero(); categories], vec![C::zero(); categories]))
            })
            .map_err(execution_error)?;
        let (new_counts, histogram) = inputs
            .context()
            .host_mut(&mut workspace)
            .map_err(execution_error)?;
        for (value, out) in counts.iter().zip(new_counts.iter_mut()) {
            if value < C::zero() {
                return Err(domain_error("category counts must be nonnegative"));
            }
            *out = value;
        }
        for label in labels.iter() {
            let category = label
                .to_usize()
                .filter(|&x| x < categories)
                .ok_or_else(|| {
                    domain_error("site label is outside the complete category domain")
                })?;
            histogram[category] = histogram[category].checked_add(&C::one()).ok_or_else(|| {
                domain_error("category histogram exceeds its count representation")
            })?;
        }
        if histogram != new_counts {
            return Err(domain_error(
                "stored category counts differ from the site-label histogram",
            ));
        }
        if pairs.iter().any(|&x| x >= labels.len()) {
            return Err(domain_error(
                "replacement endpoint is outside the site domain",
            ));
        }
        for probability in probabilities.iter() {
            if probability < R::zero() || probability > R::one() {
                return Err(domain_error("replacement probabilities must lie in [0,1]"));
            }
        }
        for draw in draws.iter() {
            if draw < R::zero() || draw >= R::one() {
                return Err(domain_error("replacement uniform draws must lie in [0,1)"));
            }
        }
        outputs.write(&self.next_labels, |result: &mut [L]| {
            for (out, value) in result.iter_mut().zip(labels.iter()) {
                *out = value;
            }
            for (event, pair) in pairs.as_chunks::<2>().0.iter().enumerate() {
                let source = result[pair[0]];
                let target = result[pair[1]];
                let source_category = source
                    .to_usize()
                    .ok_or_else(|| domain_error("source category is invalid"))?;
                let target_category = target
                    .to_usize()
                    .ok_or_else(|| domain_error("target category is invalid"))?;
                if source == target {
                    continue;
                }
                let probability =
                    probabilities.get(source_category * categories + target_category)?;
                if probability >= R::one()
                    || (probability > R::zero() && draws.get(event)? < probability)
                {
                    replace_label(&mut result[pair[1]], source, new_counts)
                        .map_err(|error| domain_error(error.to_string()))?;
                }
            }
            Ok(())
        })?;
        outputs.write(&self.next_counts, |result: &mut [C]| {
            result.copy_from_slice(new_counts);
            Ok(())
        })
    }
}
