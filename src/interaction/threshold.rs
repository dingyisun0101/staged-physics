//! Strict threshold dynamics are independent of how an influence field is computed.
use crate::native::{Real, RealOperation, lower_real, require, same_axes};
use staged_math::{
    Result,
    execution::Update,
    kernel::{KernelInputs, KernelOutputs, KernelPort, KernelUpdate},
    tensor::Tensor,
};
/// Simultaneous binary transition: next = influence > threshold, including ties false.
pub struct ThresholdDynamics;
impl ThresholdDynamics {
    /// Declares the strict transition law without choosing a representation.
    pub fn declare() -> Self {
        Self
    }
    /// Describes a same-start Boolean field update, with exact strict comparison.
    /// Influence normalization and isolated-node policy belong to the supplying model.
    ///
    /// Returns a deferred effect. Numerical state changes only when the composed run executes.
    pub fn advance(
        &self,
        influence: &Tensor,
        thresholds: &Tensor,
        active: &mut Tensor,
    ) -> Result<Update> {
        same_axes(influence.axes(), thresholds.axes())?;
        same_axes(influence.axes(), active.axes())?;
        let mut kernel = KernelUpdate::declare("strict simultaneous activation threshold")?;
        let influence = kernel.read(influence);
        let thresholds = kernel.read(thresholds);
        let result = kernel.write_result_to(active);
        require(&mut kernel, &influence, &[&thresholds])?;
        lower_real(
            kernel,
            influence.clone(),
            Threshold {
                influence,
                thresholds,
                result,
            },
        )
    }
}
/// Specialized Real comparisons; Boolean outputs never pass through a numeric cast.
#[derive(Clone)]
struct Threshold {
    influence: KernelPort,
    thresholds: KernelPort,
    result: KernelPort,
}
impl RealOperation for Threshold {
    fn apply<R: Real>(
        &self,
        inputs: &KernelInputs<'_>,
        outputs: &mut KernelOutputs<'_>,
    ) -> Result<()> {
        let influence = inputs.read::<R>(&self.influence)?;
        let thresholds = inputs.read::<R>(&self.thresholds)?;
        outputs.write(&self.result, |result: &mut [bool]| {
            // Select the layout once. Ordinary dense fields expose native slices;
            // strided/sparse fields retain the same logical comparison algorithm.
            if let (Some(influence), Some(thresholds)) = (
                influence.contiguous_values(),
                thresholds.contiguous_values(),
            ) {
                compare(
                    result,
                    influence.iter().copied(),
                    thresholds.iter().copied(),
                );
            } else {
                compare(result, influence.iter(), thresholds.iter());
            }
            Ok(())
        })
    }
}

/// One mathematical comparison shared by native slices and logical layout cursors.
fn compare<R: Real>(
    result: &mut [bool],
    influence: impl Iterator<Item = R>,
    thresholds: impl Iterator<Item = R>,
) {
    for ((out, value), threshold) in result.iter_mut().zip(influence).zip(thresholds) {
        *out = value > threshold;
    }
}
