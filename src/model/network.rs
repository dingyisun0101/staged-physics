//! Reuses the mathematical graph reduction and the physical threshold transition.
use crate::interaction::ThresholdDynamics;
use staged_math::{
    MathematicalOperations, NewObject, Result, execution::Update, structure::NeighborGraph,
    tensor::Tensor,
};
/// Describes one synchronous total-degree-normalized threshold transition.
/// Isolated nodes have influence zero; equality remains inactive. Node indices,
/// edge order and prefix rounding are owned by the mathematical graph provider.
///
/// Returns a deferred effect. Numerical state changes only when the composed run executes.
pub fn network_transition(
    graph: &NeighborGraph,
    thresholds: &Tensor,
    active: &mut Tensor,
) -> Result<Update> {
    let influence = graph
        .degree_normalized_selected_neighborhood_summation(&*active)
        .write_result_to(NewObject)?;
    ThresholdDynamics::declare().advance(&influence, thresholds, active)
}
