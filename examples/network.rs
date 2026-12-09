//! A synchronous graph transition composes mathematical topology and a physical law.
use staged_physics::prelude::*;
fn main() -> Result<()> {
    let nodes = Axis::with_labels(["left", "right"])?;
    let mut graph = NeighborGraph::declare(nodes.clone(), [["left", "right"]])?;
    graph.with_initializer(real!([1]))?;
    let mut excited = Tensor::declare([nodes.clone()])?;
    excited.with_initializer(vec![true, false])?;
    let mut thresholds = Tensor::declare([nodes])?;
    thresholds.with_initializer(real!([0.5, 0.5]))?;
    let program =
        UpdatePlan::simultaneous((network_transition(&graph, &thresholds, &mut excited)?,));
    let prepared = program.prepare(&ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    run.execute()?;
    assert_eq!(
        run.observe(&excited)?.native_values::<bool>()?,
        &[false, true]
    );
    let checkpoint = run.checkpoint("two-node-network:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&checkpoint, "two-node-network:v1")?;
    restored.execute()?;
    assert_eq!(
        restored.observe(&excited)?.native_values::<bool>()?,
        &[true, false]
    );
    Ok(())
}
