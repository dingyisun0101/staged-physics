//! A categorical sweep and a synchronous Boolean update share one execution context.
use staged_physics::{
    Result,
    compute::{ExecutionContext, Program},
    discrete::{CategoricalState, NeighborGraph, Reduction, ThresholdDynamics},
};

fn main() -> Result<()> {
    let context = ExecutionContext::declare();
    let mut sites = CategoricalState::<u8, u32>::new([2, 2], 2)?;
    let step = sites.transition(|population, sweep| {
        let i = (sweep % 4) as usize;
        let neighbor = population.labels()[(i + 1) % 4];
        population.replace(i, neighbor)?;
        Ok(())
    })?;
    let plan = Program::declare().transition(step).prepare(&context)?;
    let mut run = plan.instantiate(sites.inputs(vec![0, 1, 1, 0], 0)?)?;
    run.execute()?;
    assert_eq!(run.observe(&sites.counts()?)?, [1, 3]);
    assert_eq!(run.observe(&sites.changes())?, 1);

    let graph = NeighborGraph::new(2, &[(0, 1, 1.0f64)]).expect("valid pair");
    let mut nodes = ThresholdDynamics::new(graph, Reduction::DegreeMean)?;
    let plan = Program::declare()
        .transition(nodes.transition()?)
        .prepare(&context)?;
    let mut run = plan.instantiate(nodes.inputs(vec![true, false], vec![0.5, 0.5])?)?;
    run.execute()?;
    assert_eq!(run.observe(nodes.active())?, [false, true]);
    Ok(())
}
