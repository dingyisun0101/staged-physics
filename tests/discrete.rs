//! Independent host checks for synchronous and ordered model steps.
#![cfg(feature = "discrete")]

use staged_physics::{
    Error, Result,
    compute::{ExecutionContext, Workspace},
    discrete::{CategoricalState, NeighborGraph, Reduction, ThresholdDynamics},
    math::discrete::WeightedIndex,
};

#[test]
fn strict_degree_mean_includes_inactive_neighbors_and_isolates() -> Result<()> {
    let edges = [(0, 1, 1.0f32), (0, 2, 1.0)];
    let graph = NeighborGraph::new(4, &edges).unwrap();
    let mut system =
        ThresholdDynamics::resolve(crate::resolved::single(), graph, Reduction::DegreeMean)?;
    let plan = crate::resolved::single()
        .program()
        .transition(system.transition()?)
        .prepare(&ExecutionContext::declare())?;
    let initial = vec![true, true, false, true];
    assert!(system.inputs(initial.clone(), vec![f32::NAN; 4]).is_err());
    assert!(system.inputs(initial.clone(), vec![0.; 3]).is_err());
    let mut run = plan.instantiate(system.inputs(initial, vec![0.5, 0.5, 0.5, 0.])?)?;
    assert_eq!(run.observe(system.influence())?, [0.5, 1., 1., 0.]);
    for (expected, y) in [
        ([false, true, true, false], [1., 0., 0., 0.]),
        ([true, false, false, false], [0., 1., 1., 0.]),
        ([false, true, true, false], [1., 0., 0., 0.]),
    ] {
        run.execute()?;
        assert_eq!(run.observe(system.active())?, expected);
        assert_eq!(run.observe(system.influence())?, y);
    }
    Ok(())
}

#[test]
fn overflowing_sum_publishes_neither_field() -> Result<()> {
    let graph = NeighborGraph::new(3, &[(0, 1, f64::MAX), (0, 2, f64::MAX)]).unwrap();
    let mut system = ThresholdDynamics::resolve(crate::resolved::double(), graph, Reduction::Sum)?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(system.transition()?)
        .prepare(&ExecutionContext::declare())?;
    let mut run = plan.instantiate(system.inputs(vec![true, false, false], vec![0.; 3])?)?;
    assert!(run.execute().is_err());
    assert_eq!(run.observe(system.active())?, [true, false, false]);
    assert_eq!(run.observe(system.influence())?, [0., f64::MAX, f64::MAX]);
    Ok(())
}

#[test]
fn repeated_replacements_are_counted_and_errors_roll_back_the_sweep() -> Result<()> {
    let mut state = CategoricalState::<u8, u16>::resolve(crate::resolved::manifest(), [2, 2], 3)?;
    let changes = state.changes();
    let counts = state.counts()?;
    let step = state.transition(|p, sweep| {
        assert_eq!(p.counts(), [2, 1, 1]);
        assert!(p.replace(0, 0)?.is_none());
        let change = p.replace(0, 1)?.unwrap();
        assert_eq!((change.previous, change.current), (0, 1));
        assert_eq!(p.labels(), [1, 1, 0, 2]);
        assert_eq!(p.counts(), [1, 2, 1]);
        if sweep == 13 {
            p.replace(0, 3)?;
        }
        p.replace(0, 0)?;
        assert_eq!(p.changes(), 2);
        Ok(())
    })?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut run = plan.instantiate(state.inputs(vec![0, 1, 0, 2], 12)?)?;
    assert_eq!(run.observe(&changes)?, 0);
    run.execute()?;
    assert!(run.execute().is_err());
    assert_eq!(run.observe(&changes)?, 2);
    assert_eq!(run.observe(&counts)?, [2, 1, 1]);
    assert_eq!(run.observe(state.labels())?, [0, 1, 0, 2]);
    assert_eq!(run.observe(state.clock())?, [13]);
    Ok(())
}

#[test]
fn derive_weighted_scratch_on_each_sweep_and_after_restore() -> Result<()> {
    let mut state = CategoricalState::<u8, u32>::resolve(crate::resolved::manifest(), [3], 2)?;
    let counts = state.counts()?;
    let order = crate::resolved::manifest().field(
        staged_physics::math::integers(crate::resolved::manifest(), staged_physics::math::U32),
        [],
    )?;
    let workspace = Workspace::new(5 * size_of::<u32>(), || {
        Ok(WeightedIndex::new(&[0u32; 2]).unwrap())
    });
    let step = state.transition_with(&order, workspace, |p, sweep, rank, _, index| {
        index.rebuild(p.counts()).unwrap();
        let selected = index.select(rank[0]).unwrap();
        let site = p
            .labels()
            .iter()
            .position(|&v| v as usize == selected)
            .unwrap();
        assert_eq!(sweep, if selected == 0 { 0 } else { 1 });
        p.replace(site, 1 - selected as u8)?;
        Ok(())
    })?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut inputs = state.inputs(vec![0, 0, 1], 0)?;
    inputs.bind_shaped(&order, [], [1])?;
    let mut run = plan.instantiate(inputs)?;
    let start = run.checkpoint()?;
    for _ in 0..2 {
        run.execute()?;
        assert_eq!(run.observe(&counts)?, [1, 2]);
        run.execute()?;
        assert_eq!(run.observe(&counts)?, [2, 1]);
        run.restore(&start)?;
        assert_eq!(run.observe(state.clock())?, [0]);
    }
    Ok(())
}

#[test]
fn invalid_widths_bad_labels_and_counter_overflow_are_rejected() -> Result<()> {
    assert!(CategoricalState::<u8, u32>::resolve(crate::resolved::manifest(), [1], 257).is_err());
    assert!(CategoricalState::<u8, u8>::resolve(crate::resolved::manifest(), [256], 1).is_err());
    assert!(CategoricalState::<u8, u32>::resolve(crate::resolved::manifest(), [0], 1).is_err());
    let mut state = CategoricalState::<u8, u8>::resolve(crate::resolved::manifest(), [1], 2)?;
    assert!(state.inputs(vec![2], 0).is_err());
    let step = state.transition(|p, _| {
        for i in 0..256 {
            p.replace(0, 1 - (i % 2) as u8)?;
        }
        Ok(())
    })?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    for (sweep, why) in [
        (0, "replacement count overflow"),
        (u64::MAX, "sweep overflow"),
    ] {
        let mut run = plan.instantiate(state.inputs(vec![0], sweep)?)?;
        assert!(
            matches!(run.execute(), Err(Error::Execution { cause, completed_steps: 0, .. }) if *cause == Error::Kernel(why))
        );
        assert_eq!(run.observe(state.labels())?, [0]);
        assert_eq!(run.observe(state.clock())?, [sweep]);
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
