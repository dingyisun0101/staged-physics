//! Exact ordered categorical events and simultaneous graph transitions.
#![cfg(all(feature = "cpu", any(feature = "categorical", feature = "networks")))]
use staged_physics::prelude::*;

#[cfg(feature = "categorical")]
#[test]
fn ordered_events_see_prior_changes_and_keep_minimal_independent_widths() -> Result<()> {
    let sites = Axis::with_length(300)?.with_name("site")?;
    let categories = Axis::with_length(2)?;
    let mut state = CategoricalState::declare([sites], categories.clone())?;
    let mut labels = vec![0_u8; 300];
    labels[1] = 1;
    labels[2] = 1;
    state.labels_mut().with_initializer(labels)?;
    state.counts_mut().with_initializer(vec![298_u16, 2])?;
    let events = Axis::with_length(2)?.with_name("event")?;
    let mut pairs = Tensor::declare([events.clone(), Axis::with_length(2)?])?
        .with_integer_bounds(IntegerBounds::inclusive(0_u16..=299)?)?;
    pairs.with_initializer(vec![0_u16, 1, 1, 2])?;
    let mut probabilities = Matrix::declare(categories.clone(), categories)?;
    probabilities.with_initializer(real!([[0, 1], [1, 0]]))?;
    let mut draws = Tensor::declare([events])?;
    draws.with_initializer(real!([0.25, 0.25]))?;
    let program = UpdatePlan::ordered((OrderedReplacement::declare().apply(
        &mut state,
        &pairs,
        &probabilities,
        &draws,
    )?,));
    let prepared = program.prepare(&ExecutionContext::cpu()?)?;
    assert_eq!(prepared.representation_of(state.labels())?, "u8");
    assert_eq!(prepared.representation_of(state.counts())?, "u16");
    let mut run = prepared.instantiate()?;
    run.execute()?;
    assert_eq!(
        run.observe(state.counts())?.native_values::<u16>()?,
        &[300, 0]
    );
    assert!(
        run.observe(state.labels())?
            .native_values::<u8>()?
            .iter()
            .all(|&x| x == 0)
    );
    let saved = run.checkpoint("ordered-cascade:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&saved, "ordered-cascade:v1")?;
    restored.execute()?;
    assert_eq!(
        restored.observe(state.counts())?.native_values::<u16>()?,
        &[300, 0]
    );
    Ok(())
}

#[cfg(feature = "categorical")]
#[test]
fn categorical_supports_every_integer_abi_without_a_float_bridge() -> Result<()> {
    macro_rules! check {
        ($label:ty,$count:ty,$endpoint:ty) => {{
            let mut state =
                CategoricalState::declare([Axis::with_length(3)?], Axis::with_length(2)?)?;
            let label_object = state.labels().clone().with_representation::<$label>()?;
            *state.labels_mut() = label_object;
            let count_object = state.counts().clone().with_representation::<$count>()?;
            *state.counts_mut() = count_object;
            state
                .labels_mut()
                .with_initializer(vec![0 as $label, 1 as $label, 1 as $label])?;
            state
                .counts_mut()
                .with_initializer(vec![1 as $count, 2 as $count])?;
            let events = Axis::with_length(2)?;
            let mut pairs = Tensor::declare([events.clone(), Axis::with_length(2)?])?
                .with_representation::<$endpoint>()?;
            pairs.with_initializer(vec![
                0 as $endpoint,
                1 as $endpoint,
                1 as $endpoint,
                2 as $endpoint,
            ])?;
            let mut probabilities = Matrix::declare(Axis::with_length(2)?, Axis::with_length(2)?)?;
            probabilities.with_initializer(real!([[0, 1], [1, 0]]))?;
            let mut draws = Tensor::declare([events])?;
            draws.with_initializer(real!([0, 0]))?;
            let mut plan = UpdatePlan::ordered((OrderedReplacement::declare().apply(
                &mut state,
                &pairs,
                &probabilities,
                &draws,
            )?,));
            plan.materialize(&ExecutionContext::cpu()?)?;
            plan.execute()?;
            assert_eq!(
                state.counts().observe()?.native_values::<$count>()?,
                &[3 as $count, 0 as $count]
            );
        }};
    }
    check!(i8, u128, u64);
    check!(i16, u64, u32);
    check!(i32, u32, u16);
    check!(i64, u16, u8);
    check!(i128, u8, usize);
    check!(isize, usize, u128);
    check!(u8, i128, i64);
    check!(u16, i64, i32);
    check!(u32, i32, i16);
    check!(u64, i16, i8);
    check!(u128, i8, isize);
    check!(usize, isize, i128);
    Ok(())
}

#[cfg(feature = "categorical")]
#[test]
fn invalid_histograms_probabilities_and_endpoints_fail_explicitly() -> Result<()> {
    for problem in 0..3 {
        let mut state = CategoricalState::declare([Axis::with_length(2)?], Axis::with_length(2)?)?;
        state.labels_mut().with_initializer(vec![0_u8, 1])?;
        state.counts_mut().with_initializer(if problem == 0 {
            vec![2_u8, 0]
        } else {
            vec![1_u8, 1]
        })?;
        let events = Axis::with_length(1)?;
        let mut pairs = Tensor::declare([events.clone(), Axis::with_length(2)?])?
            .with_representation::<u8>()?;
        pairs.with_initializer(if problem == 2 {
            vec![0_u8, 9]
        } else {
            vec![0_u8, 1]
        })?;
        let mut probabilities = Matrix::declare(Axis::with_length(2)?, Axis::with_length(2)?)?;
        probabilities.with_initializer(if problem == 1 {
            vec![0_f32, 2.0, 1.0, 0.0]
        } else {
            vec![0_f32, 1.0, 1.0, 0.0]
        })?;
        let mut draws = Tensor::declare([events])?;
        draws.with_initializer(real!([0]))?;
        let mut run = UpdatePlan::ordered((OrderedReplacement::declare().apply(
            &mut state,
            &pairs,
            &probabilities,
            &draws,
        )?,))
        .prepare(&ExecutionContext::cpu()?)?
        .instantiate()?;
        let error = run.execute().unwrap_err().to_string();
        assert!(
            error.contains(["histogram", "probabilities", "endpoint"][problem]),
            "{error}"
        );
        assert!(run.execute().is_err());
    }
    Ok(())
}

#[cfg(feature = "networks")]
#[test]
fn strict_threshold_ties_and_isolates_preserve_fandong_semantics() -> Result<()> {
    let nodes = Axis::with_length(4)?;
    let mut graph = NeighborGraph::declare(nodes.clone(), [[1_i32, 2], [2, 3]])?;
    graph.with_initializer(real!([1, 1]))?;
    let mut active = Tensor::declare([nodes.clone()])?;
    active.with_initializer(vec![true, false, true, true])?;
    let mut threshold = Tensor::declare([nodes])?;
    threshold.with_initializer(real!([0, 1, 0, 0]))?;
    let mut program =
        UpdatePlan::simultaneous((network_transition(&graph, &threshold, &mut active)?,));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    // Node 2 sees total-degree mean 1, equals its threshold, and stays false.
    assert_eq!(
        active.observe()?.native_values::<bool>()?,
        &[false, false, false, false]
    );
    Ok(())
}

#[cfg(feature = "networks")]
#[test]
fn exact_ising_energy_and_overflow_are_checked() -> Result<()> {
    let nodes = Axis::with_length(2)?;
    let edges = Axis::with_length(1)?;
    let mut spins = Tensor::declare([nodes.clone()])?.with_representation::<i8>()?;
    spins.with_initializer(vec![1_i8, -1])?;
    let mut fields = Tensor::declare([nodes])?.with_representation::<i64>()?;
    fields.with_initializer(vec![2_i64, -3])?;
    let mut pairs =
        Tensor::declare([edges.clone(), Axis::with_length(2)?])?.with_representation::<u8>()?;
    pairs.with_initializer(vec![0_u8, 1])?;
    let mut couplings = Tensor::declare([edges])?.with_representation::<i64>()?;
    couplings.with_initializer(vec![4_i64])?;
    let mut energy = Scalar::declare()?.with_representation::<i64>()?;
    energy.with_initializer(0_i64)?;
    let mut program = UpdatePlan::ordered((IsingEnergy::declare().evaluate(
        &spins,
        &pairs,
        &couplings,
        &fields,
        &mut energy,
    )?,));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(energy.observe()?.native_value::<i64>()?, -1);
    Ok(())
}

#[cfg(feature = "networks")]
#[test]
fn network_two_cycle_is_simultaneous_and_checkpoint_reproducible() -> Result<()> {
    let nodes = Axis::with_length(2)?;
    let mut graph = NeighborGraph::declare(nodes.clone(), [[1_i32, 2]])?;
    graph.with_initializer(real!([1]))?;
    let mut active = Tensor::declare([nodes.clone()])?;
    active.with_initializer(vec![true, false])?;
    let mut threshold = Tensor::declare([nodes])?;
    threshold.with_initializer(real!([0.5, 0.5]))?;
    let program = UpdatePlan::ordered((network_transition(&graph, &threshold, &mut active)?,));
    let prepared = program.prepare(&ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    run.execute()?;
    assert_eq!(
        run.observe(&active)?.native_values::<bool>()?,
        &[false, true]
    );
    let saved = run.checkpoint("two-cycle:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&saved, "two-cycle:v1")?;
    restored.execute()?;
    run.execute()?;
    assert_eq!(
        run.observe(&active)?.native_values::<bool>()?,
        &[true, false]
    );
    assert_eq!(
        restored.observe(&active)?.native_values::<bool>()?,
        &[true, false]
    );
    Ok(())
}

#[cfg(feature = "networks")]
#[test]
fn ising_observable_accepts_all_integer_widths_and_reports_exact_overflow() -> Result<()> {
    macro_rules! check {
        ($native:ty) => {{
            let nodes = Axis::with_length(2)?;
            let edges = Axis::with_length(1)?;
            let mut spins = Tensor::declare([nodes.clone()])?
                .with_integer_bounds(IntegerBounds::inclusive(-1_i8..=1)?)?;
            spins.with_initializer(vec![1_i8, -1])?;
            let mut fields = Tensor::declare([nodes])?.with_representation::<$native>()?;
            fields.with_initializer(vec![2 as $native, 3 as $native])?;
            let mut pairs = Tensor::declare([edges.clone(), Axis::with_length(2)?])?
                .with_integer_bounds(IntegerBounds::inclusive(0_u8..=1)?)?;
            pairs.with_initializer(vec![0_u8, 1])?;
            let mut couplings = Tensor::declare([edges])?.with_representation::<$native>()?;
            couplings.with_initializer(vec![4 as $native])?;
            let mut energy = Scalar::declare()?.with_representation::<$native>()?;
            energy.with_initializer(0 as $native)?;
            let mut program = UpdatePlan::ordered((IsingEnergy::declare().evaluate(
                &spins,
                &pairs,
                &couplings,
                &fields,
                &mut energy,
            )?,));
            program.materialize(&ExecutionContext::cpu()?)?;
            program.execute()?;
            assert_eq!(energy.observe()?.native_value::<$native>()?, 5 as $native);
        }};
    }
    check!(i8);
    check!(i16);
    check!(i32);
    check!(i64);
    check!(i128);
    check!(isize);
    check!(u8);
    check!(u16);
    check!(u32);
    check!(u64);
    check!(u128);
    check!(usize);
    let nodes = Axis::with_length(1)?;
    let edges = Axis::with_length(0)?;
    let mut spins = Tensor::declare([nodes.clone()])?.with_representation::<i8>()?;
    spins.with_initializer(vec![-1_i8])?;
    let mut fields = Tensor::declare([nodes])?.with_representation::<i128>()?;
    fields.with_initializer(vec![i128::MIN])?;
    let mut pairs =
        Tensor::declare([edges.clone(), Axis::with_length(2)?])?.with_representation::<u8>()?;
    pairs.with_initializer(Vec::<u8>::new())?;
    let mut couplings = Tensor::declare([edges])?.with_representation::<i8>()?;
    couplings.with_initializer(Vec::<i8>::new())?;
    let mut energy = Scalar::declare()?.with_representation::<i128>()?;
    energy.with_initializer(0_i128)?;
    let mut run = UpdatePlan::ordered((IsingEnergy::declare().evaluate(
        &spins,
        &pairs,
        &couplings,
        &fields,
        &mut energy,
    )?,))
    .prepare(&ExecutionContext::cpu()?)?
    .instantiate()?;
    assert!(
        run.execute()
            .unwrap_err()
            .to_string()
            .contains("exceeds i128")
    );
    Ok(())
}

#[cfg(feature = "categorical")]
#[test]
fn replacement_bernoulli_ties_and_native_precisions_are_explicit() -> Result<()> {
    macro_rules! check {
        ($native:ty) => {{
            let mut population =
                CategoricalState::declare([Axis::with_length(2)?], Axis::with_length(2)?)?;
            population.labels_mut().with_initializer(vec![0_u8, 1])?;
            population.counts_mut().with_initializer(vec![1_u8, 1])?;
            let events = Axis::with_length(1)?;
            let mut pairs = Tensor::declare([events.clone(), Axis::with_length(2)?])?
                .with_integer_bounds(IntegerBounds::inclusive(0_u8..=1)?)?;
            pairs.with_initializer(vec![0_u8, 1])?;
            let mut probabilities = Matrix::declare(Axis::with_length(2)?, Axis::with_length(2)?)?
                .with_representation::<$native>()?;
            probabilities.with_initializer(real!([[0, 0.5], [0.5, 0]]))?;
            let mut draws = Tensor::declare([events])?;
            draws.with_initializer(real!([0.5]))?;
            let mut program = UpdatePlan::ordered((OrderedReplacement::declare().apply(
                &mut population,
                &pairs,
                &probabilities,
                &draws,
            )?,));
            program.materialize(&ExecutionContext::cpu()?)?;
            program.execute()?;
            assert_eq!(
                population.labels().observe()?.native_values::<u8>()?,
                &[0, 1]
            );
        }};
    }
    check!(f32);
    check!(f64);
    Ok(())
}
