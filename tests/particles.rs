//! Public consumers for particle equations, ordering, baseline replay and restore.
#![cfg(all(feature = "cpu", feature = "particles"))]
use staged_physics::prelude::*;

fn particles(positions: Vec<f64>, velocities: Vec<f64>, components: usize) -> Result<Particles> {
    let count = positions.len() / components;
    let mut state = Particles::declare(
        Axis::with_length(count)?.with_name("particle")?,
        Axis::with_length(components)?.with_name("component")?,
    )?
    .with_representation::<f64>()?;
    state.positions_mut().with_initializer(positions)?;
    state.velocities_mut().with_initializer(velocities)?;
    state.accelerations_mut().with_initializer(zeros())?;
    state.inverse_masses_mut().with_initializer(ones())?;
    state.alive_mut().with_initializer(constant(true))?;
    state.rigid_mut().with_initializer(constant(false))?;
    Ok(state)
}
fn scalar(value: f64) -> Result<Scalar> {
    let mut value_object = Scalar::declare()?;
    value_object.with_initializer(value)?;
    Ok(value_object)
}
fn spring(state: &Particles) -> Result<SpringNetwork> {
    let mut springs = SpringNetwork::declare(state.particle_axis().clone(), Axis::with_length(1)?)?;
    springs
        .endpoint_ordinals_mut()
        .with_initializer(vec![0_u8, 1])?;
    springs.stiffness_mut().with_initializer(real!([1]))?;
    springs.rest_length_mut().with_initializer(real!([0.4]))?;
    initialize_spring_flags(&mut springs)?;
    Ok(springs)
}

fn initialize_spring_flags(springs: &mut SpringNetwork) -> Result<()> {
    springs.active_mut().with_initializer(constant(true))?;
    springs.structural_mut().with_initializer(constant(false))?;
    springs.window_mut().with_initializer(constant(false))?;
    springs.minimum_mut().with_initializer(zeros())?;
    springs.maximum_mut().with_initializer(zeros())?;
    Ok(())
}

#[test]
fn euler_variants_preserve_old_and_new_velocity_meanings() -> Result<()> {
    for (scheme, expected) in [
        (EulerScheme::Explicit, 2.75),
        (EulerScheme::SemiImplicit, 2.625),
    ] {
        let mut state = particles(vec![2.0], vec![3.0], 1)?;
        // Replace the declaration before attaching the acceleration source.
        let mut acceleration = Tensor::declare(state.accelerations().axes().to_vec())?;
        acceleration.with_initializer(vec![-2_f64])?;
        *state.accelerations_mut() = acceleration;
        let step = scalar(0.25)?;
        let mut program =
            UpdatePlan::ordered((Euler::declare(scheme).advance(&mut state, &step)?,));
        program.materialize(&ExecutionContext::cpu()?)?;
        program.execute()?;
        assert_eq!(
            state.positions().observe()?.native_values::<f64>()?,
            &[expected]
        );
        assert_eq!(
            state.velocities().observe()?.native_values::<f64>()?,
            &[2.5]
        );
    }
    Ok(())
}

#[test]
fn independent_axis_names_compose_but_different_element_labels_do_not() -> Result<()> {
    let mut state = particles(vec![0.0, 1.0], vec![0.0; 2], 1)?;
    let mut springs = SpringNetwork::declare(
        Axis::with_length(2)?.with_name("beads")?,
        Axis::with_length(1)?.with_name("bonds")?,
    )?;
    springs
        .endpoint_ordinals_mut()
        .with_initializer(vec![0_u8, 1])?;
    springs.stiffness_mut().with_initializer(ones())?;
    springs.rest_length_mut().with_initializer(zeros())?;
    initialize_spring_flags(&mut springs)?;
    let mut run = UpdatePlan::ordered((
        springs.accumulate_acceleration(&mut state, ParticleSelection::Alive)?,
    ))
    .prepare(&ExecutionContext::cpu()?)?
    .instantiate()?;
    run.execute()?;
    assert_eq!(
        run.observe(state.accelerations())?.native_values::<f64>()?,
        &[1.0, -1.0]
    );
    let different_labels = SpringNetwork::declare(
        Axis::with_integer_indices(0..=1)?.with_name("beads")?,
        Axis::with_length(1)?,
    )?;
    assert_eq!(
        different_labels
            .accumulate_acceleration(&mut state, ParticleSelection::Alive)
            .err()
            .expect("different mathematical labels must not be silently aligned")
            .kind(),
        ErrorKind::Indices
    );
    Ok(())
}

#[test]
fn composed_particle_model_matches_manual_composition_and_restores() -> Result<()> {
    let context = ExecutionContext::cpu()?;
    let mut state = particles(vec![0.25, 0.75], vec![0.0; 2], 1)?;
    let springs = spring(&state)?;
    let step = scalar(0.01)?;
    let mut clock = Clock::declare()?;
    clock.time_mut().with_initializer(real!(0))?;
    clock.transitions_mut().with_initializer(integer!(0))?;
    let program = ParticleDynamics::declare(EulerScheme::SemiImplicit)
        .transition(&mut state, &springs, None, &mut clock, &step)?;
    let prepared = program.prepare(&context)?;
    let mut first = prepared.instantiate()?;
    first.execute()?;
    assert_eq!(
        first.observe(state.positions())?.native_values::<f64>()?,
        &[0.25001, 0.74999]
    );
    let saved = first.checkpoint("spring-pair:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&saved, "spring-pair:v1")?;
    first.execute()?;
    restored.execute()?;
    assert_eq!(
        first.observe(state.positions())?.native_values::<f64>()?,
        restored
            .observe(state.positions())?
            .native_values::<f64>()?
    );
    assert_eq!(
        restored
            .observe(clock.transitions())?
            .native_value::<u64>()?,
        2
    );
    Ok(())
}

#[test]
fn boundary_modes_and_exact_wall_landing_conventions() -> Result<()> {
    for (condition, position, velocity) in [
        (BoundaryCondition::Reflect, 0.0, -1.0),
        (BoundaryCondition::Periodic, 0.0, 1.0),
        (BoundaryCondition::Clamp, 1.0, 1.0),
    ] {
        let mut state = particles(vec![2.0], vec![1.0], 1)?;
        let mut boundary = BoxBoundary::declare(state.component_axis().clone(), condition)?;
        boundary.minimum_mut().with_initializer(real!([0]))?;
        boundary.maximum_mut().with_initializer(real!([1]))?;
        // The positional conditions do not use velocity. Retain it explicitly
        // because this test also observes that independent, unchanged role.
        let mut program =
            UpdatePlan::ordered((boundary.enforce(&mut state)?,)).retain(state.velocities());
        program.materialize(&ExecutionContext::cpu()?)?;
        program.execute()?;
        assert_eq!(
            state.positions().observe()?.native_values::<f64>()?,
            &[position]
        );
        assert_eq!(
            state.velocities().observe()?.native_values::<f64>()?,
            &[velocity]
        );
    }
    Ok(())
}

#[test]
fn positional_boundaries_need_no_unrelated_particle_initializers() -> Result<()> {
    for (condition, expected) in [
        (BoundaryCondition::Clamp, 1.0),
        (BoundaryCondition::Periodic, 0.0),
    ] {
        let mut state = Particles::declare(Axis::with_length(1)?, Axis::with_length(1)?)?;
        state.positions_mut().with_initializer(real!([[2]]))?;
        state.alive_mut().with_initializer(constant(true))?;
        state.rigid_mut().with_initializer(constant(false))?;
        let mut boundary = BoxBoundary::declare(state.component_axis().clone(), condition)?;
        boundary.minimum_mut().with_initializer(real!([0]))?;
        boundary.maximum_mut().with_initializer(real!([1]))?;
        let mut run = UpdatePlan::ordered((boundary.enforce(&mut state)?,))
            .prepare(&ExecutionContext::cpu()?)?
            .instantiate()?;
        run.execute()?;
        assert_eq!(
            run.observe(state.positions())?.native_values::<f32>()?,
            &[expected]
        );
    }
    Ok(())
}

#[test]
fn positional_boundaries_compose_with_an_independent_simultaneous_velocity_edit() -> Result<()> {
    for condition in [BoundaryCondition::Clamp, BoundaryCondition::Periodic] {
        let mut state = particles(vec![2.0], vec![3.0], 1)?;
        let mut boundary = BoxBoundary::declare(state.component_axis().clone(), condition)?;
        boundary.minimum_mut().with_initializer(real!([0]))?;
        boundary.maximum_mut().with_initializer(real!([1]))?;
        let enforce = boundary.enforce(&mut state)?;
        let change_velocity = state
            .velocities_mut()
            .scalar_multiplication(real!(2))
            .write_result_to(ThisObject)?;
        let mut run = UpdatePlan::simultaneous((enforce, change_velocity))
            .prepare(&ExecutionContext::cpu()?)?
            .instantiate()?;
        run.execute()?;
        assert_eq!(
            run.observe(state.velocities())?.native_values::<f64>()?,
            &[6.0]
        );
    }
    Ok(())
}

#[test]
fn kinetic_observable_is_independent_of_evolution() -> Result<()> {
    let state = particles(vec![0.0, 0.0], vec![3.0, 4.0], 2)?;
    let mut energy = scalar(0.0)?;
    let mut thermal = scalar(0.0)?;
    let mut program = UpdatePlan::ordered((
        KineticObservable::declare(&state, ParticleSelection::Alive, KineticQuantity::Energy)
            .write_result_to(&mut energy)?,
        KineticObservable::declare(
            &state,
            ParticleSelection::Alive,
            KineticQuantity::ThermalEnergy,
        )
        .write_result_to(&mut thermal)?,
    ));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(energy.observe()?.native_value::<f64>()?, 12.5);
    assert_eq!(thermal.observe()?.native_value::<f64>()?, 12.5);
    Ok(())
}

#[test]
fn resistance_reads_old_velocity_without_damping_spring_impulse() -> Result<()> {
    let mut state = particles(vec![0.0], vec![3.0], 1)?;
    let resistance = scalar(2.0)?;
    let damping = scalar(0.5)?;
    let step = scalar(0.25)?;
    let mut program = UpdatePlan::ordered((
        linear_drag(&mut state, &resistance, &damping)?,
        Euler::declare(EulerScheme::Explicit).advance(&mut state, &step)?,
    ));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(
        state.accelerations().observe()?.native_values::<f64>()?,
        &[-6.0]
    );
    assert_eq!(
        state.velocities().observe()?.native_values::<f64>()?,
        &[0.0]
    );
    Ok(())
}

#[test]
fn remodeling_uses_current_positions_and_preserves_capacity() -> Result<()> {
    #[allow(
        clippy::single_element_loop,
        reason = "Without sparse, this shared fixture covers dense storage only."
    )]
    for storage in [
        Storage::Dense,
        #[cfg(feature = "sparse")]
        Storage::Sparse,
    ] {
        let mut state = particles(vec![0.0, 0.5, 3.0], vec![0.0, 0.0, -2.5], 1)?;
        let positions = state.positions().clone().with_storage(storage)?;
        *state.positions_mut() = positions;
        let mut springs =
            SpringNetwork::declare(state.particle_axis().clone(), Axis::with_length(3)?)?;
        springs
            .endpoint_ordinals_mut()
            .with_initializer(vec![0_u8, 1, 0, 2, 1, 2])?;
        springs.stiffness_mut().with_initializer(real!([1, 1, 1]))?;
        springs
            .rest_length_mut()
            .with_initializer(real!([0.5, 3, 2.5]))?;
        initialize_spring_flags(&mut springs)?;
        let mut remodeling = SpringRemodeling::declare()?;
        remodeling.break_distance_mut().with_initializer(real!(1))?;
        remodeling
            .healing_radius_mut()
            .with_initializer(real!(0.75))?;
        remodeling
            .healing_stiffness_mut()
            .with_initializer(real!(2))?;
        remodeling
            .rest_length_scale_mut()
            .with_initializer(real!(0.8))?;
        let mut minimum = Vector::declare(state.component_axis().clone())?;
        minimum.with_initializer(real!([0]))?;
        let mut maximum = Vector::declare(state.component_axis().clone())?;
        maximum.with_initializer(real!([4]))?;
        remodeling.with_search_bounds(&minimum, &maximum)?;
        let step = scalar(0.5)?;
        let program = UpdatePlan::ordered((
            remodeling.break_springs(&state, &mut springs)?,
            remodeling.heal_springs(&state, &mut springs)?,
            Euler::declare(EulerScheme::Explicit).advance(&mut state, &step)?,
        ));
        let prepared = program.prepare(&ExecutionContext::cpu()?)?;
        let mut first = prepared.instantiate()?;
        first.execute()?;
        assert_eq!(
            first.observe(springs.active())?.native_values::<bool>()?,
            &[true, false, false]
        );
        let saved = first.checkpoint("moving-neighbors:v1")?;
        let mut restored = prepared.instantiate_from_checkpoint(&saved, "moving-neighbors:v1")?;
        first.execute()?;
        restored.execute()?;
        assert_eq!(
            first.observe(springs.active())?.native_values::<bool>()?,
            restored
                .observe(springs.active())?
                .native_values::<bool>()?
        );
        first.execute()?;
        restored.execute()?;
        assert!(
            first
                .observe(springs.active())?
                .native_values::<bool>()?
                .iter()
                .filter(|&&x| x)
                .count()
                > 1
        );
        assert_eq!(
            first
                .observe(springs.endpoint_ordinals())?
                .native_values::<u8>()?,
            restored
                .observe(springs.endpoint_ordinals())?
                .native_values::<u8>()?
        );
    }
    Ok(())
}

#[cfg(feature = "stochastic")]
#[test]
fn frozen_pip_particle_trajectory_matches_all_100_steps_exactly() -> Result<()> {
    let mut state = particles(vec![0.25, 0.5, 0.75, 0.5], vec![0.0; 4], 2)?;
    let mut masses = Vector::declare(state.particle_axis().clone())?;
    masses.with_initializer(vec![0.5_f64, 1.0])?;
    *state.inverse_masses_mut() = masses;
    let springs = spring(&state)?;
    let step = scalar(0.01)?;
    let mut boundary =
        BoxBoundary::declare(state.component_axis().clone(), BoundaryCondition::Reflect)?;
    boundary.minimum_mut().with_initializer(zeros())?;
    boundary.maximum_mut().with_initializer(ones())?;
    let random = IndexedRng::new(ResolvedRng::new(17, RngMethod::IndexedSplitMix64))
        .map_err(|error| Error::new(ErrorKind::Domain, error.to_string()))?;
    // Original PiP's published Langevin purpose, retained as fixture provenance.
    let mut bath = LangevinThermostat::declare(random, 0xc7c7_d252_9b53_6071)?;
    bath.counter_mut().with_initializer(integer!(0))?;
    bath.friction_mut().with_initializer(real!(0.1))?;
    bath.thermal_energy_mut().with_initializer(real!(0.01))?;
    let program = UpdatePlan::ordered((
        clear_acceleration(&mut state)?,
        springs.accumulate_acceleration(&mut state, ParticleSelection::Alive)?,
        Euler::declare(EulerScheme::SemiImplicit).advance(&mut state, &step)?,
        boundary.enforce(&mut state)?,
        bath.thermalize(&mut state, &step)?,
    ));
    let prepared = program.prepare(&ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    for (line, expected) in include_str!("fixtures/particle-trajectory.tsv")
        .lines()
        .enumerate()
    {
        run.execute()?;
        let expected: Vec<u64> = expected
            .split_whitespace()
            .map(|value| value.parse().expect("frozen integer bits"))
            .collect();
        let position = run.observe(state.positions())?;
        let velocity = run.observe(state.velocities())?;
        let actual: Vec<u64> = position
            .native_values::<f64>()?
            .iter()
            .chain(velocity.native_values::<f64>()?)
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(actual, expected, "frozen step {}", line + 1);
    }
    assert_eq!(run.observe(bath.counter())?.native_value::<u64>()?, 100);
    Ok(())
}

#[cfg(feature = "sparse")]
#[test]
fn f32_sparse_particle_state_uses_the_same_physical_equations() -> Result<()> {
    let mut state = Particles::declare(Axis::with_length(2)?, Axis::with_length(1)?)?;
    let sparse_positions = state.positions().clone().with_storage(Storage::Sparse)?;
    *state.positions_mut() = sparse_positions;
    let sparse_velocities = state.velocities().clone().with_storage(Storage::Sparse)?;
    *state.velocities_mut() = sparse_velocities;
    state
        .positions_mut()
        .with_initializer(real!([[0.25], [0.75]]))?;
    state.velocities_mut().with_initializer(zeros())?;
    state.accelerations_mut().with_initializer(zeros())?;
    state.inverse_masses_mut().with_initializer(ones())?;
    state.alive_mut().with_initializer(constant(true))?;
    state.rigid_mut().with_initializer(constant(false))?;
    let springs = spring(&state)?;
    let mut step = Scalar::declare()?;
    step.with_initializer(real!(0.125))?;
    let mut program = UpdatePlan::ordered((
        springs.accumulate_acceleration(&mut state, ParticleSelection::Alive)?,
        Euler::declare(EulerScheme::SemiImplicit).advance(&mut state, &step)?,
    ));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(state.positions().observe()?.storage(), Storage::Sparse);
    assert_eq!(
        state.velocities().observe()?.native_values::<f32>()?,
        &[0.012499999, -0.012499999]
    );
    Ok(())
}

#[test]
fn dead_and_rigid_particles_are_frozen_and_bad_masses_error() -> Result<()> {
    let mut state = Particles::declare(Axis::with_length(3)?, Axis::with_length(1)?)?;
    state
        .positions_mut()
        .with_initializer(real!([[0], [1], [2]]))?;
    state
        .velocities_mut()
        .with_initializer(real!([[1], [1], [1]]))?;
    state
        .accelerations_mut()
        .with_initializer(real!([[1], [1], [1]]))?;
    state.inverse_masses_mut().with_initializer(ones())?;
    state
        .alive_mut()
        .with_initializer(vec![true, false, true])?;
    state
        .rigid_mut()
        .with_initializer(vec![false, false, true])?;
    let mut step = Scalar::declare()?;
    step.with_initializer(real!(0.5))?;
    let mut program =
        UpdatePlan::ordered((Euler::declare(EulerScheme::Explicit).advance(&mut state, &step)?,));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(
        state.positions().observe()?.native_values::<f32>()?,
        &[0.5, 1.0, 2.0]
    );
    assert_eq!(
        state.velocities().observe()?.native_values::<f32>()?,
        &[1.5, 1.0, 1.0]
    );
    let mut bad = particles(vec![0.0], vec![1.0], 1)?;
    let mut mass = Vector::declare(bad.particle_axis().clone())?;
    mass.with_initializer(vec![-1_f64])?;
    *bad.inverse_masses_mut() = mass;
    let mut result = scalar(0.0)?;
    let mut run = UpdatePlan::ordered((KineticObservable::declare(
        &bad,
        ParticleSelection::Alive,
        KineticQuantity::Energy,
    )
    .write_result_to(&mut result)?,))
    .prepare(&ExecutionContext::cpu()?)?
    .instantiate()?;
    assert!(
        run.execute()
            .unwrap_err()
            .to_string()
            .contains("positive inverse mass")
    );
    Ok(())
}

#[cfg(feature = "stochastic")]
#[test]
fn thermostat_f32_checkpoint_continues_the_same_random_coordinates() -> Result<()> {
    let mut state = Particles::declare(Axis::with_length(2)?, Axis::with_length(1)?)?;
    state.positions_mut().with_initializer(zeros())?;
    state.velocities_mut().with_initializer(zeros())?;
    state.accelerations_mut().with_initializer(zeros())?;
    state.inverse_masses_mut().with_initializer(ones())?;
    state.alive_mut().with_initializer(constant(true))?;
    state.rigid_mut().with_initializer(constant(false))?;
    let random = IndexedRng::new(ResolvedRng::new(71, RngMethod::IndexedSplitMix64))
        .map_err(|error| Error::new(ErrorKind::Domain, error.to_string()))?;
    let mut bath = LangevinThermostat::declare(random, random::domain("checkpoint::bath"))?;
    bath.friction_mut().with_initializer(real!(0.2))?;
    bath.thermal_energy_mut().with_initializer(real!(1))?;
    bath.counter_mut().with_initializer(integer!(0))?;
    let mut step = Scalar::declare()?;
    step.with_initializer(real!(0.01))?;
    let program = UpdatePlan::ordered((bath.thermalize(&mut state, &step)?,));
    let prepared = program.prepare(&ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    run.execute()?;
    let saved = run.checkpoint("bath:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&saved, "bath:v1")?;
    run.execute()?;
    restored.execute()?;
    assert_eq!(
        run.observe(state.velocities())?.native_values::<f32>()?,
        restored
            .observe(state.velocities())?
            .native_values::<f32>()?
    );
    assert_eq!(restored.observe(bath.counter())?.native_value::<u64>()?, 2);
    Ok(())
}

#[test]
fn remodeling_capacity_exhaustion_and_schema_changes_are_reported() -> Result<()> {
    let state = particles(vec![0.0, 0.5], vec![0.0, 0.0], 1)?;
    let mut springs = SpringNetwork::declare(state.particle_axis().clone(), Axis::with_length(0)?)?;
    springs
        .endpoint_ordinals_mut()
        .with_initializer(Vec::<u8>::new())?;
    springs.stiffness_mut().with_initializer(zeros())?;
    springs.rest_length_mut().with_initializer(zeros())?;
    initialize_spring_flags(&mut springs)?;
    let mut remodeling = SpringRemodeling::declare()?;
    remodeling.break_distance_mut().with_initializer(real!(1))?;
    remodeling.healing_radius_mut().with_initializer(real!(1))?;
    remodeling
        .healing_stiffness_mut()
        .with_initializer(real!(1))?;
    remodeling
        .rest_length_scale_mut()
        .with_initializer(real!(1))?;
    let mut run = UpdatePlan::ordered((
        remodeling.break_springs(&state, &mut springs)?,
        remodeling.heal_springs(&state, &mut springs)?,
    ))
    .prepare(&ExecutionContext::cpu()?)?
    .instantiate()?;
    assert!(run.execute().unwrap_err().to_string().contains("capacity"));
    assert_eq!(run.completed_steps(), 0);
    let mut changed = particles(vec![0.0], vec![0.0], 1)?;
    *changed.positions_mut() = Tensor::declare([Axis::with_length(9)?])?;
    let step = scalar(0.1)?;
    assert!(
        Euler::declare(EulerScheme::Explicit)
            .advance(&mut changed, &step)
            .is_err()
    );
    // Immutable physical axes remain valid even after an invalid mathematical edit.
    assert_eq!(changed.component_axis().len(), 1);
    Ok(())
}

#[test]
fn empty_kinetic_temperature_errors_instead_of_fabricating_zero() -> Result<()> {
    let state = particles(Vec::new(), Vec::new(), 1)?;
    let mut result = scalar(0.0)?;
    let mut run = UpdatePlan::ordered((KineticObservable::declare(
        &state,
        ParticleSelection::Alive,
        KineticQuantity::ThermalEnergy,
    )
    .write_result_to(&mut result)?,))
    .prepare(&ExecutionContext::cpu()?)?
    .instantiate()?;
    assert!(
        run.execute()
            .unwrap_err()
            .to_string()
            .contains("empty selection")
    );
    Ok(())
}

#[test]
fn breaking_and_healing_are_independent_composable_effects() -> Result<()> {
    let state = particles(vec![0.0, 1.0], vec![0.0, 0.0], 1)?;
    let mut springs = spring(&state)?;
    let mut breaking = SpringRemodeling::declare()?;
    breaking.break_distance_mut().with_initializer(real!(0.5))?;
    // Healing parameters deliberately have no initializer.
    let mut program = UpdatePlan::ordered((breaking.break_springs(&state, &mut springs)?,));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(
        springs.active().observe()?.native_values::<bool>()?,
        &[false]
    );

    let state = particles(vec![0.0, 0.5], vec![0.0, 0.0], 1)?;
    let mut springs = SpringNetwork::declare(state.particle_axis().clone(), Axis::with_length(1)?)?;
    springs
        .endpoint_ordinals_mut()
        .with_initializer(vec![0_u8, 0])?;
    springs.stiffness_mut().with_initializer(zeros())?;
    springs.rest_length_mut().with_initializer(zeros())?;
    springs.active_mut().with_initializer(constant(false))?;
    springs.structural_mut().with_initializer(constant(false))?;
    springs.window_mut().with_initializer(constant(false))?;
    springs.minimum_mut().with_initializer(zeros())?;
    springs.maximum_mut().with_initializer(zeros())?;
    let mut healing = SpringRemodeling::declare()?;
    healing.healing_radius_mut().with_initializer(real!(1))?;
    healing.healing_stiffness_mut().with_initializer(real!(2))?;
    healing
        .rest_length_scale_mut()
        .with_initializer(real!(0.5))?;
    // The breaking parameter deliberately has no initializer.
    let mut program = UpdatePlan::ordered((healing.heal_springs(&state, &mut springs)?,));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(
        springs.active().observe()?.native_values::<bool>()?,
        &[true]
    );
    assert_eq!(
        springs.stiffness().observe()?.native_values::<f64>()?,
        &[2.0]
    );
    assert_eq!(
        springs.rest_length().observe()?.native_values::<f64>()?,
        &[0.25]
    );
    Ok(())
}

#[test]
fn vacant_slot_order_survives_checkpoint_continuation() -> Result<()> {
    let mut state = particles(vec![0.0, 1.0, 10.0, 11.0], vec![0.0, -0.9, 0.0, -0.9], 1)?;
    let mut springs = SpringNetwork::declare(state.particle_axis().clone(), Axis::with_length(2)?)?;
    springs
        .endpoint_ordinals_mut()
        .with_initializer(vec![0_u8, 1, 2, 3])?;
    springs.stiffness_mut().with_initializer(ones())?;
    springs.rest_length_mut().with_initializer(ones())?;
    initialize_spring_flags(&mut springs)?;
    let mut remodeling = SpringRemodeling::declare()?;
    remodeling
        .break_distance_mut()
        .with_initializer(real!(0.5))?;
    remodeling
        .healing_radius_mut()
        .with_initializer(real!(0.2))?;
    remodeling
        .healing_stiffness_mut()
        .with_initializer(real!(1))?;
    remodeling
        .rest_length_scale_mut()
        .with_initializer(real!(1))?;
    let step = scalar(1.0)?;
    let program = UpdatePlan::ordered((
        remodeling.break_springs(&state, &mut springs)?,
        remodeling.heal_springs(&state, &mut springs)?,
        Euler::declare(EulerScheme::Explicit).advance(&mut state, &step)?,
    ));
    let prepared = program.prepare(&ExecutionContext::cpu()?)?;
    let mut uninterrupted = prepared.instantiate()?;
    uninterrupted.execute()?;
    assert_eq!(
        uninterrupted
            .observe(springs.active())?
            .native_values::<bool>()?,
        &[false, false]
    );
    let checkpoint = uninterrupted.checkpoint("vacancy-order:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&checkpoint, "vacancy-order:v1")?;
    uninterrupted.execute()?;
    restored.execute()?;
    assert_eq!(
        restored
            .observe(springs.endpoint_ordinals())?
            .native_values::<u8>()?,
        &[2, 3, 0, 1]
    );
    assert_eq!(
        uninterrupted
            .observe(springs.endpoint_ordinals())?
            .native_values::<u8>()?,
        restored
            .observe(springs.endpoint_ordinals())?
            .native_values::<u8>()?
    );
    assert_eq!(
        uninterrupted
            .observe(state.positions())?
            .native_values::<f64>()?,
        restored
            .observe(state.positions())?
            .native_values::<f64>()?
    );
    Ok(())
}

#[test]
fn duplicate_spring_input_is_rejected_even_when_breaking_would_remove_both() -> Result<()> {
    let state = particles(vec![0.0, 2.0], vec![0.0, 0.0], 1)?;
    let mut springs = SpringNetwork::declare(state.particle_axis().clone(), Axis::with_length(2)?)?;
    springs
        .endpoint_ordinals_mut()
        .with_initializer(vec![0_u8, 1, 0, 1])?;
    springs.stiffness_mut().with_initializer(vec![1_f64, 1.0])?;
    springs.rest_length_mut().with_initializer(zeros())?;
    initialize_spring_flags(&mut springs)?;
    let mut remodeling = SpringRemodeling::declare()?;
    remodeling
        .break_distance_mut()
        .with_initializer(real!(0.5))?;
    let mut run = UpdatePlan::ordered((remodeling.break_springs(&state, &mut springs)?,))
        .prepare(&ExecutionContext::cpu()?)?
        .instantiate()?;
    assert!(run.execute().unwrap_err().to_string().contains("duplicate"));
    assert_eq!(run.completed_steps(), 0);
    assert!(run.is_failed());
    Ok(())
}

#[test]
fn breaking_composes_with_an_independent_simultaneous_law_edit() -> Result<()> {
    let state = particles(vec![0.0, 1.0], vec![0.0, 0.0], 1)?;
    let mut springs = spring(&state)?;
    let mut remodeling = SpringRemodeling::declare()?;
    remodeling
        .break_distance_mut()
        .with_initializer(real!(0.5))?;
    let breaking = remodeling.break_springs(&state, &mut springs)?;
    let change_law = springs
        .stiffness_mut()
        .scalar_multiplication(real!(2))
        .write_result_to(ThisObject)?;
    let mut run = UpdatePlan::simultaneous((breaking, change_law))
        .prepare(&ExecutionContext::cpu()?)?
        .instantiate()?;
    run.execute()?;
    assert_eq!(
        run.observe(springs.active())?.native_values::<bool>()?,
        &[false]
    );
    assert_eq!(
        run.observe(springs.stiffness())?.native_values::<f64>()?,
        &[2.0]
    );
    Ok(())
}

#[cfg(feature = "sparse")]
#[test]
fn dense_and_sparse_spring_reads_keep_identical_edge_folds() -> Result<()> {
    macro_rules! check {
        ($native:ty) => {{
            let mut expected = None;
            #[cfg(feature = "sparse")]
            let storage_formats = [Storage::Dense, Storage::Sparse];
            #[cfg(not(feature = "sparse"))]
            let storage_formats = [Storage::Dense];
            for storage in storage_formats {
                let mut state = Particles::declare(Axis::with_length(2)?, Axis::with_length(1)?)?
                    .with_representation::<$native>()?;
                let positions = state.positions().clone().with_storage(storage)?;
                *state.positions_mut() = positions;
                state
                    .positions_mut()
                    .with_initializer(vec![0.25 as $native, 0.75 as $native])?;
                state.velocities_mut().with_initializer(zeros())?;
                state.accelerations_mut().with_initializer(zeros())?;
                state.inverse_masses_mut().with_initializer(ones())?;
                state.alive_mut().with_initializer(constant(true))?;
                state.rigid_mut().with_initializer(constant(false))?;
                let springs = spring(&state)?;
                let mut run = UpdatePlan::ordered((
                    springs.accumulate_acceleration(&mut state, ParticleSelection::Alive)?,
                ))
                .prepare(&ExecutionContext::cpu()?)?
                .instantiate()?;
                for _ in 0..3 {
                    run.execute()?;
                }
                let bits: Vec<_> = run
                    .observe(state.accelerations())?
                    .native_values::<$native>()?
                    .iter()
                    .map(|value| value.to_bits())
                    .collect();
                if let Some(expected) = &expected {
                    assert_eq!(&bits, expected);
                } else {
                    expected = Some(bits);
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
    Ok(())
}

#[test]
fn cached_pair_validation_rechecks_endpoint_edits_and_new_activations() -> Result<()> {
    use staged_physics::math::kernel::{
        KernelInputs, KernelObject, KernelOutputs, KernelUpdate, PreparedKernel,
    };
    fn replace<R: staged_physics::math::scalar::Representation>(
        destination: &mut impl KernelObject,
        values: Vec<R>,
    ) -> Result<Update> {
        let mut kernel = KernelUpdate::declare("explicit topology edit")?;
        let destination = kernel.write_result_to(destination);
        kernel.with_implementation(move |_| {
            let destination = destination.clone();
            let values = values.clone();
            Ok(PreparedKernel::new(move |_| {
                let destination = destination.clone();
                let values = values.clone();
                Ok(
                    move |_: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                        outputs.write(&destination, |output: &mut [R]| {
                            output.copy_from_slice(&values);
                            Ok(())
                        })
                    },
                )
            }))
        })
    }
    for change in 0..3 {
        let mut state = particles(vec![0.0, 1.0, 2.0], vec![0.0; 3], 1)?;
        let mut springs =
            SpringNetwork::declare(state.particle_axis().clone(), Axis::with_length(2)?)?;
        springs
            .endpoint_ordinals_mut()
            .with_initializer(if change != 1 {
                vec![0_u8, 1, 1, 2]
            } else {
                vec![0_u8, 1, 0, 1]
            })?;
        springs.stiffness_mut().with_initializer(ones())?;
        springs.rest_length_mut().with_initializer(zeros())?;
        springs
            .active_mut()
            .with_initializer(vec![true, change != 1])?;
        springs.window_mut().with_initializer(constant(false))?;
        springs.minimum_mut().with_initializer(zeros())?;
        springs.maximum_mut().with_initializer(zeros())?;
        let force = springs.accumulate_acceleration(&mut state, ParticleSelection::Alive)?;
        let edit = match change {
            0 => replace(springs.endpoint_ordinals_mut(), vec![0_u8, 1, 0, 1])?,
            1 => replace(springs.active_mut(), vec![true, true])?,
            _ => replace(springs.rest_length_mut(), vec![-1.0_f64, 0.0])?,
        };
        let mut run = UpdatePlan::ordered((force, edit))
            .prepare(&ExecutionContext::cpu()?)?
            .instantiate()?;
        run.execute()?;
        let error = run.execute().unwrap_err().to_string();
        assert!(error.contains(if change == 2 {
            "rest length"
        } else {
            "duplicate"
        }));
        assert_eq!(run.completed_steps(), 1);
        assert!(run.is_failed());
    }
    Ok(())
}

#[cfg(all(feature = "sparse", feature = "stochastic"))]
#[test]
fn dense_and_sparse_drag_and_thermal_noise_keep_identical_bits() -> Result<()> {
    macro_rules! check {
        ($native:ty) => {{
            let mut expected = None;
            for storage in [Storage::Dense, Storage::Sparse] {
                let mut state = Particles::declare(Axis::with_length(2)?, Axis::with_length(2)?)?
                    .with_representation::<$native>()?;
                let velocities = state.velocities().clone().with_storage(storage)?;
                *state.velocities_mut() = velocities;
                state.positions_mut().with_initializer(zeros())?;
                state.velocities_mut().with_initializer(vec![
                    1.0 as $native,
                    -2.0 as $native,
                    3.0 as $native,
                    4.0 as $native,
                ])?;
                state.accelerations_mut().with_initializer(zeros())?;
                state.inverse_masses_mut().with_initializer(ones())?;
                state.alive_mut().with_initializer(constant(true))?;
                state.rigid_mut().with_initializer(vec![false, true])?;
                let mut resistance = Scalar::declare()?;
                resistance.with_initializer(real!(0.2))?;
                let mut damping = Scalar::declare()?;
                damping.with_initializer(real!(0.9))?;
                let mut step = Scalar::declare()?;
                step.with_initializer(real!(0.01))?;
                let random = IndexedRng::new(ResolvedRng::new(29, RngMethod::IndexedSplitMix64))
                    .map_err(|error| Error::new(ErrorKind::Domain, error.to_string()))?;
                let mut bath =
                    LangevinThermostat::declare(random, random::domain("layout parity"))?;
                bath.friction_mut().with_initializer(real!(0.1))?;
                bath.thermal_energy_mut().with_initializer(real!(0.5))?;
                bath.counter_mut().with_initializer(integer!(0))?;
                let mut run = UpdatePlan::ordered((
                    linear_drag(&mut state, &resistance, &damping)?,
                    bath.thermalize(&mut state, &step)?,
                ))
                .prepare(&ExecutionContext::cpu()?)?
                .instantiate()?;
                for _ in 0..3 {
                    run.execute()?;
                }
                let velocity = run.observe(state.velocities())?;
                let acceleration = run.observe(state.accelerations())?;
                assert_eq!(&velocity.native_values::<$native>()?[2..], &[3.0, 4.0]);
                assert_eq!(run.observe(bath.counter())?.native_value::<u64>()?, 3);
                let bits: Vec<_> = velocity
                    .native_values::<$native>()?
                    .iter()
                    .chain(acceleration.native_values::<$native>()?)
                    .map(|value| value.to_bits())
                    .collect();
                if let Some(expected) = &expected {
                    assert_eq!(&bits, expected);
                } else {
                    expected = Some(bits);
                }
            }
        }};
    }
    check!(f32);
    check!(f64);
    Ok(())
}

#[test]
fn spring_accumulation_overflow_fails_before_publication() -> Result<()> {
    let mut state = particles(vec![0.0, 1.0], vec![0.0; 2], 1)?;
    let mut acceleration = Tensor::declare(state.accelerations().axes().to_vec())?;
    acceleration.with_initializer(vec![f64::MAX * 0.75, 0.0])?;
    *state.accelerations_mut() = acceleration;
    let mut springs = spring(&state)?;
    let mut stiffness = Vector::declare(springs.stiffness().axes()[0].clone())?;
    stiffness.with_initializer(vec![f64::MAX / 2.0])?;
    *springs.stiffness_mut() = stiffness;
    let mut rest = Vector::declare(springs.rest_length().axes()[0].clone())?;
    rest.with_initializer(zeros())?;
    *springs.rest_length_mut() = rest;
    let mut run = UpdatePlan::ordered((
        springs.accumulate_acceleration(&mut state, ParticleSelection::Alive)?,
    ))
    .prepare(&ExecutionContext::cpu()?)?
    .instantiate()?;
    let before = run.observe(state.accelerations())?;
    let error = run
        .execute()
        .expect_err("a finite force can overflow acceleration");
    assert!(error.to_string().contains("finite"), "{error}");
    assert_eq!(before.native_values::<f64>()?, &[f64::MAX * 0.75, 0.0]);
    assert_eq!(run.completed_steps(), 0);
    assert!(run.is_failed());
    Ok(())
}

#[test]
fn editing_an_inactive_endpoint_cannot_reuse_a_stale_active_proof() -> Result<()> {
    use staged_math::kernel::{KernelInputs, KernelOutputs, KernelUpdate, PreparedKernel};
    let mut state = particles(vec![0.0, 1.0, 2.0], vec![0.0; 3], 1)?;
    let mut springs = SpringNetwork::declare(state.particle_axis().clone(), Axis::with_length(2)?)?;
    springs
        .endpoint_ordinals_mut()
        .with_initializer(vec![0_u8, 1, 1, 2])?;
    springs.stiffness_mut().with_initializer(ones())?;
    springs.rest_length_mut().with_initializer(zeros())?;
    initialize_spring_flags(&mut springs)?;
    let force = springs.accumulate_acceleration(&mut state, ParticleSelection::Alive)?;
    let mut phase = Scalar::declare()?.with_integer_bounds(IntegerBounds::inclusive(0_u8..=4)?)?;
    phase.with_initializer(integer!(0))?;
    let mut edit = KernelUpdate::declare("deletion, inactive edit, reactivation")?;
    let old_phase = edit.read(&phase);
    let old_endpoints = edit.read(springs.endpoint_ordinals());
    let old_active = edit.read(springs.active());
    let next_phase = edit.write_result_to(&mut phase);
    let next_endpoints = edit.write_result_to(springs.endpoint_ordinals_mut());
    let next_active = edit.write_result_to(springs.active_mut());
    let edit = edit.with_implementation(move |_| {
        let ports = (
            old_phase.clone(),
            old_endpoints.clone(),
            old_active.clone(),
            next_phase.clone(),
            next_endpoints.clone(),
            next_active.clone(),
        );
        Ok(PreparedKernel::new(move |_| {
            let (old_phase, old_endpoints, old_active, next_phase, next_endpoints, next_active) =
                ports.clone();
            Ok(
                move |inputs: &KernelInputs<'_>, outputs: &mut KernelOutputs<'_>| {
                    let phase = inputs.read::<u8>(&old_phase)?.get(0)?;
                    let endpoints = inputs.read::<u8>(&old_endpoints)?;
                    let active = inputs.read::<bool>(&old_active)?;
                    outputs.write(&next_endpoints, |values: &mut [u8]| {
                        for (ordinal, value) in values.iter_mut().enumerate() {
                            *value = endpoints.get(ordinal)?;
                        }
                        if phase == 1 {
                            values[2..].copy_from_slice(&[0, 1]);
                        }
                        Ok(())
                    })?;
                    outputs.write(&next_active, |values: &mut [bool]| {
                        for (ordinal, value) in values.iter_mut().enumerate() {
                            *value = active.get(ordinal)?;
                        }
                        if phase == 0 {
                            values[1] = false;
                        }
                        if phase == 2 {
                            values[1] = true;
                        }
                        Ok(())
                    })?;
                    outputs.write(&next_phase, |values: &mut [u8]| {
                        values[0] = phase + 1;
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let mut run = UpdatePlan::ordered((force, edit))
        .prepare(&ExecutionContext::cpu()?)?
        .instantiate()?;
    for _ in 0..3 {
        run.execute()?;
    }
    let error = run
        .execute()
        .expect_err("reactivation must validate the edited duplicate endpoint");
    assert!(error.to_string().contains("duplicate"), "{error}");
    assert_eq!(run.completed_steps(), 3);
    assert!(run.is_failed());
    Ok(())
}

#[cfg(feature = "stochastic")]
#[test]
fn scoped_thermal_rows_preserve_indexed_draws_and_restore() -> Result<()> {
    macro_rules! check {
        ($native:ty) => {{
            const COUNT: usize = 4099;
            let random = IndexedRng::new(ResolvedRng::new(29, RngMethod::IndexedSplitMix64))
                .map_err(|error| Error::new(ErrorKind::Domain, error.to_string()))?;
            let domain = random::domain("scoped thermal reference");
            let alive: Vec<_> = (0..COUNT).map(|particle| particle % 11 != 0).collect();
            let rigid: Vec<_> = (0..COUNT).map(|particle| particle % 13 == 0).collect();
            for storage in [Storage::Dense, Storage::Sparse] {
                let mut state =
                    Particles::declare(Axis::with_length(COUNT)?, Axis::with_length(2)?)?
                        .with_representation::<$native>()?;
                *state.velocities_mut() = state.velocities().clone().with_storage(storage)?;
                state.velocities_mut().with_initializer(ones())?;
                state.inverse_masses_mut().with_initializer(ones())?;
                state.alive_mut().with_initializer(alive.clone())?;
                state.rigid_mut().with_initializer(rigid.clone())?;
                let mut step = Scalar::declare()?;
                step.with_initializer(real!(0.01))?;
                let mut bath = LangevinThermostat::declare(random, domain)?;
                bath.friction_mut().with_initializer(real!(0.1))?;
                bath.thermal_energy_mut().with_initializer(real!(0.5))?;
                bath.counter_mut().with_initializer(integer!(2))?;
                let prepared = UpdatePlan::ordered((bath.thermalize(&mut state, &step)?,))
                    .prepare(&ExecutionContext::cpu()?)?;
                let mut run = prepared.instantiate()?;
                let mut expected = vec![1.0 as $native; COUNT * 2];
                let decay = (-(0.1 as $native) * (0.01 as $native)).exp();
                let variance = ((1.0 as $native) - decay * decay).max(0.0 as $native);
                let amplitude = ((0.5 as $native) * (1.0 as $native) * variance).sqrt();
                run.execute()?;
                let checkpoint = run.checkpoint("scoped-thermal:v1")?;
                let mut restored =
                    prepared.instantiate_from_checkpoint(&checkpoint, "scoped-thermal:v1")?;
                for counter in 2..5 {
                    if counter > 2 {
                        run.execute()?;
                        restored.execute()?;
                    }
                    for (particle, row) in expected.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        if !alive[particle] || rigid[particle] {
                            continue;
                        }
                        for (component, value) in row.iter_mut().enumerate() {
                            *value = decay * *value
                                + amplitude
                                    * random.standard_normal_as::<$native>(
                                        counter,
                                        domain,
                                        particle as u64,
                                        component as u64,
                                    );
                        }
                    }
                }
                let actual = run.observe(state.velocities())?;
                let restored = restored.observe(state.velocities())?;
                for ((&actual, &restored), &expected) in actual
                    .native_values::<$native>()?
                    .iter()
                    .zip(restored.native_values::<$native>()?)
                    .zip(&expected)
                {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                    assert_eq!(restored.to_bits(), expected.to_bits());
                }
                assert_eq!(run.observe(bath.counter())?.native_value::<u64>()?, 5);
            }
        }};
    }
    check!(f32);
    check!(f64);
    Ok(())
}

#[cfg(feature = "stochastic")]
#[test]
fn scoped_thermal_failure_reports_the_first_particle_and_does_not_commit() -> Result<()> {
    let mut state = Particles::declare(Axis::with_length(4099)?, Axis::with_length(1)?)?
        .with_representation::<f32>()?;
    state.velocities_mut().with_initializer(ones())?;
    let mut inverse_masses = vec![1_f32; 4099];
    inverse_masses[1500] = 0.0;
    inverse_masses[3500] = 0.0;
    state
        .inverse_masses_mut()
        .with_initializer(inverse_masses)?;
    state.alive_mut().with_initializer(constant(true))?;
    state.rigid_mut().with_initializer(constant(false))?;
    let mut step = Scalar::declare()?;
    step.with_initializer(real!(0.01))?;
    let random = IndexedRng::new(ResolvedRng::new(29, RngMethod::IndexedSplitMix64))
        .map_err(|error| Error::new(ErrorKind::Domain, error.to_string()))?;
    let mut bath = LangevinThermostat::declare(random, random::domain("scoped thermal failure"))?;
    bath.friction_mut().with_initializer(real!(0.1))?;
    bath.thermal_energy_mut().with_initializer(real!(0.5))?;
    bath.counter_mut().with_initializer(integer!(0))?;
    let mut run = UpdatePlan::ordered((bath.thermalize(&mut state, &step)?,))
        .prepare(&ExecutionContext::cpu()?)?
        .instantiate()?;
    let previous = run.observe(state.velocities())?;
    let error = run
        .execute()
        .expect_err("invalid masses in distinct chunks must fail");
    assert!(error.to_string().contains("native ordinal 1500"), "{error}");
    assert!(
        previous
            .native_values::<f32>()?
            .iter()
            .all(|&value| value == 1.0)
    );
    assert_eq!(run.completed_steps(), 0);
    assert!(run.is_failed());
    Ok(())
}
