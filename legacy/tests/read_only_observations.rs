//! Physical reductions evaluate against current state only when requested.
#![cfg(all(feature = "cpu", feature = "particles", feature = "networks"))]
use staged_physics::math::kernel::{KernelInputs, KernelOutputs, KernelUpdate, PreparedKernel};
use staged_physics::prelude::*;

#[test]
fn kinetic_measurement_needs_no_evolution_or_mutable_result() -> Result<()> {
    let mut particles = Particles::declare(Axis::with_length(2)?, Axis::with_length(1)?)?;
    particles
        .velocities_mut()
        .with_initializer(real!([[2], [4]]))?;
    particles
        .inverse_masses_mut()
        .with_initializer(real!([1, 0.5]))?;
    particles.alive_mut().with_initializer(constant(true))?;
    particles.rigid_mut().with_initializer(constant(false))?;
    let context = ExecutionContext::cpu()?;
    let prepared = State::declare()
        .include(particles.velocities())
        .include(particles.inverse_masses())
        .include(particles.alive())
        .include(particles.rigid())
        .prepare(&context)?;
    let kinetic = prepared.prepare_observation(KineticObservable::declare(
        &particles,
        ParticleSelection::Alive,
        KineticQuantity::Energy,
    ))?;
    assert_eq!(context.resident_bytes(), 0);
    let state = prepared.instantiate()?;
    assert_eq!(state.observe(&kinetic)?.native_value::<f32>()?, 18.0);
    assert_eq!(state.observe(&kinetic)?.native_value::<f32>()?, 18.0);
    Ok(())
}

#[test]
fn ising_measurement_reuses_derived_topology_and_preserves_exact_energy() -> Result<()> {
    let sites = Axis::with_length(2)?;
    let edges = Axis::with_length(1)?;
    let mut spins = Tensor::declare([sites.clone()])?.with_representation::<i8>()?;
    spins.with_initializer(vec![1_i8, -1])?;
    let mut endpoints =
        Tensor::declare([edges.clone(), Axis::with_length(2)?])?.with_representation::<u8>()?;
    endpoints.with_initializer(vec![0_u8, 1])?;
    let mut couplings = Tensor::declare([edges])?.with_representation::<i16>()?;
    couplings.with_initializer(vec![4_i16])?;
    let mut fields = Tensor::declare([sites])?.with_representation::<i32>()?;
    fields.with_initializer(vec![2_i32, -3])?;
    let context = ExecutionContext::cpu()?;
    let prepared = State::declare()
        .include(&spins)
        .include(&endpoints)
        .include(&couplings)
        .include(&fields)
        .prepare(&context)?;
    let energy = prepared.prepare_observation(IsingEnergy::declare(
        &spins, &endpoints, &couplings, &fields,
    ))?;
    let run = prepared.instantiate()?;
    for _ in 0..3 {
        assert_eq!(run.observe(&energy)?.native_value::<i128>()?, -1);
    }
    Ok(())
}

#[test]
fn ising_measurement_revalidates_edited_topology_and_rejects_duplicates() -> Result<()> {
    let sites = Axis::with_length(3)?;
    let edges = Axis::with_length(2)?;
    let mut spins = Tensor::declare([sites.clone()])?.with_representation::<i8>()?;
    spins.with_initializer(vec![1_i8, -1, 1])?;
    let mut endpoints =
        Tensor::declare([edges.clone(), Axis::with_length(2)?])?.with_representation::<u8>()?;
    endpoints.with_initializer(vec![0_u8, 1, 1, 2])?;
    let mut couplings = Tensor::declare([edges])?.with_representation::<i16>()?;
    couplings.with_initializer(vec![4_i16, 2])?;
    let mut fields = Tensor::declare([sites])?.with_representation::<i32>()?;
    fields.with_initializer(vec![0_i32; 3])?;
    let mut kernel = KernelUpdate::declare("replace test topology")?;
    let destination = kernel.write_result_to(&mut endpoints);
    let edit = kernel.with_implementation(move |_| {
        let destination = destination.clone();
        Ok(PreparedKernel::new(move |_| {
            let destination = destination.clone();
            let mut calls = 0;
            Ok(
                move |_: &KernelInputs<'_>, output: &mut KernelOutputs<'_>| {
                    calls += 1;
                    output.write(&destination, |values: &mut [u8]| {
                        values.copy_from_slice(if calls == 1 {
                            &[0, 2, 1, 2]
                        } else {
                            &[0, 2, 0, 2]
                        });
                        Ok(())
                    })
                },
            )
        }))
    })?;
    let context = ExecutionContext::cpu_with_resources(CpuResources::bounded(2)?, None)?;
    let prepared = State::declare()
        .include(&spins)
        .include(&endpoints)
        .include(&couplings)
        .include(&fields)
        .with_transition(UpdatePlan::ordered((edit,)))
        .prepare(&context)?;
    let energy = prepared.prepare_observation(IsingEnergy::declare(
        &spins, &endpoints, &couplings, &fields,
    ))?;
    let mut run = prepared.instantiate()?;
    assert_eq!(run.observe(&energy)?.native_value::<i128>()?, 6);
    run.execute()?;
    assert_eq!(run.observe(&energy)?.native_value::<i128>()?, -2);
    assert_eq!(run.observe(&energy)?.native_value::<i128>()?, -2);
    run.execute()?;
    let error = run.observe(&energy).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("duplicate Ising interaction edge"),
        "{error}"
    );
    assert_eq!(run.completed_steps(), 2);
    Ok(())
}
