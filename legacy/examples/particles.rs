//! Physical composition retains the ordinary mathematical initialization lifecycle.
use staged_physics::prelude::*;
fn main() -> Result<()> {
    let mut particles = Particles::declare(
        Axis::with_length(2)?.with_name("particle")?,
        Axis::with_labels(["x"])?.with_name("component")?,
    )?;
    let springs = SpringNetwork::declare(particles.particle_axis().clone(), Axis::with_length(1)?)?;
    let mut clock = Clock::declare()?;
    let time_step = Scalar::declare()?;
    let program = ParticleDynamics::declare(EulerScheme::SemiImplicit).transition(
        &mut particles,
        &springs,
        None,
        &mut clock,
        &time_step,
    )?;
    let initializers = Initializers::new()
        .with_initializer(particles.positions(), real!([[0.25], [0.75]]))?
        .with_initializer(particles.velocities(), zeros())?
        .with_initializer(particles.accelerations(), zeros())?
        .with_initializer(particles.inverse_masses(), ones())?
        .with_initializer(particles.alive(), constant(true))?
        .with_initializer(particles.rigid(), constant(false))?
        .with_initializer(springs.endpoint_ordinals(), vec![0_u8, 1])?
        .with_initializer(springs.stiffness(), real!([1]))?
        .with_initializer(springs.rest_length(), real!([0.4]))?
        .with_initializer(springs.active(), constant(true))?
        .with_initializer(springs.window(), constant(false))?
        .with_initializer(springs.minimum(), zeros())?
        .with_initializer(springs.maximum(), zeros())?
        .with_initializer(clock.time(), real!(0))?
        .with_initializer(clock.transitions(), integer!(0))?
        .with_initializer(&time_step, real!(0.01))?;
    let prepared = program.prepare_from(initializers, &ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    run.execute()?;
    assert_eq!(run.observe(clock.transitions())?.native_value::<u64>()?, 1);
    Ok(())
}
