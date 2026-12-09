//! Independent lower-layer laws and clocks, without a particle/model dependency.
#![cfg(feature = "cpu")]
use staged_physics::prelude::*;

#[test]
fn standalone_law_and_late_batch_bind_once() -> Result<()> {
    let spring = Spring::declare()?;
    let distance = Scalar::declare()?.with_representation::<f64>()?;
    let mut force = Scalar::declare()?;
    force.with_initializer(zeros())?;
    let update = spring.radial_force(&distance).write_result_to(&mut force)?;
    let program = UpdatePlan::ordered((update,));
    let sources = Initializers::new()
        .with_initializer(spring.stiffness(), real!(3))?
        .with_initializer(spring.rest_length(), real!(2))?
        .with_initializer(&distance, 4_f64)?;
    let prepared = program.prepare_from(sources, &ExecutionContext::cpu()?)?;
    assert_eq!(prepared.representation_of(spring.stiffness())?, "f64");
    let mut first = prepared.instantiate()?;
    let second = prepared.instantiate()?;
    first.execute()?;
    assert_eq!(first.observe(&force)?.native_value::<f64>()?, -6.0);
    assert_eq!(second.observe(&force)?.native_value::<f64>()?, 0.0);
    let checkpoint = first.checkpoint("standalone-hooke:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&checkpoint, "standalone-hooke:v1")?;
    restored.execute()?;
    assert_eq!(restored.observe(&force)?.native_value::<f64>()?, -6.0);
    Ok(())
}

#[test]
fn power_law_defaults_to_f32_and_rejects_singularity() -> Result<()> {
    let mut law = PowerLaw::declare()?;
    law.strength_mut().with_initializer(real!(8))?;
    law.exponent_mut().with_initializer(real!(2))?;
    let mut distance = Scalar::declare()?;
    distance.with_initializer(real!(2))?;
    let mut force = Scalar::declare()?;
    force.with_initializer(zeros())?;
    let mut program =
        UpdatePlan::ordered((law.radial_force(&distance).write_result_to(&mut force)?,));
    program.materialize(&ExecutionContext::cpu()?)?;
    program.execute()?;
    assert_eq!(force.observe()?.native_value::<f32>()?, 2.0);
    let mut zero = Scalar::declare()?;
    zero.with_initializer(real!(0))?;
    let mut result = Scalar::declare()?;
    result.with_initializer(zeros())?;
    let invalid = UpdatePlan::ordered((law.radial_force(&zero).write_result_to(&mut result)?,));
    // Independent preparation is necessary because the law is already a live owner.
    let prepared = invalid.prepare(&ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    assert!(
        run.execute()
            .unwrap_err()
            .to_string()
            .contains("zero separation")
    );
    assert!(run.execute().is_err());
    Ok(())
}

#[test]
fn physical_clock_restores_and_rejects_nonpositive_steps() -> Result<()> {
    let mut clock = Clock::declare()?;
    clock.time_mut().with_initializer(real!(0))?;
    clock.transitions_mut().with_initializer(integer!(0))?;
    let mut step = Scalar::declare()?;
    step.with_initializer(real!(0.125))?;
    let prepared = UpdatePlan::ordered((advance_clock(&mut clock, &step)?,))
        .prepare(&ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    for _ in 0..3 {
        run.execute()?;
    }
    assert_eq!(run.observe(clock.time())?.native_value::<f32>()?, 0.375);
    assert_eq!(run.observe(clock.transitions())?.native_value::<u64>()?, 3);
    let saved = run.checkpoint("clock:v1")?;
    let mut restored = prepared.instantiate_from_checkpoint(&saved, "clock:v1")?;
    restored.execute()?;
    assert_eq!(
        restored
            .observe(clock.transitions())?
            .native_value::<u64>()?,
        4
    );
    let mut zero = Scalar::declare()?;
    zero.with_initializer(real!(0))?;
    let mut invalid = UpdatePlan::ordered((advance_clock(&mut clock, &zero)?,))
        .prepare(&ExecutionContext::cpu()?)?
        .instantiate()?;
    assert!(
        invalid
            .execute()
            .unwrap_err()
            .to_string()
            .contains("strictly positive")
    );
    Ok(())
}

#[test]
fn fixed_precision_conflict_is_an_error() -> Result<()> {
    let mut law = Spring::declare()?;
    law.stiffness_mut().with_initializer(1_f32)?;
    law.rest_length_mut().with_initializer(real!(0))?;
    let mut distance = Scalar::declare()?;
    distance.with_initializer(1_f64)?;
    let mut output = Scalar::declare()?;
    output.with_initializer(zeros())?;
    let program =
        UpdatePlan::ordered((law.radial_force(&distance).write_result_to(&mut output)?,));
    assert!(program.prepare(&ExecutionContext::cpu()?).is_err());
    Ok(())
}
