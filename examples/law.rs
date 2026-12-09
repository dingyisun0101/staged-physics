//! A physical law can be used without particles or a simulation model.
use staged_physics::prelude::*;
fn main() -> Result<()> {
    let spring = Spring::declare()?;
    let distance = Scalar::declare()?;
    let mut force = Scalar::declare()?;
    let program =
        UpdatePlan::ordered((spring.radial_force(&distance).write_result_to(&mut force)?,));
    // Declaration and initialization may live in separate application modules.
    let initializers = Initializers::new()
        .with_initializer(spring.stiffness(), real!(3))?
        .with_initializer(spring.rest_length(), real!(2))?
        .with_initializer(&distance, real!(4))?
        .with_initializer(&force, zeros())?;
    let prepared = program.prepare_from(initializers, &ExecutionContext::cpu()?)?;
    let mut run = prepared.instantiate()?;
    run.execute()?;
    assert_eq!(run.observe(&force)?.native_value::<f32>()?, -6.0);
    Ok(())
}
