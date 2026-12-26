//! Named planes retain the same host ordering at both widths.
#![cfg(feature = "chain")]
use staged_physics::{
    Mass, Stiffness, TimeStep,
    compute::*,
    periodic::{Euler, Planes, Step},
};

#[test]
fn planes_are_checked_independently_and_sampled_together() -> ExecutionResult<()> {
    for precision in [Precision::Single, Precision::Double] {
        let ctx = ExecutionContext::declare().with_precision(precision);
        specialize!(ctx.manifest(), |fields, Real| {
            let drift = || Step {
                mass: Mass(2. as Real),
                stiffness: Stiffness(4.),
                dt: TimeStep(0.25),
                method: Euler::Symplectic,
            };
            let wrong = Planes {
                position: vec![0.; 2],
                velocity: vec![0.; 4],
            };
            assert!(matches!(
                drift().manifest(fields, [3, 1], wrong),
                Err(Error::LengthMismatch)
            ));
            let initial = Planes {
                position: vec![1., 2., 0., 2., 0., 2.],
                velocity: vec![0.; 6],
            };
            let batch = drift().manifest(fields, [3, 2], initial)?;
            let mut run = batch.start(&ctx)?;
            run.advance(1)?;
            let out = batch.sample(run.state())?;
            assert_eq!(out.position(), &[0.75, 2., 0.125, 2., 0.125, 2.]);
            assert_eq!(out.velocity(), &[-1., 0., 0.5, 0., 0.5, 0.]);
        });
    }
    Ok(())
}
