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

#[test]
fn periodic_program_preserves_spring_constraints_and_drift_order() -> ExecutionResult<()> {
    use staged_physics::periodic::program;
    for precision in [Precision::Single, Precision::Double] {
        let ctx = ExecutionContext::declare().with_precision(precision);
        specialize!(ctx.manifest(), |fields, Real| {
            let prepare = |field: &mut Field<Real>, mass, k, dt, order| {
                program(field, Mass(mass), Stiffness(k), TimeStep(dt), order)
            };
            for shape in [[1, 3, 1], [2, 2, 1]] {
                let mut field = fields.real(shape)?;
                assert!(matches!(
                    prepare(&mut field, 1., 1., 0.5, Euler::Forward),
                    Err(Error::ShapeMismatch)
                ));
            }
            for (mass, k, dt) in [
                (0., 1., 0.5),
                (1., -1., 0.5),
                (1., 1., 0.),
                (1., Real::NAN, 0.5),
            ] {
                let mut field = fields.real([2, 3, 1])?;
                assert!(prepare(&mut field, mass, k, dt, Euler::Forward).is_err());
            }
            for (order, expected) in [
                (Euler::Forward, [2., 0., 0., 1., 0.5, 0.5]),
                (Euler::Symplectic, [1.5, 0.25, 0.25, 1., 0.5, 0.5]),
            ] {
                let shape = [2, 3, 1];
                let mut field = fields.real(shape)?;
                let program = prepare(&mut field, 2., 2., 0.5, order)?;
                let mut inputs = Inputs::new();
                inputs.bind_shaped(&field, shape, vec![1., 0., 0., 2., 0., 0.])?;
                let mut run = ctx.start(&program, &inputs)?;
                run.advance(1)?;
                assert_eq!(run.state().observe(&field)?, expected);
            }
        });
    }
    Ok(())
}
