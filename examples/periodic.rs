//! Three sites, two columns and both Euler orders, with exact binary fractions.
use staged_physics::{
    Mass, Stiffness, TimeStep,
    compute::*,
    periodic::{Euler, Planes, Step},
};
fn main() -> ExecutionResult<()> {
    let precision = if std::env::args().any(|v| v == "--single") {
        Precision::Single
    } else {
        Precision::Double
    };
    let ctx = ExecutionContext::declare().with_precision(precision);
    specialize!(ctx.manifest(), |fields, Real| {
        for method in [Euler::Forward, Euler::Symplectic] {
            let initial = Planes {
                position: vec![1., 2., 0., 2., 0., 2.],
                velocity: vec![0.; 6],
            };
            let dynamics = Step {
                mass: Mass(2. as Real),
                stiffness: Stiffness(4.),
                dt: TimeStep(0.25),
                method,
            };
            let rings = dynamics.manifest(fields, [3, 2], initial)?;
            let ctx = ctx.clone();
            let ctx = if std::env::args().any(|v| v == "--gpu") {
                ctx.require_gpu()
            } else {
                ctx
            };
            let mut run = rings.start(&ctx)?;
            run.advance(1)?;
            let out = rings.sample(run.state())?;
            assert_eq!(out.velocity(), &[-1., 0., 0.5, 0., 0.5, 0.]);
            let expected = if method == Euler::Forward {
                [1., 2., 0., 2., 0., 2.]
            } else {
                [0.75, 2., 0.125, 2., 0.125, 2.]
            };
            assert_eq!(out.position(), &expected);
            println!("{:?}", run.state().execution_report());
        }
        Ok(())
    })
}
