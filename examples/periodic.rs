//! Three sites, two columns and both Euler orders, with exact binary fractions.
use staged_physics::{
    Mass, Stiffness, TimeStep,
    compute::*,
    periodic::{Euler, program},
};
fn main() -> Result<()> {
    for method in [Euler::Forward, Euler::Symplectic] {
        let mut state = Field::new([2, 3, 2])?;
        let mut inputs = Inputs::new();
        inputs.bind_shaped(
            &state,
            [2, 3, 2],
            vec![1., 2., 0., 2., 0., 2., 0., 0., 0., 0., 0., 0.],
        )?;
        let program = program(&mut state, Mass(2.), Stiffness(4.), TimeStep(0.25), method)?;
        let ctx = ExecutionContext::declare();
        let ctx = if std::env::args().any(|v| v == "--gpu") {
            ctx.require_gpu()
        } else {
            ctx
        };
        let mut run = program.start(&ctx, inputs)?;
        run.execute()?;
        let out = run.observe(&state)?;
        assert_eq!(&out[6..], &[-1., 0., 0.5, 0., 0.5, 0.]);
        let expected = if method == Euler::Forward {
            [1., 2., 0., 2., 0., 2.]
        } else {
            [0.75, 2., 0.125, 2., 0.125, 2.]
        };
        assert_eq!(&out[..6], &expected);
        println!("{:?}", run.execution_report());
    }
    Ok(())
}
