//! Independent reference checks through the public staged interface.
#![cfg(feature = "chain")]

use staged_physics::{
    Axis, Dimensional, Dimensionless, Displacement, Mass, Model, Result, RungeKutta4, Stiffness,
    TimeStep, Velocity,
    compute::{Cpu, Error, ExecutionContext, Gpu, Inputs, Program, Required},
};

// Only tests import the original whole-array reference. The staged library uses no fixture code.
#[path = "../verification/w01/src/reference.rs"]
mod reference;

#[derive(Clone)]
struct State {
    q: Vec<f64>,
    v: Vec<f64>,
}
impl State {
    fn zeros(n: usize) -> Self {
        Self {
            q: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
    fn initial(n: usize) -> Self {
        if n == 3 {
            return Self {
                q: vec![1.0, 0.0, 0.0],
                v: vec![0.0; 3],
            };
        }
        let mut y = Self::zeros(n);
        for i in 0..n {
            let t = f64::from(u32::try_from(i).unwrap());
            y.q[i] = (t - 1.5) / 32.0;
            y.v[i] = (0.5 - t) / 64.0;
        }
        y
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn coupled_and_decoupled_trajectories_share_the_same_plan() -> Result<()> {
    for n in [1, 2, 3, 4, 5, 17, 257] {
        let model = Model::declare(Dimensionless);
        let axis = Axis::with_length(n)?;
        let mut q = Displacement::declare(&model, &axis)?;
        let mut v = Velocity::declare(&model, &axis)?;
        let chain = model.spring_chain(1.0, 1.0)?;
        let e = chain.energy(&q, &v)?;
        let initial = e.at_initialization();
        let evolution = chain
            .dynamics(&mut q, &mut v)?
            .integrate(RungeKutta4, 1.0 / 64.0)?;
        let program = Program::declare()
            .transition(evolution)
            .retain(&initial)
            .retain(&e);
        let plan = program.prepare(&ExecutionContext::declare())?;
        assert_eq!(
            (
                plan.input_count(),
                plan.state_count(),
                plan.retained_count()
            ),
            (3, 2, 2)
        );
        assert_eq!(plan.instructions().len(), 1);
        assert_eq!(plan.instructions()[0].device(), Cpu);
        assert_eq!(plan.instructions()[0].targets().len(), 2);
        assert_eq!(plan.storage_bytes(), (4 * n + 2) * size_of::<f64>());
        assert!(matches!(
            program.prepare(&ExecutionContext::declare().select_device(Required(Gpu))),
            Err(Error::DeviceUnavailable { device: Gpu, .. })
        ));
        let make_run = |coupling| {
            let state = State::initial(n);
            let mut inputs = Inputs::new();
            q.bind(&mut inputs, state.q)?;
            v.bind(&mut inputs, state.v)?;
            chain.bind_coupling(&mut inputs, coupling)?;
            plan.instantiate(inputs)
        };
        let untouched = make_run(0.0)?;
        for c in [1.0, 0.0, 0.25] {
            let mut run = make_run(c)?;
            let mut expected = State::initial(n);
            let baseline = reference::energy(&expected, c);
            for i in 0..=64 {
                assert_eq!(
                    bits(&run.observe(q.field())?),
                    bits(&expected.q),
                    "q n={n} step={i} c={c}"
                );
                assert_eq!(
                    bits(&run.observe(v.field())?),
                    bits(&expected.v),
                    "v n={n} step={i} c={c}"
                );
                assert_eq!(
                    run.observe(&e)?.to_bits(),
                    reference::energy(&expected, c).to_bits()
                );
                assert_eq!(run.observe(&initial)?.to_bits(), baseline.to_bits());
                if i < 64 {
                    run.execute()?;
                    reference::step(&mut expected, c, 1.0 / 64.0);
                }
            }
            let mut resumed = make_run(0.0)?;
            let mut first = make_run(c)?;
            first.execute_steps(9)?;
            resumed.restore(&first.checkpoint())?;
            resumed.execute_steps(55)?;
            assert_eq!(bits(&resumed.observe(q.field())?), bits(&expected.q));
            assert_eq!(bits(&resumed.observe(v.field())?), bits(&expected.v));
            assert_eq!(resumed.observe(&initial)?.to_bits(), baseline.to_bits());
            assert_eq!(resumed.completed_steps(), 64);
        }
        assert_eq!(untouched.completed_steps(), 0);
        assert_eq!(untouched.observe(q.field())?, State::initial(n).q);
    }
    Ok(())
}

#[test]
fn dimensional_parameters_and_energy_count_each_link_once() -> Result<()> {
    let model = Model::declare(Dimensional);
    let axis = Axis::with_length(2)?;
    let mut x = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(Mass(2.0), Stiffness(4.0))?;
    let energy = chain.energy(&x, &v)?;
    let step = chain
        .dynamics(&mut x, &mut v)?
        .integrate(RungeKutta4, TimeStep(0.125))?;
    let plan = Program::declare()
        .transition(step)
        .retain(&energy)
        .prepare(&ExecutionContext::declare())?;
    let mut inputs = Inputs::new();
    x.bind(&mut inputs, [1.0, 3.0])?;
    v.bind(&mut inputs, [0.0, 2.0])?;
    chain.bind_coupling(&mut inputs, Stiffness(5.0))?;
    let mut run = plan.instantiate(inputs)?;
    // K = 4, local spring potential = 20, bond potential = 10.
    assert_eq!(run.observe(&energy)?, 34.0);
    run.execute()?;
    assert!(run.observe(v.field())?[0] > 0.0);
    Ok(())
}

#[test]
fn invalid_parameters_and_unaligned_fields_fail_early() -> Result<()> {
    let model = Model::declare(Dimensionless);
    let axis = Axis::with_length(3)?;
    let mut x = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &Axis::with_length(3)?)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    assert!(chain.energy(&x, &v).is_err());
    assert!(chain.dynamics(&mut x, &mut v).is_err());
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(model.spring_chain(bad, 1.0).is_err());
        assert!(model.spring_chain(1.0, bad).is_err());
        assert!(chain.bind_coupling(&mut Inputs::new(), bad).is_err());
    }
    assert!(model.spring_chain(0.0, 1.0).is_err());
    assert!(model.spring_chain(1.0, 0.0).is_err());
    assert!(x.bind(&mut Inputs::new(), [f64::NAN; 3]).is_err());
    Ok(())
}

#[test]
fn non_finite_trial_cannot_publish_either_field() -> Result<()> {
    let model = Model::declare(Dimensionless);
    let axis = Axis::with_length(2)?;
    let mut x = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let step = chain
        .dynamics(&mut x, &mut v)?
        .integrate(RungeKutta4, 1.0)?;
    let plan = Program::declare()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut data = Inputs::new();
    x.bind(&mut data, [f64::MAX, -f64::MAX])?;
    v.bind(&mut data, [0.0, 1.0])?;
    chain.bind_coupling(&mut data, 1.0)?;
    let mut run = plan.instantiate(data)?;
    assert!(matches!(
        run.execute(),
        Err(Error::Execution {
            completed_steps: 0,
            ..
        })
    ));
    assert_eq!(run.observe(x.field())?, [f64::MAX, -f64::MAX]);
    assert_eq!(run.observe(v.field())?, [0.0, 1.0]);
    Ok(())
}

#[test]
fn three_mass_solution_matches_each_resolution_of_the_modal_check() -> Result<()> {
    // reference::continuous_limit checks the errors and rates at these resolutions.
    let model = Model::declare(Dimensionless);
    let axis = Axis::with_length(3)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let energy = chain.energy(&q, &v)?;
    for steps in [16_u32, 32, 64] {
        let dt = 1.0 / f64::from(steps);
        let transition = chain.dynamics(&mut q, &mut v)?.integrate(RungeKutta4, dt)?;
        let plan = Program::declare()
            .transition(transition)
            .retain(&energy)
            .prepare(&ExecutionContext::declare())?;
        for coupling in [0.0, 1.0] {
            let mut expected = State::initial(3);
            let mut data = Inputs::new();
            q.bind(&mut data, expected.q.clone())?;
            v.bind(&mut data, expected.v.clone())?;
            chain.bind_coupling(&mut data, coupling)?;
            let mut run = plan.instantiate(data)?;
            assert_eq!(run.observe(&energy)?, (1.0 + coupling) / 2.0);
            run.execute_steps(u64::from(steps))?;
            for _ in 0..steps {
                reference::step(&mut expected, coupling, dt);
            }
            assert_eq!(bits(&run.observe(q.field())?), bits(&expected.q));
            assert_eq!(bits(&run.observe(v.field())?), bits(&expected.v));
        }
    }
    Ok(())
}
