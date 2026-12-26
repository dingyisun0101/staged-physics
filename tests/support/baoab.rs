//! Verify complete Langevin trajectories against a five-pass solver. The
//! reference assembles each bond once and uses analytic bath coefficients.
use super::{State, bits, reference};
use staged_physics::{
    Axis, Baoab, Dimensional, Dimensionless, Displacement, FrictionRate, Mass, Model, Stiffness,
    ThermalEnergy, TimeStep, Velocity,
    compute::{Error, ExecutionContext, Gpu, Inputs, Required},
    math::random::{ExperimentRng, NormalTransform, Purpose, Stream},
};

type Test = Result<(), Box<dyn std::error::Error>>;

const DT: f64 = 1.0 / 16.0;
const C: f64 = 0.25;

/// For unit mass and tether, add equal and opposite spring forces.
fn kick(state: &mut State) {
    let mut force: Vec<_> = state.q.iter().map(|x| -x).collect();
    for (i, pair) in state.q.windows(2).enumerate() {
        let bond = C * (pair[1] - pair[0]);
        force[i] += bond;
        force[i + 1] -= bond;
    }
    for (v, f) in state.v.iter_mut().zip(force) {
        *v += (DT / 2.0) * f;
    }
}

fn drift(state: &mut State) {
    for (q, v) in state.q.iter_mut().zip(&state.v) {
        *q += (DT / 2.0) * v;
    }
}

/// gamma h = log(2), k_B T / m = 1. The complete O step has
/// independent variance 3/4. The optional jump follows the last kick.
fn reference_step(state: &mut State, normal: &[f64], impulses: &[f64]) {
    kick(state);
    drift(state);
    for (v, z) in state.v.iter_mut().zip(normal) {
        *v = 0.5 * *v + 0.75_f64.sqrt() * z;
    }
    drift(state);
    kick(state);
    for (v, j) in state.v.iter_mut().zip(impulses) {
        *v += j;
    }
}

/// Exercise a bare integrator and composition with a genuine jump on a
/// different purpose. The two counters start at different logical events.
#[test]
fn full_chain_and_post_step_impulses_match_every_boundary() -> Test {
    let normal = Purpose::named("baoab.bath.v1").standard_normal_f64(NormalTransform::Host);
    let coin = Purpose::named("baoab.jump.v1").word(0);
    let experiment = ExperimentRng::splitmix64_v1(
        73,
        [
            Stream::paired("first", 1, "fixture"),
            Stream::paired("second", 1, "fixture"),
        ],
        [normal.purpose(), coin.purpose()],
    )?;
    let normals = experiment.bind("second", 1, normal)?.host()?;
    let signs = experiment.bind("second", 1, coin)?.host()?;
    for (n, with_jumps) in [(1, false), (2, true), (3, false), (257, false), (257, true)] {
        let mut heat = normal.events(crate::resolved::manifest())?;
        let mut jumps = coin.events(crate::resolved::manifest())?;
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let axis = Axis::with_length(n)?;
        let mut q = Displacement::declare(&model, &axis)?;
        let mut v = Velocity::declare(&model, &axis)?;
        let chain = model.spring_chain(1.0, 1.0)?;
        let energy = chain.energy(&q, &v)?;
        let initial = energy.at_initialization();
        let evolution = chain
            .dynamics(&mut q, &mut v)?
            .langevin(std::f64::consts::LN_2 / DT, 1.0)?
            .integrate(Baoab, DT, &mut heat)?;
        let mut program = crate::resolved::manifest()
            .program()
            .transition(evolution)
            .retain(&initial)
            .retain(&energy);
        if with_jumps {
            let impulse = chain.impulses(&mut v, &mut jumps, 1.0 / 32.0, |word| {
                word.bit::<63>().select(1.0, -1.0)
            })?;
            program = program.transition(impulse);
        }
        assert!(matches!(
            program.prepare(&ExecutionContext::declare().select_device(Required(Gpu))),
            Err(Error::DeviceUnavailable { device: Gpu, .. })
        ));
        let plan = program.prepare(&ExecutionContext::declare())?;
        let mut expected = State::initial(n);
        let baseline = reference::energy(&expected, C).to_bits();
        let inputs = |case, jump_start| -> staged_physics::Result<_> {
            let mut data = Inputs::new();
            q.bind(&mut data, expected.q.as_slice())?;
            v.bind(&mut data, expected.v.as_slice())?;
            chain.bind_coupling(&mut data, C)?;
            heat.bind(&mut data, &experiment, case, 1, 5)?;
            if with_jumps {
                jumps.bind(&mut data, &experiment, case, 1, jump_start)?;
            }
            plan.instantiate(data)
        };
        let mut run = inputs("first", 9)?;
        let mut batch = inputs("second", 9)?;
        batch.execute_steps(64)?;
        let mut schema = plan.checkpoint_schema("baoab-thermal", 1)?;
        schema.field("q", q.field())?;
        schema.field("v", v.field())?;
        schema.initial("initial-energy", &initial)?;
        chain.checkpoint_coupling(&mut schema, "coupling")?;
        heat.checkpoint(&mut schema, "bath.seed", "bath.next")?;
        if with_jumps {
            jumps.checkpoint(&mut schema, "jump.seed", "jump.next")?;
            let mut late = inputs("first", u64::MAX - 1)?;
            late.execute()?;
            let before = schema.export(&late.checkpoint()?)?;
            for _ in 0..2 {
                assert!(
                    matches!(late.execute(),Err(Error::Execution{completed_steps:1,cause,..}) if *cause == Error::StepOverflow)
                );
                assert_eq!(schema.export(&late.checkpoint()?)?, before);
            }
        }
        for step in 0..64 {
            let mut z = vec![0.0; n];
            let mut impulses = Vec::new();
            for (i, draw) in z.iter_mut().enumerate() {
                let item = u64::try_from(i)?;
                *draw = normals.at(step + 5).sample(item, 0);
                if with_jumps {
                    let sign = signs.at(step + 9).sample(item, 0);
                    impulses.push(if sign >= 1 << 63 { 0.03125 } else { -0.03125 });
                }
            }
            reference_step(&mut expected, &z, &impulses);
            run.execute()?;
            assert_eq!(run.completed_steps(), step + 1);
            assert_eq!(bits(&run.observe(q.field())?), bits(&expected.q));
            assert_eq!(bits(&run.observe(v.field())?), bits(&expected.v));
            assert_eq!(run.observe(&initial)?.to_bits(), baseline);
            assert_eq!(
                run.observe(&energy)?.to_bits(),
                reference::energy(&expected, C).to_bits()
            );
            assert_eq!(run.observe(heat.next_event())?, [step + 6]);
            if with_jumps {
                assert_eq!(run.observe(jumps.next_event())?, [step + 10]);
            }
            if step == 18 {
                let saved = schema.export(&run.checkpoint()?)?;
                run = schema.import(&saved)?.into_run()?;
            }
        }
        assert_eq!(
            schema.export(&run.checkpoint()?)?,
            schema.export(&batch.checkpoint()?)?
        );
    }
    Ok(())
}

#[test]
fn dimensional_verlet_and_cold_bath_limits() -> Test {
    let normal = Purpose::named("limit").standard_normal_f64(NormalTransform::Host);
    let e = ExperimentRng::splitmix64_v1(37, [Stream::independent("x", 0)], [normal.purpose()])?;
    // Unit initial speed, m=2 and k=4. The first kick gives 7/8.
    // At zero thermal energy the second case halves it before drifting.
    for (rate, theta, expected_q, expected_v) in [
        (0.0, 6.0, 0.6875, 0.53125),
        (2.0 * std::f64::consts::LN_2, 0.0, 0.578125, 0.1484375),
    ] {
        let mut heat = normal.events(crate::resolved::manifest())?;
        let model = Model::resolve(crate::resolved::manifest(), Dimensional).unwrap();
        let axis = Axis::with_length(1)?;
        let mut q = Displacement::declare(&model, &axis)?;
        let mut v = Velocity::declare(&model, &axis)?;
        let chain = model.spring_chain(Mass(2.0), Stiffness(4.0))?;
        let step = chain
            .dynamics(&mut q, &mut v)?
            .langevin(FrictionRate(rate), ThermalEnergy(theta))?
            .integrate(Baoab, TimeStep(0.5), &mut heat)?;
        let plan = crate::resolved::manifest()
            .program()
            .transition(step)
            .prepare(&ExecutionContext::declare())?;
        let start = |first| -> staged_physics::Result<_> {
            let mut data = Inputs::new();
            q.bind(&mut data, [0.25])?;
            v.bind(&mut data, [1.0])?;
            chain.bind_coupling(&mut data, Stiffness(0.0))?;
            heat.bind(&mut data, &e, "x", 0, first)?;
            plan.instantiate(data)
        };
        let mut run = start(0)?;
        run.execute()?;
        assert_eq!(run.observe(q.field())?, [expected_q]);
        assert_eq!(run.observe(v.field())?, [expected_v]);
        assert_eq!(run.observe(heat.next_event())?, [1]);
        let mut end = start(u64::MAX)?;
        assert!(
            matches!(end.execute(),Err(Error::Execution{cause,..}) if *cause == Error::StepOverflow)
        );
        assert_eq!(end.observe(heat.next_event())?, [u64::MAX]);
        assert_eq!(end.observe(q.field())?, [0.25]);
        assert_eq!(end.observe(v.field())?, [1.0]);
    }
    Ok(())
}

#[test]
fn incompatible_samplers_and_parameters_fail_before_preparation() -> Test {
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(1)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let mut heat = Purpose::named("normal")
        .standard_normal_f64(NormalTransform::Host)
        .events(crate::resolved::manifest())?;
    let mut wrong = Purpose::named("uniform")
        .unit_f64(0)
        .events(crate::resolved::manifest())?;
    assert!(chain.dynamics(&mut q, &mut v)?.langevin(-1.0, 1.0).is_err());
    assert!(
        chain
            .dynamics(&mut q, &mut v)?
            .langevin(1.0, f64::NAN)
            .is_err()
    );
    assert!(
        chain
            .dynamics(&mut q, &mut v)?
            .langevin(1.0, 1.0)?
            .integrate(Baoab, 0.0, &mut heat)
            .is_err()
    );
    assert!(
        chain
            .dynamics(&mut q, &mut v)?
            .langevin(1.0, 1.0)?
            .integrate(Baoab, DT, &mut wrong)
            .is_err()
    );
    Ok(())
}

/// A unit oscillator started at rest has exact state (cos(1), -sin(1))
/// at t=1. In the undamped limit the leading global error scales with h².
#[test]
fn verlet_limit_converges_at_fixed_time() -> Test {
    let normal = Purpose::named("convergence").standard_normal_f64(NormalTransform::Host);
    let e =
        ExperimentRng::splitmix64_v1(21, [Stream::independent("limit", 0)], [normal.purpose()])?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(1)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let mut errors = Vec::new();
    for n in [16_u32, 32, 64] {
        let mut heat = normal.events(crate::resolved::manifest())?;
        let step = chain
            .dynamics(&mut q, &mut v)?
            .langevin(0.0, 1.0)?
            .integrate(Baoab, 1.0 / f64::from(n), &mut heat)?;
        let plan = crate::resolved::manifest()
            .program()
            .transition(step)
            .prepare(&ExecutionContext::declare())?;
        let mut data = Inputs::new();
        q.bind(&mut data, [1.0])?;
        v.bind(&mut data, [0.0])?;
        chain.bind_coupling(&mut data, 0.0)?;
        heat.bind(&mut data, &e, "limit", 0, 0)?;
        let mut run = plan.instantiate(data)?;
        run.execute_steps(u64::from(n))?;
        let dq = run.observe(q.field())?[0] - 1.0_f64.cos();
        let dv = run.observe(v.field())?[0] + 1.0_f64.sin();
        errors.push(dq.hypot(dv));
    }
    // Halving h should quarter the combined error. At h=1/64 use
    // 0.125 h² as a conservative upper bound for this initial state.
    assert!(
        errors
            .windows(2)
            .all(|pair| (3.95..4.05).contains(&(pair[0] / pair[1]))),
        "{errors:?}"
    );
    assert!(errors[2] < 0.125 / 4096.0, "{errors:?}");
    Ok(())
}

/// Independent one-step check with non-unit mass and temperature. Choose
/// gamma h = ln(2), theta/m = 3 so the exact bath scale is 3/2.
#[test]
fn thermal_scale_uses_the_declared_mass_and_entire_interval() -> Test {
    let normal = Purpose::named("thermal").standard_normal_f64(NormalTransform::Host);
    let e = ExperimentRng::splitmix64_v1(7, [Stream::independent("mass", 0)], [normal.purpose()])?;
    let mut events = normal.events(crate::resolved::manifest())?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensional).unwrap();
    let axis = Axis::with_length(3)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(Mass(2.0), Stiffness(4.0))?;
    let step = chain
        .dynamics(&mut q, &mut v)?
        .langevin(
            FrictionRate(2.0 * std::f64::consts::LN_2),
            ThermalEnergy(6.0),
        )?
        .integrate(Baoab, TimeStep(0.5), &mut events)?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut data = Inputs::new();
    q.bind(&mut data, [0.25; 3])?;
    v.bind(&mut data, [1.0; 3])?;
    chain.bind_coupling(&mut data, Stiffness(0.0))?;
    events.bind(&mut data, &e, "mass", 0, 0)?;
    let mut run = plan.instantiate(data)?;
    run.execute()?;
    let draws = e.bind("mass", 0, normal)?.host()?.at(0);
    let positions = run.observe(q.field())?;
    let speeds = run.observe(v.field())?;
    for i in 0..3 {
        let z = draws.sample(u64::try_from(i)?, 0);
        // Add the bath's linear response to the cold solution above.
        let expected_q = 0.578125 + 0.375 * z;
        let expected_v = 0.1484375 + 1.3125 * z;
        let tolerance = 16.0 * f64::EPSILON * (1.0 + z.abs());
        assert!((positions[i] - expected_q).abs() < tolerance);
        assert!((speeds[i] - expected_v).abs() < tolerance);
    }
    Ok(())
}
