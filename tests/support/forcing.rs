//! Independent reference schedules for discrete jumps and isolated thermal evolution.
use super::{State, bits, reference};
use staged_physics::{
    Axis, Dimensional, Dimensionless, Displacement, FrictionRate, Impulse, Mass, Model,
    RungeKutta4, Stiffness, ThermalEnergy, TimeStep, Velocity,
    compute::{Error, ExecutionContext, Gpu, Inputs, Required},
    math::random::{ExperimentRng, NormalTransform, Purpose, Stream},
};

type Test = Result<(), Box<dyn std::error::Error>>;

#[test]
fn rk4_then_impulses_matches_the_discrete_solver_including_restart() -> Test {
    let sign = Purpose::named("chain.sign.v1").word(0);
    let experiment =
        ExperimentRng::splitmix64_v1(17, [Stream::independent("chain", 0)], [sign.purpose()])?;
    let stream = experiment.stream("chain", 0)?;
    let domain = experiment.purpose("chain.sign.v1")?;
    let mut jumps = sign.events(crate::resolved::manifest())?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(3)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let energy = chain.energy(&q, &v)?;
    let initial = energy.at_initialization();
    let evolve = chain
        .dynamics(&mut q, &mut v)?
        .integrate(RungeKutta4, 1.0 / 64.0)?;
    let kick = chain.impulses(&mut v, &mut jumps, 1.0 / 32.0, |word| {
        word.bit::<63>().select(1.0, -1.0)
    })?;
    let program = crate::resolved::manifest()
        .program()
        .transition(evolve)
        .transition(kick)
        .retain(&initial)
        .retain(&energy);
    assert!(
        program
            .prepare(&ExecutionContext::declare().select_device(Required(Gpu)))
            .is_err()
    );
    let plan = program.prepare(&ExecutionContext::declare())?;
    let mut schema = plan.checkpoint_schema("rk4-impulses", 1)?;
    schema.field("q", q.field())?;
    schema.field("v", v.field())?;
    schema.initial("E0", &initial)?;
    chain.checkpoint_coupling(&mut schema, "c")?;
    jumps.checkpoint(&mut schema, "jump.seed", "jump.next")?;
    let archive = experiment.migration_schema(
        &schema,
        "unit-rk4-1-64-sign-1-32",
        "chain",
        0,
        [sign.purpose()],
    )?;
    let mut expected = State::initial(3);
    let mut data = Inputs::new();
    q.bind(&mut data, &expected.q[..])?;
    v.bind(&mut data, &expected.v[..])?;
    chain.bind_coupling(&mut data, 0.25)?;
    jumps.bind(&mut data, &experiment, "chain", 0, 0)?;
    let mut run = plan.instantiate(&data)?;
    let mut batch = plan.instantiate(data)?;
    batch.execute_steps(64)?;
    for step in 0..64 {
        reference::step(&mut expected, 0.25, 1.0 / 64.0);
        for (i, velocity) in expected.v.iter_mut().enumerate() {
            let word = stream.at(step, domain).event(u64::try_from(i)?, 0).word(0);
            *velocity += if word >= 1 << 63 { 0.03125 } else { -0.03125 };
        }
        run.execute()?;
        assert_eq!(bits(&run.observe(q.field())?), bits(&expected.q));
        assert_eq!(bits(&run.observe(v.field())?), bits(&expected.v));
        assert_eq!(
            run.observe(&energy)?.to_bits(),
            reference::energy(&expected, 0.25).to_bits()
        );
        assert_eq!(run.observe(&initial)?, 0.625);
        assert_eq!(run.observe(jumps.next_event())?, [step + 1]);
        if run.completed_steps() == 19 {
            run = archive
                .import(&archive.export(&run.checkpoint()?)?)?
                .into_run()?;
        }
    }
    assert_eq!(
        archive.export(&run.checkpoint()?)?,
        archive.export(&batch.checkpoint()?)?
    );
    Ok(())
}

#[test]
fn dimensional_bath_and_jump_have_distinct_draws_and_restore_together() -> Test {
    let normal = Purpose::named("chain.bath.v1").standard_normal_f64(NormalTransform::Host);
    let coin = Purpose::named("chain.jump.v1").word(0);
    let e = ExperimentRng::splitmix64_v1(
        42,
        [
            Stream::paired("a", 0, "pair"),
            Stream::paired("b", 0, "pair"),
        ],
        [normal.purpose(), coin.purpose()],
    )?;
    let mut heat = normal.events(crate::resolved::manifest())?;
    let mut jumps = coin.events(crate::resolved::manifest())?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensional).unwrap();
    let mut v = Velocity::declare(&model, &Axis::with_length(4)?)?;
    let chain = model.spring_chain(Mass(2.0), Stiffness(1.0))?;
    let bath = chain.bath_step(
        &mut v,
        &mut heat,
        FrictionRate(2.0 * std::f64::consts::LN_2),
        ThermalEnergy(6.0),
        TimeStep(0.5),
    )?;
    let kick = chain.impulses(&mut v, &mut jumps, Impulse(0.25), |word| {
        word.bit::<63>().select(1.0, -1.0)
    })?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(bath)
        .transition(kick)
        .prepare(&ExecutionContext::declare())?;
    let mut schema = plan.checkpoint_schema("isolated-bath-jump", 1)?;
    schema.field("v", v.field())?;
    heat.checkpoint(&mut schema, "heat.seed", "heat.next")?;
    jumps.checkpoint(&mut schema, "jump.seed", "jump.next")?;
    let start = |case, first| -> staged_physics::Result<_> {
        let mut data = Inputs::new();
        v.bind(&mut data, [0.0, 0.5, 1.0, -2.0])?;
        heat.bind(&mut data, &e, case, 0, 0)?;
        jumps.bind(&mut data, &e, case, 0, first)?;
        plan.instantiate(data)
    };
    let mut run = start("a", 7)?;
    let mut paired = start("b", 7)?;
    let normals = e.bind("b", 0, normal)?.host()?;
    let signs = e.bind("b", 0, coin)?.host()?;
    let mut expected = [0.0, 0.5, 1.0, -2.0];
    for t in 0..64 {
        run.execute()?;
        for (i, x) in expected.iter_mut().enumerate() {
            let item = u64::try_from(i)?;
            let z = normals.at(t).sample(item, 0);
            let j = if signs.at(7 + t).sample(item, 0) >= 1 << 63 {
                0.125
            } else {
                -0.125
            };
            *x = 0.5 * *x + 1.5 * z + j;
        }
        for (x, y) in run.observe(v.field())?.iter().zip(expected) {
            // The analytic coefficient 1.5 is rounded through separate square roots.
            assert!((x - y).abs() < 32.0 * f64::EPSILON);
        }
        assert_eq!(run.observe(heat.next_event())?, [t + 1]);
        assert_eq!(run.observe(jumps.next_event())?, [t + 8]);
        if t == 18 {
            run = schema
                .import(&schema.export(&run.checkpoint()?)?)?
                .into_run()?;
        }
    }
    paired.execute_steps(64)?;
    assert_eq!(
        schema.export(&run.checkpoint()?)?,
        schema.export(&paired.checkpoint()?)?
    );
    let mut exhausted = start("a", u64::MAX)?;
    let before = schema.export(&exhausted.checkpoint()?)?;
    assert!(
        matches!(exhausted.execute(), Err(Error::Execution {cause, ..}) if *cause == Error::StepOverflow)
    );
    assert_eq!(schema.export(&exhausted.checkpoint()?)?, before);
    Ok(())
}

#[test]
fn failed_impulse_discards_the_spring_step_and_its_observations() -> Test {
    let coin = Purpose::named("broken").word(0);
    let e = ExperimentRng::splitmix64_v1(17, [Stream::independent("a", 0)], [coin.purpose()])?;
    let mut jumps = coin.events(crate::resolved::manifest())?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(3)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let energy = chain.energy(&q, &v)?;
    let evolve = chain
        .dynamics(&mut q, &mut v)?
        .integrate(RungeKutta4, 1.0 / 64.0)?;
    let kick = chain.host_impulses(&mut v, &mut jumps, |_| f64::NAN)?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(evolve)
        .transition(kick)
        .retain(&energy)
        .prepare(&ExecutionContext::declare())?;
    let mut data = Inputs::new();
    q.bind(&mut data, [1.0, 0.0, 0.0])?;
    v.bind(&mut data, [0.0; 3])?;
    chain.bind_coupling(&mut data, 0.25)?;
    jumps.bind(&mut data, &e, "a", 0, 19)?;
    let mut run = plan.instantiate(data)?;
    for _ in 0..2 {
        assert!(matches!(
            run.execute(),
            Err(Error::Execution {
                operation: "momentum impulse",
                ..
            })
        ));
        assert_eq!(run.completed_steps(), 0);
        assert_eq!(run.observe(q.field())?, [1.0, 0.0, 0.0]);
        assert_eq!(run.observe(v.field())?, [0.0; 3]);
        assert_eq!(run.observe(jumps.next_event())?, [19]);
        assert_eq!(run.observe(&energy)?, 0.625);
    }
    Ok(())
}

#[test]
fn bath_checks_the_sampling_law_and_parameters_at_declaration() -> Test {
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let mut v = Velocity::declare(&model, &Axis::with_length(1)?)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let mut uniform = Purpose::named("uniform")
        .unit_f64(0)
        .events(crate::resolved::manifest())?;
    assert!(
        chain
            .bath_step(&mut v, &mut uniform, 1.0, 1.0, 1.0)
            .is_err()
    );
    let mut normal = Purpose::named("bath")
        .standard_normal_f64(NormalTransform::Host)
        .events(crate::resolved::manifest())?;
    assert!(
        chain
            .bath_step(&mut v, &mut normal, -1.0, 1.0, 1.0)
            .is_err()
    );
    assert!(
        chain
            .bath_step(&mut v, &mut normal, 1.0, -1.0, 1.0)
            .is_err()
    );
    assert!(chain.bath_step(&mut v, &mut normal, 1.0, 1.0, 0.0).is_err());
    Ok(())
}

#[test]
fn incompatible_stages_cannot_silently_fuse_or_change_the_timeline() -> Test {
    use staged_physics::compute::{Preferred, Projection};
    let word = Purpose::named("jump").word(0);
    let normal = Purpose::named("heat").standard_normal_f64(NormalTransform::Host);
    let e = ExperimentRng::splitmix64_v1(
        31,
        [Stream::independent("test", 0)],
        [word.purpose(), normal.purpose()],
    )?;
    let mut jumps = word.events_for(crate::resolved::manifest(), &e, "test", 0)?;
    let mut heat = normal.events_for(crate::resolved::manifest(), &e, "test", 0)?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(3)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let mut other = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1., 1.)?;
    let ctx = ExecutionContext::declare().grant_gpu(Projection {
        cpu_ps: 10,
        gpu_ps: 1,
        cpu_fixed_ns: 0,
        gpu_fixed_ns: 0,
    });
    let required = ctx.clone().select_device(Required(Gpu));
    let preferred = ctx.select_device(Preferred(Gpu));
    let evolve = chain
        .dynamics(&mut q, &mut v)?
        .integrate(RungeKutta4, 0.25)?;
    let wrong = chain.impulses(&mut other, &mut jumps, 0.5, |w| {
        w.bit::<2>().select(-1., 1.)
    })?;
    let reversed = chain.impulses(&mut v, &mut jumps, 0.5, |w| w.bit::<2>().select(-1., 1.))?;
    let later = chain
        .dynamics(&mut q, &mut v)?
        .integrate(RungeKutta4, 0.25)?;
    let same = chain.bath_step(&mut v, &mut heat, 0.5, 1., 0.125)?;
    let repeated = chain.impulses(&mut v, &mut heat, 0.25, |z| z)?;
    let callback = chain.host_impulses(&mut v, &mut jumps, |_| 0.5)?;
    for p in [
        crate::resolved::manifest()
            .program()
            .transition(evolve)
            .transition(wrong),
        crate::resolved::manifest()
            .program()
            .transition(reversed)
            .transition(later),
        crate::resolved::manifest()
            .program()
            .transition(same)
            .transition(repeated),
        crate::resolved::manifest().program().transition(callback),
    ] {
        assert!(matches!(
            p.prepare(&required),
            Err(Error::DeviceUnavailable { .. })
        ));
        let plan = p.prepare(&preferred)?;
        assert_eq!(plan.provider(), "host");
        assert!(!plan.fallbacks().is_empty());
    }
    Ok(())
}
