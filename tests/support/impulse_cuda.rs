//! Exercise complete physical schedules through their public declarations.
use super::baoab::{C, DT, FIRST, N, STEPS, bits, context, normals};
use staged_physics::{
    Axis, Baoab, Dimensionless, Displacement, FrictionRate, LangevinBath, Mass, Model, RungeKutta4,
    ThermalEnergy, TimeStep, Velocity,
    compute::{Cpu, Error, Gpu, Inputs, Required},
    math::{
        law::Law,
        random::{ExperimentRng, NormalTransform, Purpose, Stream},
    },
};
type Test = Result<(), Box<dyn std::error::Error>>;
const JUMP: u64 = (1 << 56) + 5;

#[test]
#[ignore = "requires CUDA driver, NVRTC and GPU"]
fn real_formula_and_lazy_branches_match_direct_arithmetic() -> Test {
    let uniform = Purpose::named("noise").unit_f64(7);
    let e = ExperimentRng::splitmix64_v1(100, [Stream::independent("a", 0)], [uniform.purpose()])?;
    let samples = e.bind("a", 0, uniform)?.host()?;
    let mut events = uniform.events_for(crate::resolved::manifest(), &e, "a", 0)?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let mut v = Velocity::declare(&model, &Axis::with_length(N)?)?;
    let chain = model.spring_chain(2., 1.)?;
    let kick = chain.impulses(&mut v, &mut events, 0.25, |u| {
        let x = u.scalar_multiplication(2.).scalar_subtraction(1.);
        let piece = x
            .less_than(0.)
            .select(x.scalar_division(3.), x.scalar_multiplication(x));
        u.less_than(0.)
            .select(u.scalar_division(0.), piece.scalar_addition(0.125))
    })?;
    let program = crate::resolved::manifest().program().transition(kick);
    let mut data = Inputs::new();
    v.bind(&mut data, [0.; N])?;
    events.bind(&mut data, &e, "a", 0, JUMP)?;
    let mut expected = [0.; N];
    for t in JUMP..JUMP + 131 {
        for (i, y) in expected.iter_mut().enumerate() {
            let x = samples.at(t).sample(u64::try_from(i)?, 0) * 2. - 1.;
            let z = if x < 0. { x / 3. } else { x * x };
            *y += 0.25 * (z + 0.125) / 2.;
        }
    }
    for device in [Gpu, Cpu] {
        let plan = program.prepare(&context().select_device(Required(device)))?;
        if device == Gpu {
            assert_eq!(plan.provider(), "cuda-impulse");
        }
        let mut run = plan.instantiate(&data)?;
        run.execute_steps(131)?;
        assert_eq!(bits(&run.observe(v.field())?), bits(&expected));
        assert_eq!(run.observe(events.next_event())?, [JUMP + 131]);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA driver, NVRTC and GPU"]
fn rk4_then_word_law_matches_host_and_checks_publication() -> Test {
    let word = Purpose::named("branch").word(0);
    let e = ExperimentRng::splitmix64_v1(31, [Stream::independent("test", 0)], [word.purpose()])?;
    let mut events = word.events_for(crate::resolved::manifest(), &e, "test", 0)?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(N)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1., 1.)?;
    let energy = chain.energy(&q, &v)?;
    let evolution = chain.dynamics(&mut q, &mut v)?.integrate(RungeKutta4, DT)?;
    let jump = chain.impulses(&mut v, &mut events, 0.125, |w| {
        w.less_than(1 << 63)
            .select(w.bit::<0>().select(-1., -0.5), 1.)
    })?;
    let program = crate::resolved::manifest()
        .program()
        .transition(evolution)
        .transition(jump)
        .retain(&energy);
    let gpu = program.prepare(&context())?;
    assert_eq!(gpu.provider(), "cuda-rk4-impulse");
    let cpu = program.prepare(&context().select_device(Required(Cpu)))?;
    let mut inputs = Inputs::new();
    q.bind(&mut inputs, [0.25; N])?;
    v.bind(&mut inputs, [1.; N])?;
    chain.bind_coupling(&mut inputs, C)?;
    events.bind(&mut inputs, &e, "test", 0, JUMP)?;
    let mut run = gpu.instantiate(&inputs)?;
    let mut reference = cpu.instantiate(&inputs)?;
    for n in [1, 18, 64, 48] {
        run.execute_steps(n)?;
        reference.execute_steps(n)?;
        assert_eq!(
            bits(&run.observe(q.field())?),
            bits(&reference.observe(q.field())?)
        );
        assert_eq!(
            bits(&run.observe(v.field())?),
            bits(&reference.observe(v.field())?)
        );
        assert_eq!(
            run.observe(events.next_event())?,
            [JUMP + run.completed_steps()]
        );
        assert_eq!(
            run.observe(&energy)?.to_bits(),
            reference.observe(&energy)?.to_bits()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA driver, NVRTC and GPU"]
fn two_purposes_survive_graph_replay_and_restart() -> Test {
    let normal = Purpose::named("heat").standard_normal_f64(NormalTransform::Cuda);
    let word = Purpose::named("jump").word(2);
    let e = ExperimentRng::splitmix64_v1(
        71,
        [
            Stream::paired("a", 0, "pair"),
            Stream::paired("b", 0, "pair"),
        ],
        [normal.purpose(), word.purpose()],
    )?;
    let sample = e.bind("b", 0, normal)?.cuda(0)?;
    let z = normals(sample.source(), sample.seed())?;
    let signs = e.bind("b", 0, word)?.host()?;
    for coupled in [true, false] {
        let mut heat = normal.events_for(crate::resolved::manifest(), &e, "a", 0)?;
        let mut jumps = word.events_for(crate::resolved::manifest(), &e, "a", 0)?;
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let axis = Axis::with_length(N)?;
        let mut q = Displacement::declare(&model, &axis)?;
        let mut v = Velocity::declare(&model, &axis)?;
        let chain = model.spring_chain(2., 4.)?;
        let energy = chain.energy(&q, &v)?;
        let initial = energy.at_initialization();
        let advance = if coupled {
            chain
                .dynamics(&mut q, &mut v)?
                .langevin(0.5, 3.)?
                .integrate(Baoab, DT, &mut heat)?
        } else {
            chain.bath_step(&mut v, &mut heat, 0.5, 3., DT)?
        };
        let jump = chain.impulses(&mut v, &mut jumps, 0.25, |w| w.bit::<63>().select(1., -1.))?;
        let mut program = crate::resolved::manifest()
            .program()
            .transition(advance)
            .transition(jump);
        if coupled {
            program = program.retain(&energy).retain(&initial);
        }
        let plan = program.prepare(&context())?;
        assert_eq!(
            plan.provider(),
            if coupled {
                "cuda-baoab-impulse"
            } else {
                "cuda-bath-impulse"
            }
        );
        let start = |case, first| -> staged_physics::Result<_> {
            let mut data = Inputs::new();
            q.bind(&mut data, [0.25; N])?;
            v.bind(&mut data, [1.; N])?;
            chain.bind_coupling(&mut data, C)?;
            heat.bind(&mut data, &e, case, 0, FIRST)?;
            jumps.bind(&mut data, &e, case, 0, first)?;
            plan.instantiate(data)
        };
        let mut schema = plan.checkpoint_schema("two-purposes", 1)?;
        schema.field("v", v.field())?;
        if coupled {
            schema.field("q", q.field())?;
            schema.initial("energy", &initial)?;
            chain.checkpoint_coupling(&mut schema, "c")?;
        }
        heat.checkpoint(&mut schema, "heat.seed", "heat.next")?;
        jumps.checkpoint(&mut schema, "jump.seed", "jump.next")?;
        let mut serial = start("a", JUMP)?;
        let mut batch = start("b", JUMP)?;
        let steps = u64::try_from(STEPS)?;
        batch.execute_steps(steps)?;
        let mut state = ([0.25; N], [1.; N]);
        let mut scratch = ([0.; N], [0.; N]);
        let method = Baoab.prepare(DT)?;
        let bath = LangevinBath::new(FrictionRate(0.5), ThermalEnergy(3.))?
            .velocity_step(Mass(2.), TimeStep(DT))?;
        for (k, draws) in z.as_chunks::<N>().0.iter().enumerate() {
            let t = u64::try_from(k)?;
            if coupled {
                method.advance(
                    (&state.0, &state.1),
                    (&mut scratch.0, &mut scratch.1),
                    |[l, x, r]| ((-4. * x - C * (x - l)) - C * (x - r)) / 2.,
                    |i, u| bath.apply(u, draws[usize::try_from(i).ok()?]).ok(),
                )?;
                std::mem::swap(&mut state, &mut scratch);
            }
            for (i, speed) in state.1.iter_mut().enumerate() {
                if !coupled {
                    *speed = bath.apply(*speed, draws[i])?;
                }
                let bit = signs.at(JUMP + t).sample(u64::try_from(i)?, 0) >> 63;
                *speed += if bit == 0 { -0.125 } else { 0.125 };
            }
            serial.execute()?;
            if coupled {
                assert_eq!(bits(&serial.observe(q.field())?), bits(&state.0));
            }
            assert_eq!(bits(&serial.observe(v.field())?), bits(&state.1));
            assert_eq!(serial.observe(heat.next_event())?, [FIRST + t + 1]);
            assert_eq!(serial.observe(jumps.next_event())?, [JUMP + t + 1]);
            if t == 18 {
                let mut resumed = schema
                    .import(&schema.export(&serial.checkpoint()?)?)?
                    .into_run()?;
                resumed.execute_steps(steps - 19)?;
                assert_eq!(
                    schema.export(&resumed.checkpoint()?)?,
                    schema.export(&batch.checkpoint()?)?
                );
            }
        }
        assert_eq!(
            schema.export(&serial.checkpoint()?)?,
            schema.export(&batch.checkpoint()?)?
        );
        let mut exhausted = start("a", u64::MAX - 1)?;
        assert!(
            matches!(exhausted.execute_steps(2),Err(Error::Execution{cause,..}) if *cause==Error::StepOverflow)
        );
        assert_eq!(exhausted.observe(heat.next_event()), Err(Error::InvalidRun));
        exhausted.restore(&batch.checkpoint()?)?;
        assert_eq!(exhausted.observe(jumps.next_event())?, [JUMP + steps]);
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA driver, NVRTC and GPU"]
fn a_later_comparison_cannot_hide_a_division_failure() -> Test {
    let uniform = Purpose::named("failure").unit_f64(0);
    let e = ExperimentRng::splitmix64_v1(9, [Stream::independent("a", 0)], [uniform.purpose()])?;
    let mut events = uniform.events_for(crate::resolved::manifest(), &e, "a", 0)?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let mut v = Velocity::declare(&model, &Axis::with_length(1)?)?;
    let chain = model.spring_chain(1., 1.)?;
    let bad = chain.impulses(&mut v, &mut events, 1., |x| {
        x.scalar_division(0.).less_than(0.).select(0., 1.)
    })?;
    let program = crate::resolved::manifest().program().transition(bad);
    let mut inputs = Inputs::new();
    v.bind(&mut inputs, [1.])?;
    events.bind(&mut inputs, &e, "a", 0, JUMP)?;
    for device in [Cpu, Gpu] {
        let mut run = program
            .prepare(&context().select_device(Required(device)))?
            .instantiate(&inputs)?;
        assert!(matches!(
            run.execute(),
            Err(Error::Execution {
                completed_steps: 0,
                ..
            })
        ));
        if device == Cpu {
            assert_eq!(run.observe(events.next_event())?, [JUMP]);
        } else {
            assert!(matches!(run.checkpoint(), Err(Error::InvalidRun)));
        }
    }
    assert!(
        chain
            .impulses(&mut v, &mut events, 1., |_| Law::constant(f64::NAN))
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA driver, NVRTC and GPU"]
fn zero_jump_preserves_velocity_bits_across_local_batches() -> Test {
    let word = Purpose::named("zero").word(0);
    let e = ExperimentRng::splitmix64_v1(123, [Stream::independent("a", 0)], [word.purpose()])?;
    let mut events = word.events_for(crate::resolved::manifest(), &e, "a", 0)?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let mut v = Velocity::declare(&model, &Axis::with_length(5)?)?;
    let chain = model.spring_chain(1., 1.)?;
    let kick = chain.impulses(&mut v, &mut events, 0., |w| w.bit::<63>().select(-1., 1.))?;
    let program = crate::resolved::manifest().program().transition(kick);
    let mut inputs = Inputs::new();
    let initial = [-0., 0., f64::from_bits(1), -f64::MAX, f64::MAX];
    v.bind(&mut inputs, initial)?;
    events.bind(&mut inputs, &e, "a", 0, u64::MAX - 129)?;
    for device in [Cpu, Gpu] {
        let mut run = program
            .prepare(&context().select_device(Required(device)))?
            .instantiate(&inputs)?;
        run.execute_steps(129)?;
        assert_eq!(run.observe(events.next_event())?, [u64::MAX]);
        assert_eq!(
            run.observe(v.field())?
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            initial.map(f64::to_bits)
        );
    }
    Ok(())
}
