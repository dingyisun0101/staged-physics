//! Independent reference checks through the public staged interface.
#![cfg(feature = "chain")]

use staged_physics::{
    Axis, Dimensional, Dimensionless, Displacement, Mass, Model, Result, RungeKutta4, Stiffness,
    TimeStep, Velocity,
    compute::{Cpu, Error, ExecutionContext, Gpu, Inputs, Program, Required},
};

// Only tests import the original whole-array reference. The staged library uses no fixture code.
#[path = "support/baoab.rs"]
mod baoab;
#[path = "support/forcing.rs"]
mod forcing;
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
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let axis = Axis::with_length(n)?;
        let mut q = Displacement::declare(&model, &axis)?;
        let mut v = Velocity::declare(&model, &axis)?;
        let chain = model.spring_chain(1.0, 1.0)?;
        let e = chain.energy(&q, &v)?;
        let initial = e.at_initialization();
        let evolution = chain
            .dynamics(&mut q, &mut v)?
            .integrate(RungeKutta4, 1.0 / 64.0)?;
        let program = crate::resolved::manifest()
            .program()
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
            resumed.restore(&first.checkpoint()?)?;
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
    let model = Model::resolve(crate::resolved::manifest(), Dimensional).unwrap();
    let axis = Axis::with_length(2)?;
    let mut x = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(Mass(2.0), Stiffness(4.0))?;
    let energy = chain.energy(&x, &v)?;
    let step = chain
        .dynamics(&mut x, &mut v)?
        .integrate(RungeKutta4, TimeStep(0.125))?;
    let plan = crate::resolved::manifest()
        .program()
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
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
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
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(2)?;
    let mut x = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let step = chain
        .dynamics(&mut x, &mut v)?
        .integrate(RungeKutta4, 1.0)?;
    let plan = crate::resolved::manifest()
        .program()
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
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(3)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let energy = chain.energy(&q, &v)?;
    for steps in [16_u32, 32, 64] {
        let dt = 1.0 / f64::from(steps);
        let transition = chain.dynamics(&mut q, &mut v)?.integrate(RungeKutta4, dt)?;
        let plan = crate::resolved::manifest()
            .program()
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

#[cfg(any(feature = "parallel", feature = "cuda"))]
fn check_provider(context: ExecutionContext, expected_provider: &str) -> Result<()> {
    for n in [1, 2, 3, 257, 16_389] {
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let axis = Axis::with_length(n)?;
        let mut x = Displacement::declare(&model, &axis)?;
        let mut v = Velocity::declare(&model, &axis)?;
        let chain = model.spring_chain(1.0, 1.0)?;
        let e = chain.energy(&x, &v)?;
        let init = e.at_initialization();
        let step = chain
            .dynamics(&mut x, &mut v)?
            .integrate(RungeKutta4, 1.0 / 64.0)?;
        let program = crate::resolved::manifest()
            .program()
            .transition(step)
            .retain(&init)
            .retain(&e);
        // Common state is the two host bindings, coupling and initial energy.
        // Host private outputs are unnecessary for the resident implementation.
        let common = (2 * n + 2) * size_of::<f64>();
        let private = match expected_provider {
            "cuda-rk4" => (4 * n + 2 * n.div_ceil(256)) * size_of::<f64>() + size_of::<u32>(),
            "rayon" => 2 * n * size_of::<f64>(),
            _ => unreachable!(),
        };
        let bytes = common + private;
        assert!(
            matches!(program.prepare(&context.clone().memory_limit(bytes-1)),
            Err(Error::MemoryLimit{required,limit}) if required==bytes && limit==bytes-1)
        );
        let plan = program.prepare(&context.clone().memory_limit(bytes))?;
        assert_eq!(plan.provider(), expected_provider);
        assert_eq!(plan.storage_bytes(), bytes);
        for c in [0.0, 1.0, 0.25] {
            let mut state = State::initial(n);
            let baseline = reference::energy(&state, c);
            let mut data = Inputs::new();
            x.bind(&mut data, state.q.clone())?;
            v.bind(&mut data, state.v.clone())?;
            chain.bind_coupling(&mut data, c)?;
            let mut run = plan.instantiate(&data)?;
            let mut resumed = plan.instantiate(data)?;
            for count in [1, 1, 64, 3, 65] {
                let saved = run.checkpoint()?;
                run.execute_steps(count)?;
                resumed.restore(&saved)?;
                resumed.execute_steps(count)?;
                for _ in 0..count {
                    reference::step(&mut state, c, 1.0 / 64.0);
                }
                for result in [&run, &resumed] {
                    assert_eq!(bits(&result.observe(x.field())?), bits(&state.q));
                    assert_eq!(bits(&result.observe(v.field())?), bits(&state.v));
                    assert_eq!(result.observe(&init)?.to_bits(), baseline.to_bits());
                    assert_eq!(
                        result.observe(&e)?.to_bits(),
                        reference::energy(&state, c).to_bits()
                    );
                }
            }
        }
        if n == 2 {
            let mut data = Inputs::new();
            x.bind(&mut data, [f64::MAX, -f64::MAX])?;
            v.bind(&mut data, [1.0, 0.0])?;
            chain.bind_coupling(&mut data, 1.0)?;
            // Retained initial energy must itself be finite.
            assert!(plan.instantiate(data).is_err());
        }
    }
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_tiles_and_replay() -> Result<()> {
    check_provider(
        ExecutionContext::declare()
            .cpu_workers(4.try_into().unwrap())?
            .select_device(Required(Cpu)),
        "rayon",
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn cuda_graph_and_replay() -> Result<()> {
    use staged_physics::compute::Projection;
    let context = ExecutionContext::declare()
        .grant_gpu(Projection {
            cpu_ps: 2000,
            gpu_ps: 200,
            cpu_fixed_ns: 0,
            gpu_fixed_ns: 2000,
        })
        .select_device(Required(Gpu));
    check_provider(context.clone(), "cuda-rk4")?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(2)?;
    let mut x = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let step = chain
        .dynamics(&mut x, &mut v)?
        .integrate(RungeKutta4, 1.0)?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(step)
        .prepare(&context)?;
    let mut data = Inputs::new();
    x.bind(&mut data, [f64::MAX, -f64::MAX])?;
    v.bind(&mut data, [1.0, 0.0])?;
    chain.bind_coupling(&mut data, 1.0)?;
    let mut run = plan.instantiate(data)?;
    let saved = run.checkpoint()?;
    assert!(matches!(
        run.execute_steps(64),
        Err(Error::Execution {
            completed_steps: 0,
            ..
        })
    ));
    assert_eq!(run.observe(x.field()), Err(Error::InvalidRun));
    run.restore(&saved)?;
    assert_eq!(run.observe(x.field())?, [f64::MAX, -f64::MAX]);
    Ok(())
}

/// Build each side of a dimensional sweep independently. Each sample is an
/// initial value in the caller's chosen units. The force law stays deterministic.
#[cfg(feature = "cuda")]
fn paired_initial_states(n: usize) -> std::result::Result<[State; 2], Box<dyn std::error::Error>> {
    use staged_physics::math::random::{ExperimentRng, NormalTransform, Purpose, Stream};

    let q = Purpose::named("chain.initial.displacement").standard_normal_f64(NormalTransform::Host);
    let v = Purpose::named("chain.initial.velocity").standard_normal_f64(NormalTransform::Host);
    let assignment = ExperimentRng::splitmix64_v1(
        17,
        [
            Stream::paired("baseline", 0, "placement"),
            Stream::paired("variant", 0, "placement"),
        ],
        [q.purpose(), v.purpose()],
    )?;
    let saved = assignment.record();
    let mut a = State::zeros(n);
    let qa = assignment.bind("baseline", 0, q)?.host()?.at(0);
    let va = assignment.bind("baseline", 0, v)?.host()?.at(0);
    for j in 0..n {
        let item = u64::try_from(j)?;
        a.q[j] = qa.sample(item, 0);
        a.v[j] = va.sample(item, 0);
    }

    // Restore only the indexed assignment. Traverse both sites and purposes
    // in the other order, with no copy of the first case's sampled arrays.
    let replay = ExperimentRng::restore(&saved)?;
    let mut b = State::zeros(n);
    let vb = replay.bind("variant", 0, v)?.host()?.at(0);
    let qb = replay.bind("variant", 0, q)?.host()?.at(0);
    for j in (0..n).rev() {
        let item = u64::try_from(j)?;
        b.v[j] = vb.sample(item, 0);
        b.q[j] = qb.sample(item, 0);
    }
    assert_eq!(bits(&a.q), bits(&b.q));
    assert_eq!(bits(&a.v), bits(&b.v));
    Ok([a, b])
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn dimensional_gpu_matches_serial_and_respects_preferences()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    use staged_physics::compute::{Automatic, Preferred, Projection, SweepCase, prepare_sweep};
    use staged_physics::math::F64;
    let model = Model::resolve(crate::resolved::manifest(), Dimensional).unwrap();
    let axis = Axis::with_length(513)?;
    let mut x = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(Mass(2.25), Stiffness(0.5))?;
    let energy = chain.energy(&x, &v)?;
    let step = chain
        .dynamics(&mut x, &mut v)?
        .integrate(RungeKutta4, TimeStep(0.025))?;
    let program = crate::resolved::manifest()
        .program()
        .transition(step)
        .retain(&energy);
    let context = ExecutionContext::declare().grant_gpu(Projection {
        cpu_ps: 1000,
        gpu_ps: 100,
        cpu_fixed_ns: 0,
        gpu_fixed_ns: 10000,
    });
    assert_eq!(program.prepare(&context)?.provider(), "host");
    let inputs = |state: State| -> Result<_> {
        let mut data = Inputs::new();
        x.bind(&mut data, state.q)?;
        v.bind(&mut data, state.v)?;
        chain.bind_coupling(&mut data, Stiffness(0.3))?;
        Ok(data)
    };
    // One numerical choice permits independent device placement in each case.
    let host = context.clone().select_device(Automatic);
    let device = context.select_device(Preferred(Gpu));
    let sweep = prepare_sweep(
        Automatic,
        [
            SweepCase::new([(F64.key(), Ok(&program))], &host, 128),
            SweepCase::new([(F64.key(), Ok(&program))], &device, 128),
        ],
        |_, _, _| None,
    )?;
    assert_eq!(sweep.choice, F64.key());
    assert_eq!(sweep.cases[0].plan.provider(), "host");
    assert_eq!(sweep.cases[1].plan.provider(), "cuda-rk4");
    assert!(sweep.cases.iter().all(|case| case.calibration.is_none()));
    for [a, b] in [
        [State::initial(513), State::initial(513)],
        paired_initial_states(513)?,
    ] {
        let mut cpu = sweep.cases[0].plan.instantiate(inputs(a)?)?;
        let mut gpu = sweep.cases[1].plan.instantiate(inputs(b)?)?;
        for count in [0, 1, 63, 64] {
            if count > 0 {
                cpu.execute_steps(count)?;
                gpu.execute_steps(count)?;
            }
            assert_eq!(
                bits(&cpu.observe(x.field())?),
                bits(&gpu.observe(x.field())?)
            );
            assert_eq!(
                bits(&cpu.observe(v.field())?),
                bits(&gpu.observe(v.field())?)
            );
            assert_eq!(
                cpu.observe(&energy)?.to_bits(),
                gpu.observe(&energy)?.to_bits()
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn setup_calibration_is_isolated_across_real_cpu_and_cuda_plans() -> Result<()> {
    use staged_physics::compute::{Automatic, Calibration, CostSource, Fixture, Projection};
    use std::{sync::Arc, time::Duration};

    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let sites = Axis::with_length(257)?;
    let mut q = Displacement::declare(&model, &sites)?;
    let mut v = Velocity::declare(&model, &sites)?;
    let chain = Arc::new(model.spring_chain(1.0, 1.0)?);
    let energy = chain.energy(&q, &v)?;
    let initial = energy.at_initialization();
    let dt = 1.0 / 64.0;
    let mut alternative = |device| -> Result<Program> {
        let step = chain.dynamics(&mut q, &mut v)?.integrate(RungeKutta4, dt)?;
        let law = Arc::clone(&chain);
        let fixture = Fixture::new("chain-257-energy-v1")
            .input(q.field(), || Ok(State::initial(257).q))
            .input(v.field(), || Ok(State::initial(257).v))
            .bind(move |data| law.bind_coupling(data, 1.0))
            .observe(&energy);
        Ok(crate::resolved::manifest()
            .program()
            .transition(step)
            .retain(&initial)
            .retain(&energy)
            .select_device(Required(device))
            .with_fixture(fixture))
    };
    let cpu = alternative(Cpu)?;
    let gpu = alternative(Gpu)?;
    let choices = [(Cpu, &cpu), (Gpu, &gpu)];
    let context = ExecutionContext::declare()
        .grant_gpu(Projection {
            cpu_ps: 2000,
            gpu_ps: 200,
            cpu_fixed_ns: 0,
            gpu_fixed_ns: 2000,
        })
        .with_calibration(Calibration::new(
            "chain-cpu-cuda-test",
            8,
            64,
            Duration::from_secs(10),
        )?);
    let prepare = || {
        context.prepare_alternatives(Automatic, choices, |device, plan| {
            assert_eq!(
                plan.provider(),
                if device == Cpu { "host" } else { "cuda-rk4" }
            );
            None
        })
    };
    let selected = prepare()?;
    assert_eq!(selected.assessments.len(), 2);
    assert_eq!(selected.calibration.as_ref().unwrap().executed_steps, 64);
    assert!(
        selected
            .assessments
            .iter()
            .all(|a| matches!(a.source, Some(CostSource::Measured(_))))
    );
    let reused = prepare()?;
    assert_eq!(reused.choice, selected.choice);
    assert_eq!(reused.calibration.unwrap().executed_steps, 0);
    assert!(
        reused
            .assessments
            .iter()
            .all(|a| matches!(a.source, Some(CostSource::Cached(_))))
    );

    // The real run uses a different coupling, with its own baseline at step zero.
    let mut state = State::initial(257);
    let mut inputs = Inputs::new();
    q.bind(&mut inputs, &state.q[..])?;
    v.bind(&mut inputs, &state.v[..])?;
    chain.bind_coupling(&mut inputs, 0.25)?;
    let mut run = selected.plan.instantiate(inputs)?;
    assert_eq!(run.completed_steps(), 0);
    assert_eq!(
        run.observe(&initial)?.to_bits(),
        reference::energy(&state, 0.25).to_bits()
    );
    run.execute_steps(8)?;
    for _ in 0..8 {
        reference::step(&mut state, 0.25, dt);
    }
    assert_eq!(bits(&run.observe(q.field())?), bits(&state.q));
    assert_eq!(bits(&run.observe(v.field())?), bits(&state.v));
    assert_eq!(
        run.observe(&energy)?.to_bits(),
        reference::energy(&state, 0.25).to_bits()
    );
    Ok(())
}

/// Complete public declarations for a restart with a new preparation.
struct RestartChain {
    plan: staged_physics::compute::Plan,
    schema: staged_physics::compute::CheckpointSchema,
    chain: staged_physics::SpringChain<Dimensionless>,
    q: Displacement<Dimensionless>,
    v: Velocity<Dimensionless>,
    energy: staged_physics::compute::Measurement<f64>,
    initial: staged_physics::compute::Measurement<f64>,
}

impl RestartChain {
    fn new(context: &ExecutionContext, provider: &str) -> Result<Self> {
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let axis = Axis::with_length(257)?;
        let mut q = Displacement::declare(&model, &axis)?;
        let mut v = Velocity::declare(&model, &axis)?;
        let chain = model.spring_chain(1.0, 1.0)?;
        let energy = chain.energy(&q, &v)?;
        let initial = energy.at_initialization();
        let step = chain
            .dynamics(&mut q, &mut v)?
            .integrate(RungeKutta4, 1.0 / 64.0)?;
        let plan = crate::resolved::manifest()
            .program()
            .transition(step)
            .retain(&energy)
            .retain(&initial)
            .prepare(context)?;
        assert_eq!(plan.provider(), provider);
        let mut schema = plan.checkpoint_schema("unit-chain-rk4-dt-1-64", 1)?;
        schema.field("displacement", q.field())?;
        schema.field("velocity", v.field())?;
        chain.checkpoint_coupling(&mut schema, "coupling")?;
        schema.initial("initial-energy", &initial)?;
        Ok(Self {
            plan,
            schema,
            chain,
            q,
            v,
            energy,
            initial,
        })
    }

    fn run(&self, state: &State) -> Result<staged_physics::compute::Run> {
        let mut inputs = Inputs::new();
        self.q.bind(&mut inputs, state.q.as_slice())?;
        self.v.bind(&mut inputs, state.v.as_slice())?;
        self.chain.bind_coupling(&mut inputs, 0.25)?;
        self.plan.instantiate(inputs)
    }
}

/// Save after an odd step and resume past a full 64-step device graph.
/// Rebuild every declaration, including the private per-run coupling.
fn check_portable_restart(context: ExecutionContext, provider: &str) -> Result<()> {
    let mut expected = State::initial(257);
    let baseline = reference::energy(&expected, 0.25).to_bits();
    let (saved, final_bytes) = {
        let model = RestartChain::new(&context, provider)?;
        let mut run = model.run(&expected)?;
        let schema = &model.schema;
        run.execute_steps(19)?;
        let saved = schema.export(&run.checkpoint()?)?;
        run.execute_steps(65)?;
        (saved, schema.export(&run.checkpoint()?)?)
    };
    let RestartChain {
        schema,
        q,
        v,
        energy,
        initial,
        ..
    } = RestartChain::new(&context, provider)?;
    let mut resumed = schema.import(&saved)?.into_run()?;
    assert_eq!(resumed.completed_steps(), 19);
    assert_eq!(resumed.observe(&initial)?.to_bits(), baseline);
    resumed.execute_steps(65)?;
    assert_eq!(resumed.completed_steps(), 84);
    assert_eq!(schema.export(&resumed.checkpoint()?)?, final_bytes);
    for _ in 0..84 {
        reference::step(&mut expected, 0.25, 1.0 / 64.0);
    }
    assert_eq!(bits(&resumed.observe(q.field())?), bits(&expected.q));
    assert_eq!(bits(&resumed.observe(v.field())?), bits(&expected.v));
    assert_eq!(resumed.observe(&initial)?.to_bits(), baseline);
    assert_eq!(
        resumed.observe(&energy)?.to_bits(),
        reference::energy(&expected, 0.25).to_bits()
    );
    Ok(())
}

#[test]
fn host_portable_restart() -> Result<()> {
    check_portable_restart(ExecutionContext::declare(), "host")
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_portable_restart() -> Result<()> {
    check_portable_restart(
        ExecutionContext::declare().cpu_workers(4.try_into().unwrap())?,
        "rayon",
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn cuda_portable_restart() -> Result<()> {
    use staged_physics::compute::Projection;
    let ctx = ExecutionContext::declare()
        .grant_gpu(Projection {
            cpu_ps: 2000,
            gpu_ps: 200,
            cpu_fixed_ns: 0,
            gpu_fixed_ns: 2000,
        })
        .select_device(Required(Gpu));
    check_portable_restart(ctx, "cuda-rk4")
}

/// Verify a short independent fixture, then migrate a different production
/// trajectory after dropping the original plan and all its device state.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the CUDA driver, NVRTC and a GPU"]
fn cross_provider_migration() -> Result<()> {
    use staged_physics::compute::{MigrationSampling, Projection};
    let cpu = ExecutionContext::declare().select_device(Required(Cpu));
    let gpu = ExecutionContext::declare()
        .grant_gpu(Projection {
            cpu_ps: 2000,
            gpu_ps: 200,
            cpu_fixed_ns: 0,
            gpu_fixed_ns: 2000,
        })
        .select_device(Required(Gpu));
    let numerical = "dimensionless/m=k=1/rk4-dt=1-64/f64/no-contraction/v1";
    for ((source, from), (target, to)) in [
        ((&cpu, "host"), (&gpu, "cuda-rk4")),
        ((&gpu, "cuda-rk4"), (&cpu, "host")),
    ] {
        let mut expected = State::initial(257);
        let baseline = reference::energy(&expected, 0.25).to_bits();
        let (provider, start, one, batch, saved, final_q, final_v, final_energy) = {
            let model = RestartChain::new(source, from)?;
            let archive = model
                .schema
                .bitwise_migration(numerical, MigrationSampling::Deterministic)?;
            let mut input = expected.clone();
            input.q.reverse();
            input.v.reverse();
            let mut fixture = model.run(&input)?;
            let start = archive.export(&fixture.checkpoint()?)?;
            fixture.execute()?;
            let one = archive.export(&fixture.checkpoint()?)?;
            fixture.execute_steps(64)?;
            let batch = archive.export(&fixture.checkpoint()?)?;
            drop(fixture);
            let mut production = model.run(&expected)?;
            production.execute_steps(19)?;
            let saved = archive.export(&production.checkpoint()?)?;
            production.execute_steps(65)?;
            (
                archive.provider(),
                start,
                one,
                batch,
                saved,
                bits(&production.observe(model.q.field())?),
                bits(&production.observe(model.v.field())?),
                production.observe(&model.energy)?.to_bits(),
            )
        };
        let model = RestartChain::new(target, to)?;
        let archive = model
            .schema
            .bitwise_migration(numerical, MigrationSampling::Deterministic)?;
        assert!(matches!(
            archive.import(&saved),
            Err(Error::IncompatibleCheckpoint)
        ));
        let route = archive.qualify_from(provider, &start, &[(1, &one), (64, &batch)])?;
        let mut resumed = route.import(&saved)?.into_run()?;
        for _ in 0..19 {
            reference::step(&mut expected, 0.25, 1.0 / 64.0);
        }
        for n in [0, 1, 64] {
            resumed.execute_steps(n)?;
            for _ in 0..n {
                reference::step(&mut expected, 0.25, 1.0 / 64.0);
            }
            assert_eq!(bits(&resumed.observe(model.q.field())?), bits(&expected.q));
            assert_eq!(bits(&resumed.observe(model.v.field())?), bits(&expected.v));
            assert_eq!(resumed.observe(&model.initial)?.to_bits(), baseline);
            assert_eq!(
                resumed.observe(&model.energy)?.to_bits(),
                reference::energy(&expected, 0.25).to_bits()
            );
        }
        assert_eq!(resumed.completed_steps(), 84);
        assert_eq!(bits(&expected.q), final_q);
        assert_eq!(bits(&expected.v), final_v);
        assert_eq!(reference::energy(&expected, 0.25).to_bits(), final_energy);
        let reexport = archive.export(&resumed.checkpoint()?)?;
        assert!(route.import(&reexport).is_err());
        assert_eq!(archive.import(&reexport)?.completed_steps(), 84);
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
