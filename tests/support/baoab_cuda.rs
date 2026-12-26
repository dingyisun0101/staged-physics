//! Compare a resident thermal chain to a separate normal launch followed
//! by the native two-pass solver. No comparison of native host and device
//! transcendental implementations is needed.
use super::compile;
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use staged_physics::{
    Axis, Baoab, Dimensionless, Displacement, FrictionRate, LangevinBath, Mass, Model,
    ThermalEnergy, TimeStep, Velocity,
    compute::{Cpu, Error, ExecutionContext, Gpu, Inputs, Projection, Required, Run},
    math::random::{ExperimentRng, NormalTransform, Purpose, Stream},
};
type Test = Result<(), Box<dyn std::error::Error>>;
pub(super) const N: usize = 257;
pub(super) const STEPS: usize = 131;
pub(super) const FIRST: u64 = (1 << 55) + 3;
pub(super) const DT: f64 = 1. / 32.;
pub(super) const C: f64 = 0.25;

const DRAW: &str = r#"
using namespace staged_random_v1;
extern "C" __global__ void draws(U64 seed, U64 first, unsigned int n, unsigned int count, double* output) {
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    output[i]=sample_0(seed,first+static_cast<U64>(i/n),static_cast<U64>(i%n),0ULL);
}
"#;
pub(super) fn normals(source: &str, seed: u64) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let function = ctx
        .load_module(compile(&ctx, &format!("{source}\n{DRAW}"))?)?
        .load_function("draws")?;
    let queue = ctx.new_stream()?;
    let mut out = queue.alloc_zeros::<f64>(N * STEPS)?;
    let n = u32::try_from(N)?;
    let count = u32::try_from(out.len())?;
    // SAFETY: one double per in-bounds thread. The checked u32 count fits
    // the launch and neither the seed nor the initial event is narrowed.
    #[allow(unsafe_code)]
    unsafe {
        queue
            .launch_builder(&function)
            .arg(&seed)
            .arg(&FIRST)
            .arg(&n)
            .arg(&count)
            .arg(&mut out)
            .launch(LaunchConfig::for_num_elems(count))?;
    }
    Ok(queue.clone_dtoh(&out)?)
}
pub(super) fn context() -> ExecutionContext {
    ExecutionContext::declare().grant_gpu(Projection {
        cpu_ps: 10,
        gpu_ps: 1,
        cpu_fixed_ns: 0,
        gpu_fixed_ns: 0,
    })
}
pub(super) fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "requires CUDA driver, NVRTC and GPU"]
fn paired_draws_match_each_step_graph_replay_and_restart() -> Test {
    let normal = Purpose::named("heat").standard_normal_f64(NormalTransform::Cuda);
    let e = ExperimentRng::splitmix64_v1(
        77,
        [
            Stream::paired("a", 0, "shared"),
            Stream::paired("b", 0, "shared"),
            Stream::independent("c", 1),
        ],
        [normal.purpose()],
    )?;
    let sampler = e.bind("a", 0, normal)?.cuda(0)?;
    let z = normals(sampler.source(), sampler.seed())?;
    let mut heat = normal.events_for(crate::resolved::manifest(), &e, "a", 0)?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(N)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(2., 4.)?;
    let energy = chain.energy(&q, &v)?;
    let initial = energy.at_initialization();
    let step = chain
        .dynamics(&mut q, &mut v)?
        .langevin(0.5, 3.)?
        .integrate(Baoab, DT, &mut heat)?;
    let program = crate::resolved::manifest()
        .program()
        .transition(step)
        .retain(&energy)
        .retain(&initial);
    assert!(matches!(
        program.prepare(&context().select_device(Required(Cpu))),
        Err(Error::ConflictingRequirements { .. })
    ));
    assert!(program.prepare(&ExecutionContext::declare()).is_err());
    let plan = program.prepare(&context())?;
    assert_eq!(plan.provider(), "cuda-baoab");
    assert_eq!((plan.input_count(), plan.state_count()), (5, 3));
    assert!(plan.instructions().iter().all(|i| i.device() == Gpu));
    assert_eq!(plan.storage_bytes(), 48 * N + 16 * N.div_ceil(256) + 44);
    let start = |case, replicate, first, x| -> staged_physics::Result<Run> {
        let mut inputs = Inputs::new();
        q.bind(&mut inputs, [x; N])?;
        v.bind(&mut inputs, [1.; N])?;
        chain.bind_coupling(&mut inputs, C)?;
        heat.bind(&mut inputs, &e, case, replicate, first)?;
        plan.instantiate(inputs)
    };
    let mut schema = plan.checkpoint_schema("thermal", 1)?;
    schema.field("q", q.field())?;
    schema.field("v", v.field())?;
    schema.initial("initial", &initial)?;
    chain.checkpoint_coupling(&mut schema, "coupling")?;
    heat.checkpoint(&mut schema, "seed", "next")?;
    let mut serial = start("a", 0, FIRST, 0.25)?;
    let mut batch = start("b", 0, FIRST, 0.25)?;
    let mut independent = start("c", 1, FIRST, 0.25)?;
    let mut state = ([0.25; N], [1.; N]);
    let mut scratch = ([0.; N], [0.; N]);
    let method = Baoab.prepare(DT)?;
    let bath = LangevinBath::new(FrictionRate(0.5), ThermalEnergy(3.))?
        .velocity_step(Mass(2.), TimeStep(DT))?;
    for (k, draws) in z.as_chunks::<N>().0.iter().enumerate() {
        method.advance(
            (&state.0, &state.1),
            (&mut scratch.0, &mut scratch.1),
            |[l, x, r]| ((-4. * x - C * (x - l)) - C * (x - r)) / 2.,
            |i, u| bath.apply(u, draws[usize::try_from(i).ok()?]).ok(),
        )?;
        std::mem::swap(&mut state, &mut scratch);
        serial.execute()?;
        assert_eq!(
            serial.observe(heat.next_event())?,
            [FIRST + u64::try_from(k)? + 1]
        );
        assert_eq!(
            bits(&serial.observe(q.field())?),
            bits(&state.0),
            "q at {k}"
        );
        assert_eq!(
            bits(&serial.observe(v.field())?),
            bits(&state.1),
            "v at {k}"
        );
    }
    let steps = u64::try_from(STEPS)?;
    batch.execute_steps(steps)?;
    independent.execute_steps(steps)?;
    assert_ne!(
        bits(&batch.observe(q.field())?),
        bits(&independent.observe(q.field())?)
    );
    let expected = schema.export(&serial.checkpoint()?)?;
    assert_eq!(schema.export(&batch.checkpoint()?)?, expected);
    assert_eq!(
        batch.observe(&energy)?.to_bits(),
        serial.observe(&energy)?.to_bits()
    );
    let mut odd = start("a", 0, FIRST, 0.25)?;
    odd.execute_steps(3)?;
    let saved = schema.export(&odd.checkpoint()?)?;
    let mut resumed = schema.import(&saved)?.into_run()?;
    for run in [&mut odd, &mut resumed] {
        run.execute_steps(steps - 3)?;
        assert_eq!(schema.export(&run.checkpoint()?)?, expected);
    }
    let mut exhausted = start("a", 0, u64::MAX - 1, 0.25)?;
    exhausted.execute()?;
    let checkpoint = exhausted.checkpoint()?;
    assert!(
        matches!(exhausted.execute(),Err(Error::Execution{completed_steps:1,cause,..}) if *cause==Error::StepOverflow)
    );
    assert_eq!(exhausted.observe(heat.next_event()), Err(Error::InvalidRun));
    exhausted.restore(&checkpoint)?;
    assert_eq!(exhausted.observe(heat.next_event())?, [u64::MAX]);
    Ok(())
}

#[test]
#[ignore = "requires CUDA driver, NVRTC and GPU"]
fn automatic_placement_cold_limit_and_invalid_batch() -> Test {
    let normal = Purpose::named("cold").standard_normal_f64(NormalTransform::Host);
    let experiment = ExperimentRng::splitmix64_v1(
        73,
        [
            Stream::paired("host", 0, "shared"),
            Stream::independent("free", 1),
        ],
        [normal.purpose()],
    )?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(1)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1., 2.)?;
    let mut make = |case, replicate| -> staged_physics::Result<_> {
        let mut events =
            normal.events_for(crate::resolved::manifest(), &experiment, case, replicate)?;
        let step = chain
            .dynamics(&mut q, &mut v)?
            .langevin(0.5, 0.)?
            .integrate(Baoab, DT, &mut events)?;
        Ok((
            events,
            crate::resolved::manifest().program().transition(step),
        ))
    };
    let (_, host) = make("host", 0)?;
    assert_eq!(host.prepare(&context())?.provider(), "host");
    assert!(
        host.prepare(&context().select_device(Required(Gpu)))
            .is_err()
    );
    let (heat, automatic) = make("free", 1)?;
    let device = automatic.prepare(&context())?;
    assert_eq!(device.provider(), "cuda-baoab");
    let host = automatic.prepare(&context().select_device(Required(Cpu)))?;
    let inputs = |x| -> staged_physics::Result<_> {
        let mut data = Inputs::new();
        q.bind(&mut data, [x])?;
        v.bind(&mut data, [1.])?;
        chain.bind_coupling(&mut data, C)?;
        heat.bind(&mut data, &experiment, "free", 1, FIRST)?;
        Ok(data)
    };
    let mut gpu = device.instantiate(inputs(0.25)?)?;
    let mut cpu = host.instantiate(inputs(0.25)?)?;
    gpu.execute_steps(65)?;
    cpu.execute_steps(65)?;
    assert_eq!(
        bits(&gpu.observe(q.field())?),
        bits(&cpu.observe(q.field())?)
    );
    assert_eq!(
        bits(&gpu.observe(v.field())?),
        bits(&cpu.observe(v.field())?)
    );
    assert_eq!(gpu.observe(heat.next_event())?, [FIRST + 65]);
    let mut damaged = device.instantiate(inputs(f64::MAX)?)?;
    assert!(matches!(
        damaged.execute_steps(64),
        Err(Error::Execution {
            operation: "cuda-baoab",
            completed_steps: 0,
            ..
        })
    ));
    assert!(matches!(damaged.checkpoint(), Err(Error::InvalidRun)));
    damaged.restore(&gpu.checkpoint()?)?;
    damaged.execute()?;
    cpu.execute()?;
    assert_eq!(
        bits(&damaged.observe(v.field())?),
        bits(&cpu.observe(v.field())?)
    );
    assert_eq!(damaged.observe(heat.next_event())?, [FIRST + 66]);
    Ok(())
}

#[test]
#[ignore = "requires CUDA driver, NVRTC and GPU"]
fn isolated_bath_shares_the_sampler_and_continues_across_chunks() -> Test {
    let normal = Purpose::named("isolated").standard_normal_f64(NormalTransform::Cuda);
    let e =
        ExperimentRng::splitmix64_v1(100, [Stream::paired("a", 0, "trial")], [normal.purpose()])?;
    let sample = e.bind("a", 0, normal)?.cuda(0)?;
    let z = normals(sample.source(), sample.seed())?;
    let mut events = normal.events_for(crate::resolved::manifest(), &e, "a", 0)?;
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let axis = Axis::with_length(N)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(2., 4.)?;
    let step = chain.bath_step(&mut v, &mut events, 0.5, 3., DT)?;
    let program = crate::resolved::manifest().program().transition(step);
    let plan = program.prepare(&context().select_device(Required(Gpu)))?;
    assert_eq!(plan.provider(), "cuda-bath");
    assert_eq!(plan.storage_bytes(), 16 * N + 20);
    let mut data = Inputs::new();
    v.bind(&mut data, [1.; N])?;
    events.bind(&mut data, &e, "a", 0, FIRST)?;
    let mut run = plan.instantiate(data)?;
    let mut expected = [1.; N];
    let bath = LangevinBath::new(FrictionRate(0.5), ThermalEnergy(3.))?
        .velocity_step(Mass(2.), TimeStep(DT))?;
    for draws in z.as_chunks::<N>().0 {
        for (v, z) in expected.iter_mut().zip(draws) {
            *v = bath.apply(*v, *z)?;
        }
    }
    let steps = u64::try_from(STEPS)?;
    run.execute()?;
    let checkpoint = run.checkpoint()?;
    run.execute_steps(steps - 1)?;
    assert_eq!(bits(&run.observe(v.field())?), bits(&expected));
    run.restore(&checkpoint)?;
    run.execute_steps(17)?;
    run.execute_steps(steps - 18)?;
    assert_eq!(bits(&run.observe(v.field())?), bits(&expected));
    assert_eq!(run.observe(events.next_event())?, [FIRST + steps]);
    Ok(())
}
