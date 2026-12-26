//! Fixed W03 moment fixture. Use only public staged transitions to generate
//! the fields. The independent reference and reductions live in moments.py.
use staged_physics::{
    Axis, Baoab, Dimensionless, Displacement, Model, RungeKutta4, Velocity,
    compute::{Cpu, ExecutionContext, Gpu, Inputs, Projection, Reader, Required, Run},
    math::random::{ExperimentRng, NormalTransform, Purpose, Stream},
};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
};

const N: usize = 256;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
enum Law {
    None,
    Signed,
    Real,
}
#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    chain: bool,
    bath: bool,
    jump: Law,
    frequency: u64,
    gpu: &'static str,
}
impl Case {
    const fn new(
        name: &'static str,
        chain: bool,
        bath: bool,
        jump: Law,
        frequency: u64,
        gpu: &'static str,
    ) -> Self {
        Self {
            name,
            chain,
            bath,
            jump,
            frequency,
            gpu,
        }
    }
    fn streams(self) -> u64 {
        if self.bath { 16 } else { 512 }
    }
    fn observations(self) -> Vec<u64> {
        if self.bath {
            (0..64)
                .flat_map(|j| [64 + 16 * j, 65 + 16 * j])
                .map(|t| t * self.frequency)
                .collect()
        } else {
            vec![256, 512]
        }
    }
}
const CASES: [Case; 9] = [
    Case::new("bath", false, true, Law::None, 64, "cuda-bath"),
    Case::new("baoab", true, true, Law::None, 64, "cuda-baoab"),
    Case::new("quarter", true, true, Law::None, 4, "cuda-baoab"),
    Case::new("half", true, true, Law::None, 2, "cuda-baoab"),
    Case::new(
        "bath-word",
        false,
        true,
        Law::Signed,
        64,
        "cuda-bath-impulse",
    ),
    Case::new(
        "baoab-word",
        true,
        true,
        Law::Signed,
        64,
        "cuda-baoab-impulse",
    ),
    Case::new("word", false, false, Law::Signed, 64, "cuda-impulse"),
    Case::new("real", false, false, Law::Real, 64, "cuda-impulse"),
    Case::new("rk4-word", true, false, Law::Signed, 64, "cuda-rk4-impulse"),
];

/// Clock observation belongs to the same completed boundary as the returned fields.
fn clock(run: &Run, field: &Option<Reader<u64>>, first: u64) -> Result<u64> {
    let Some(reader) = field else { return Ok(0) };
    let value = run.observe(reader.field())?[0];
    if value != first + run.completed_steps() {
        return Err("event mismatch".into());
    }
    Ok(value)
}
fn write_field(out: &mut impl Write, x: Vec<f64>) -> Result<()> {
    if x.len() != N || !x.iter().all(|a| a.is_finite()) {
        return Err("invalid field".into());
    }
    for value in x {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

/// Prepare once for the case and bind each independent replicate from rest.
fn evaluate(case: Case, cuda: bool, out: &mut impl Write) -> Result<()> {
    let (ctx, normal) = if cuda {
        (
            ExecutionContext::declare()
                .grant_gpu(Projection {
                    cpu_ps: 1000,
                    gpu_ps: 200,
                    cpu_fixed_ns: 0,
                    gpu_fixed_ns: 1000,
                })
                .select_device(Required(Gpu)),
            NormalTransform::Cuda,
        )
    } else {
        (
            ExecutionContext::declare().select_device(Required(Cpu)),
            NormalTransform::Host,
        )
    };
    let normal = Purpose::named("w03.heat").standard_normal_f64(normal);
    let word = Purpose::named("w03.jump").word(0);
    let real = Purpose::named("w03.jump").unit_f64(0);
    let mut purposes = Vec::new();
    if case.bath {
        purposes.push(normal.purpose());
    }
    match case.jump {
        Law::None => (),
        Law::Signed => purposes.push(word.purpose()),
        Law::Real => purposes.push(real.purpose()),
    }
    let streams = (0..case.streams()).map(|r| Stream::independent(case.name, r));
    let experiment = ExperimentRng::splitmix64_v1(7303, streams, purposes)?;
    let manifest = staged_physics::compute::Executor::manifest(
        &staged_physics::compute::ExecutionContext::declare(),
    );
    let model = Model::resolve(manifest, Dimensionless)?;
    let axis = Axis::with_length(N)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1., 1.)?;
    let h = 1. / f64::from(u32::try_from(case.frequency)?);
    let mut program = manifest.program();
    let mut heat = None;
    if case.bath {
        let mut events = normal.events_for(manifest, &experiment, case.name, 0)?;
        let step = if case.chain {
            chain
                .dynamics(&mut q, &mut v)?
                .langevin(0.5, 2.)?
                .integrate(Baoab, h, &mut events)?
        } else {
            chain.bath_step(&mut v, &mut events, 0.5, 2., h)?
        };
        program = program.transition(step);
        heat = Some(events);
    } else if case.chain {
        program = program.transition(chain.dynamics(&mut q, &mut v)?.integrate(RungeKutta4, h)?);
    }
    let mut signs = None;
    let mut reals = None;
    match case.jump {
        Law::None => (),
        Law::Signed => {
            let mut events = word.events_for(manifest, &experiment, case.name, 0)?;
            program = program.transition(chain.impulses(&mut v, &mut events, 1. / 32., |w| {
                w.bit::<63>().select(1., -1.)
            })?);
            signs = Some(events);
        }
        Law::Real => {
            let mut events = real.events_for(manifest, &experiment, case.name, 0)?;
            program = program.transition(chain.impulses(&mut v, &mut events, 1. / 32., |u| {
                u.scalar_multiplication(2.).scalar_subtraction(1.)
            })?);
            reals = Some(events);
        }
    }
    let plan = program.prepare(&ctx)?;
    let provider = plan.provider();
    if provider != if cuda { case.gpu } else { "host" } {
        return Err("unexpected provider".into());
    }
    let heat_clock = heat.as_ref().map(|e| e.next_event().reader());
    let jump_clock = signs
        .as_ref()
        .map(|e| e.next_event().reader())
        .or_else(|| reals.as_ref().map(|e| e.next_event().reader()));
    writeln!(out, "{} {provider}", case.name)?;
    let times = case.observations();
    for r in 0..case.streams() {
        let seed = experiment.resolved_seed(case.name, r)?;
        let mut inputs = Inputs::new();
        v.bind(&mut inputs, [0.; N])?;
        if case.chain {
            q.bind(&mut inputs, [0.; N])?;
            chain.bind_coupling(&mut inputs, 1.)?;
        }
        if let Some(e) = &heat {
            e.bind(&mut inputs, &experiment, case.name, r, 11)?;
        }
        if let Some(e) = &signs {
            e.bind(&mut inputs, &experiment, case.name, r, 23)?;
        }
        if let Some(e) = &reals {
            e.bind(&mut inputs, &experiment, case.name, r, 23)?;
        }
        let mut run = plan.instantiate(inputs)?;
        for &step in &times {
            run.execute_steps(
                step.checked_sub(run.completed_steps())
                    .ok_or("time order")?,
            )?;
            if run.completed_steps() != step {
                return Err("step mismatch".into());
            }
            for value in [
                r,
                seed,
                step,
                clock(&run, &heat_clock, 11)?,
                clock(&run, &jump_clock, 23)?,
            ] {
                out.write_all(&value.to_le_bytes())?;
            }
            write_field(out, run.observe(v.field())?)?;
            if case.chain {
                write_field(out, run.observe(q.field())?)?;
            }
        }
    }
    out.flush()?;
    eprintln!(
        "{} {provider} {} independent streams",
        case.name,
        case.streams()
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let [_, mode, path] = args.as_slice() else {
        return Err("usage: w03 host|cuda NEW_FIELDS".into());
    };
    let cuda = match mode.as_str() {
        "host" => false,
        "cuda" if cfg!(feature = "cuda") => true,
        _ => return Err("unsupported mode or missing cuda feature".into()),
    };
    let mut out = BufWriter::new(File::create_new(path)?);
    writeln!(out, "W03-v1 {mode} {N}")?;
    for case in CASES {
        evaluate(case, cuda, &mut out)?;
    }
    Ok(())
}

#[test]
fn observation_boundaries() {
    for case in CASES {
        let times = case.observations();
        if case.bath {
            assert_eq!(times.len(), 128);
            for (j, pair) in times.as_chunks::<2>().0.iter().enumerate() {
                let t = 64 + 16 * u64::try_from(j).unwrap();
                assert_eq!(*pair, [t * case.frequency, (t + 1) * case.frequency]);
            }
        } else {
            assert_eq!(times, [256, 512]);
        }
    }
}
