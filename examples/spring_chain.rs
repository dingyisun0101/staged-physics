//! W01 through the public physics facade. Optional binary export uses the native fixture order.

use staged_physics::{
    Axis, Dimensionless, Displacement, Model, RungeKutta4, Velocity,
    compute::{Cpu, ExecutionContext, Inputs, Required},
};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

/// The same deterministic inputs as the independent native fixture, with checked conversion.
fn inputs(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 3 {
        return (vec![1.0, 0.0, 0.0], vec![0.0; 3]);
    }
    (0..n)
        .map(|i| {
            let position = f64::from(u32::try_from(17 * i % 251).unwrap());
            let velocity = f64::from(u32::try_from(31 * i % 127).unwrap());
            ((position - 125.0) / 128.0, (velocity - 63.0) / 256.0)
        })
        .unzip()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (backend, args) = match args.as_slice() {
        [mode, provider, tail @ ..] if mode == "sample" => (provider.as_str(), tail),
        rest => ("cpu1", rest),
    };
    let (sites, steps, file) = match args {
        [] => (3, 64, None),
        [case, path] if case == "compact" => (65_536, 2048, Some(path)),
        [case, path] if case == "large" => (1_048_576, 512, Some(path)),
        _ => return Err("expected no arguments or compact|large NEW_FILE".into()),
    };
    let begin = Instant::now();
    let manifest = staged_physics::compute::Executor::manifest(
        &staged_physics::compute::ExecutionContext::declare(),
    );
    let model = Model::resolve(manifest, Dimensionless)?;
    let axis = Axis::with_length(sites)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let energy = chain.energy(&q, &v)?;
    let initial = energy.at_initialization();
    let evolution = chain
        .dynamics(&mut q, &mut v)?
        .integrate(RungeKutta4, 1.0 / 64.0)?;
    let program = manifest
        .program()
        .transition(evolution)
        .retain(&initial)
        .retain(&energy);
    let context = context(backend)?;
    let plan = program.prepare(&context)?;

    let provider = plan.provider();
    let costs = plan.projected_costs();
    let storage = plan.storage_bytes();
    let mut data = Inputs::new();
    let (positions, velocities) = inputs(sites);
    q.bind(&mut data, positions)?;
    v.bind(&mut data, velocities)?;
    chain.bind_coupling(&mut data, 1.0)?;
    let mut run = plan.instantiate(data)?;
    let start = run.observe(&initial)?;
    assert!(start.is_finite() && start > 0.0);
    let mut energies = Vec::with_capacity(usize::try_from(steps / 64 + 1)?);
    energies.push(start);
    let ready = Instant::now();
    for _ in 0..steps / 64 {
        run.execute_steps(64)?;
        let current = run.observe(&energy)?;
        if (current / start - 1.0).abs() >= 1e-6 {
            return Err("energy drift exceeded W01 limit".into());
        }
        energies.push(current);
    }
    let last = Instant::now();
    let positions = run.observe(q.field())?;
    let velocities = run.observe(v.field())?;
    assert_eq!(run.observe(&initial)?.to_bits(), start.to_bits());
    assert_eq!(run.completed_steps(), steps);
    drop((run, plan, program, context, chain, q, v));
    let end = Instant::now();
    eprintln!("provider={provider} projection_ps={costs:?} storage_bytes={storage}");
    if file.is_some() {
        println!(
            "{} {} {} {}",
            (ready - begin).as_nanos(),
            (last - ready).as_nanos(),
            (end - last).as_nanos(),
            (end - begin).as_nanos()
        );
    } else {
        println!(
            "{sites} sites, {steps} steps, energy {start} to {}",
            energies.last().unwrap()
        );
    }
    if let Some(path) = file {
        let mut out = BufWriter::new(File::create_new(path)?);
        for x in energies.iter().chain(&positions).chain(&velocities) {
            out.write_all(&x.to_le_bytes())?;
        }
        out.flush()?;
    } else {
        println!("q = {positions:?}\nv = {velocities:?}");
    }
    Ok(())
}

/// W01 projections come from the earlier native baseline on the qualification host.
/// The fixed GPU term covers graph dispatch and the scheduled scalar readback.
fn context(backend: &str) -> Result<ExecutionContext, Box<dyn std::error::Error>> {
    let context = ExecutionContext::declare();
    match backend {
        "cpu1" => Ok(context.select_device(Required(Cpu))),
        #[cfg(feature = "parallel")]
        "cpu4" => Ok(context
            .cpu_workers(4.try_into()?)?
            .select_device(Required(Cpu))),
        #[cfg(all(feature = "cuda", feature = "parallel"))]
        "cuda" | "automatic" => {
            use staged_physics::compute::{Automatic, Gpu, Projection};
            let context = context.grant_gpu(Projection {
                cpu_ps: 520,
                gpu_ps: 195,
                cpu_fixed_ns: 3000,
                gpu_fixed_ns: 1000,
            });
            if backend == "cuda" {
                Ok(context.select_device(Required(Gpu)))
            } else {
                Ok(context.cpu_workers(4.try_into()?)?.select_device(Automatic))
            }
        }
        _ => Err(format!("unsupported provider or disabled feature {backend}").into()),
    }
}
