//! W01 through the public physics facade. Optional binary export uses the native fixture order.

use staged_physics::{
    Axis, Dimensionless, Displacement, Model, RungeKutta4, Velocity,
    compute::{Cpu, ExecutionContext, Inputs, Program, Required},
};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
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
    let (sites, steps, file) = match args.as_slice() {
        [] => (3, 64, None),
        [case, path] if case == "compact" => (65_536, 2048, Some(path)),
        [case, path] if case == "large" => (1_048_576, 512, Some(path)),
        _ => return Err("expected no arguments or compact|large NEW_FILE".into()),
    };
    let model = Model::declare(Dimensionless);
    let axis = Axis::with_length(sites)?;
    let mut q = Displacement::declare(&model, &axis)?;
    let mut v = Velocity::declare(&model, &axis)?;
    let chain = model.spring_chain(1.0, 1.0)?;
    let energy = chain.energy(&q, &v)?;
    let initial = energy.at_initialization();
    let evolution = chain
        .dynamics(&mut q, &mut v)?
        .integrate(RungeKutta4, 1.0 / 64.0)?;
    let program = Program::declare()
        .transition(evolution)
        .retain(&initial)
        .retain(&energy);
    let context = ExecutionContext::declare().select_device(Required(Cpu));
    let plan = program.prepare(&context)?;

    let mut data = Inputs::new();
    let (positions, velocities) = inputs(sites);
    q.bind(&mut data, positions)?;
    v.bind(&mut data, velocities)?;
    chain.bind_coupling(&mut data, 1.0)?;
    let mut run = plan.instantiate(data)?;
    let start = run.observe(&initial)?;
    let mut energies = vec![start];
    for _ in 0..steps / 64 {
        run.execute_steps(64)?;
        let current = run.observe(&energy)?;
        if (current / start - 1.0).abs() >= 1e-6 {
            return Err("energy drift exceeded W01 limit".into());
        }
        energies.push(current);
    }
    let positions = run.observe(q.field())?;
    let velocities = run.observe(v.field())?;
    assert_eq!(run.observe(&initial)?.to_bits(), start.to_bits());
    assert_eq!(run.completed_steps(), steps);
    println!(
        "{sites} sites, {steps} steps, energy {start} to {}",
        energies.last().unwrap()
    );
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
