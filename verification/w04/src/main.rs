//! One complete W04 run per invocation. The timer stops before serialization.
mod cpu;
mod gpu;
mod resident;
mod staged;

use staged_physics::{LinearSpring, compute::Projection, math::CartesianSpace};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const DT: f64 = 1.0 / 64.0;
const K: f64 = 1.0 / 1024.0;
const PERIOD: f64 = 16.0;
const RADIUS: f64 = 4.0;
const BATCH: u64 = 16;

struct Input {
    x: Vec<[f64; 2]>,
    v: Vec<[f64; 2]>,
    masses: Vec<f64>,
}

impl Input {
    fn new(n: u32) -> Self {
        Self {
            x: (0..n)
                .map(|i| [f64::from(5 * i % 61) / 4., f64::from(11 * i % 67) / 4.])
                .collect(),
            v: (0..n)
                .map(|i| [(f64::from(i % 7) - 3.) / 8., (f64::from(i % 5) - 2.) / 8.])
                .collect(),
            masses: (0..n).map(|i| 1. + f64::from(i % 3) / 2.).collect(),
        }
    }
}

struct Output {
    completed: u64,
    time: f64,
    x: Vec<f64>,
    v: Vec<f64>,
}

trait Engine {
    fn provider(&self) -> &'static str;
    fn energy(&mut self) -> Result<f64>;
    fn batch(&mut self) -> Result<()>;
    fn finish(self: Box<Self>) -> Result<Output>;
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let [_, mode, n, path, cpu, gpu, cpu_fixed, gpu_fixed] = args.as_slice() else {
        return Err("mode count payload cpu_ps gpu_ps cpu_fixed_ns gpu_fixed_ns".into());
    };
    let n = n.parse::<u32>()?;
    let steps = match n {
        64 => 512,
        512 => 128,
        _ => return Err("unknown size".into()),
    };
    let projection = Projection {
        cpu_ps: cpu.parse()?,
        gpu_ps: gpu.parse()?,
        cpu_fixed_ns: cpu_fixed.parse()?,
        gpu_fixed_ns: gpu_fixed.parse()?,
    };
    let mut energies = Vec::with_capacity(usize::try_from(1 + steps / BATCH)?);
    let start = Instant::now();
    let input = Input::new(n);
    let mut engine: Box<dyn Engine> = match mode.as_str() {
        "direct" | "indexed" => Box::new(cpu::Host::new(input, mode == "indexed")?),
        "cuda" => Box::new(gpu::Radial::new(input)?),
        "cpu" | "gpu" | "automatic" => Box::new(staged::Prepared::new(input, mode, projection)?),
        _ => return Err("unknown mode".into()),
    };
    let provider = engine.provider();
    energies.push(engine.energy()?);
    let ready = Instant::now();
    for _ in 0..steps / BATCH {
        engine.batch()?;
        energies.push(engine.energy()?);
    }
    let done = Instant::now();
    let result = engine.finish()?;
    let end = Instant::now();
    if result.completed != steps || result.time != f64::from(u32::try_from(steps)?) * DT {
        return Err("incorrect physical or logical clock".into());
    }
    let mut file = BufWriter::new(File::create_new(path)?);
    file.write_all(&result.completed.to_le_bytes())?;
    file.write_all(&result.time.to_le_bytes())?;
    for value in energies.iter().chain(&result.x).chain(&result.v) {
        if !value.is_finite() {
            return Err("nonfinite output".into());
        }
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    println!(
        "{provider} {} {} {} {}",
        (ready - start).as_nanos(),
        (done - ready).as_nanos(),
        (end - done).as_nanos(),
        (end - start).as_nanos()
    );
    Ok(())
}
