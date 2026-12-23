//! Independent W01 comparators. No calls to any staged library.

mod cpu;
#[cfg(feature = "cuda")]
mod gpu;
#[cfg(feature = "cuda")]
mod mixed;
mod reference;

use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

const H: f64 = 1.0 / 64.0;
const PERIOD: usize = 64;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Contiguous displacement and velocity arrays in increasing site order.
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
        let mut y = Self::zeros(n);
        if n == 3 {
            y.q[0] = 1.0;
        } else {
            for i in 0..n {
                y.q[i] = (f64::from(u32::try_from((i * 17) % 251).unwrap()) - 125.0) / 128.0;
                y.v[i] = (f64::from(u32::try_from((i * 31) % 127).unwrap()) - 63.0) / 256.0;
            }
        }
        y
    }
}

/// One block always ends at an observation boundary. Final readback belongs to finish.
trait Engine {
    fn advance(&mut self) -> Result<()>;
    fn energy(&mut self) -> Result<f64>;
    fn finish(self: Box<Self>) -> Result<State>;
}

struct Reference(State, f64, usize);
impl Engine for Reference {
    fn advance(&mut self) -> Result<()> {
        for _ in 0..self.2 {
            reference::step(&mut self.0, self.1, H);
        }
        Ok(())
    }
    fn energy(&mut self) -> Result<f64> {
        Ok(reference::energy(&self.0, self.1))
    }
    fn finish(self: Box<Self>) -> Result<State> {
        Ok(self.0)
    }
}

fn prepare(provider: &str, y: State, c: f64, period: usize) -> Result<Box<dyn Engine>> {
    match provider {
        "oracle" => Ok(Box::new(Reference(y, c, period))),
        "cpu1" | "cpu4" => Ok(Box::new(cpu::Cpu::new(y, c, period, provider == "cpu4")?)),
        #[cfg(feature = "cuda")]
        "mixed" => Ok(Box::new(mixed::Mixed::new(y, c, period)?)),
        #[cfg(feature = "cuda")]
        "cuda" => Ok(Box::new(gpu::Gpu::new(y, c, period)?)),
        _ => Err(format!("unavailable provider {provider}").into()),
    }
}

/// Check individual steps and entire observation intervals including partial blocks.
fn verify(provider: &str) -> Result<()> {
    reference::verify_modes();
    for (n, c, period) in [
        (3, 0.0, 1),
        (3, 1.0, 1),
        (5, 1.0, 1),
        (257, 1.0, 64),
        (1027, 0.0, 64),
    ] {
        let mut expected = State::initial(n);
        let mut actual = prepare(provider, expected.clone(), c, period)?;
        for _ in 0..3 {
            assert_eq!(
                actual.energy()?.to_bits(),
                reference::energy(&expected, c).to_bits()
            );
            for _ in 0..period {
                reference::step(&mut expected, c, H);
            }
            actual.advance()?;
        }
        let y = actual.finish()?;
        for (i, (a, b)) in
            y.q.iter()
                .chain(&y.v)
                .zip(expected.q.iter().chain(&expected.v))
                .enumerate()
        {
            assert!(
                a.is_finite() && a.to_bits() == b.to_bits(),
                "{provider} n={n} item {i}: {a} != {b}"
            );
        }
    }
    Ok(())
}

/// Use a single wall clock for setup, recurring observations and final synchronized output.
fn sample(provider: &str, case: &str, path: &str) -> Result<()> {
    let (n, steps) = match case {
        "compact" => (65_536, 2048),
        "large" => (1_048_576, 512),
        _ => return Err(format!("unknown case {case}").into()),
    };
    let start = Instant::now();
    let mut engine = prepare(provider, State::initial(n), 1.0, PERIOD)?;
    let mut energies = Vec::with_capacity(steps / PERIOD + 1);
    let initial = engine.energy()?;
    assert!(initial.is_finite() && initial > 0.0);
    energies.push(initial);
    let ready = Instant::now();
    for _ in 0..steps / PERIOD {
        engine.advance()?;
        let energy = engine.energy()?;
        assert!(energy.is_finite() && (energy / initial - 1.0).abs() < 1e-6);
        energies.push(energy);
    }
    let last = Instant::now();
    let y = engine.finish()?;
    let end = Instant::now();
    let mut file = BufWriter::new(File::create_new(path)?);
    for x in energies.iter().chain(&y.q).chain(&y.v) {
        assert!(x.is_finite());
        file.write_all(&x.to_le_bytes())?;
    }
    file.flush()?;
    println!(
        "{} {} {} {}",
        (ready - start).as_nanos(),
        (last - ready).as_nanos(),
        (end - last).as_nanos(),
        (end - start).as_nanos()
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [mode, backend] if mode == "verify" => verify(backend),
        [mode, backend, case, path] if mode == "sample" => sample(backend, case, path),
        _ => Err("expected verify PROVIDER or sample PROVIDER CASE NEW_FILE".into()),
    }
}
