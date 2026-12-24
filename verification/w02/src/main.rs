//! W02 public-API and independent native drivers. Only the scenario,
//! timing boundaries and output representation are shared.
#[cfg(not(feature = "staged"))]
mod cpu;
#[cfg(not(feature = "staged"))]
mod gpu;
#[cfg(not(feature = "staged"))]
mod mixed;
#[cfg(not(feature = "staged"))]
mod native;
#[cfg(not(feature = "staged"))]
#[allow(dead_code)]
#[path = "../../w01/src/reference.rs"]
mod reference;
#[cfg(feature = "staged")]
mod staged;
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const H: f64 = 1.0 / 64.;
const PERIOD: usize = 64;
const SEED: u64 = 9921301668333747282;
const HEAT: u64 = 7805242745241820276;
const JUMP: u64 = 15234462419334556962;

#[derive(Clone, Copy)]
struct Case {
    chain: bool,
    heat: bool,
    jump: bool,
    real: bool,
    steps: usize,
}
impl Case {
    fn parse(name: &str) -> Self {
        assert!(matches!(
            name,
            "word" | "real" | "bath" | "bath-word" | "rk4" | "rk4-word" | "baoab" | "baoab-word"
        ));
        let heat = name.starts_with("bath") || name.starts_with("baoab");
        Self {
            chain: name.starts_with("rk4") || name.starts_with("baoab"),
            heat,
            jump: name.ends_with("word") || name == "real",
            real: name == "real",
            steps: if heat { 256 } else { 512 },
        }
    }
    #[cfg(not(feature = "staged"))]
    fn cut(self, n: usize) -> usize {
        let divisor = if self.heat {
            64
        } else if self.chain {
            8
        } else {
            32
        };
        (n / divisor / 256).max(1) * 256
    }
    fn clocks(self, steps: u64) -> [u64; 2] {
        [
            if self.heat { 11 + steps } else { 0 },
            if self.jump { 23 + steps } else { 0 },
        ]
    }
}

#[derive(Clone)]
struct State {
    q: Vec<f64>,
    v: Vec<f64>,
}
impl State {
    fn zeros(n: usize) -> Self {
        Self {
            q: vec![0.; n],
            v: vec![0.; n],
        }
    }
    fn initial(n: usize) -> Self {
        let mut y = Self::zeros(n);
        // Three sites are reserved for the shared W01 mode test.
        if n == 3 {
            y.q[0] = 1.;
            return y;
        }
        for i in 0..n {
            y.q[i] = (f64::from(u32::try_from(i * 17 % 251).unwrap()) - 125.) / 128.;
            y.v[i] = (f64::from(u32::try_from(i * 31 % 127).unwrap()) - 63.) / 256.;
        }
        y
    }
}
trait Engine {
    fn advance(&mut self) -> Result<()>;
    fn energy(&mut self) -> Result<f64>;
    fn finish(self: Box<Self>) -> Result<(State, [u64; 2])>;
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let [_, mode, name, length, path] = args.as_slice() else {
        return Err("mode case sites payload".into());
    };
    let n = length.parse::<usize>()?;
    let case = Case::parse(name);
    assert!((1024..=1 << 24).contains(&n));
    let mut energies = Vec::with_capacity(1 + case.steps / PERIOD);
    let start = Instant::now();
    let y = State::initial(n);
    #[cfg(feature = "staged")]
    let mut engine = staged::prepare(mode, case, y)?;
    #[cfg(not(feature = "staged"))]
    let mut engine = native::prepare(mode, case, y)?;
    if case.chain {
        energies.push(engine.energy()?);
    }
    let ready = Instant::now();
    for _ in 0..case.steps / PERIOD {
        engine.advance()?;
        if case.chain {
            energies.push(engine.energy()?);
        }
    }
    let done = Instant::now();
    let (output, clocks) = engine.finish()?;
    let end = Instant::now();
    assert_eq!(clocks, case.clocks(u64::try_from(case.steps)?));
    let mut file = BufWriter::new(File::create_new(path)?);
    for t in clocks {
        file.write_all(&t.to_le_bytes())?;
    }
    for x in energies
        .iter()
        .chain(output.q.iter().filter(|_| case.chain))
        .chain(&output.v)
    {
        if !x.is_finite() {
            return Err("invalid payload".into());
        }
        file.write_all(&x.to_le_bytes())?;
    }
    file.flush()?;
    println!(
        "{} {} {} {}",
        (ready - start).as_nanos(),
        (done - ready).as_nanos(),
        (end - done).as_nanos(),
        (end - start).as_nanos()
    );
    Ok(())
}
