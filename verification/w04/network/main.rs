//! One fresh process per strategy. Exclude argument parsing, serialization
//! and diagnostic-only transfer calibration from the four wall timers.
mod boundary;
#[path = "../src/cost.rs"]
mod cost;
mod cpu;
mod mixed;
#[path = "../src/resident.rs"]
mod resident;
#[path = "../src/sizes.rs"]
mod sizes;
mod staged;
#[path = "../src/workers.rs"]
mod workers;

use cost::Grant;
use staged_physics::{
    FormationRule, Impulse, LinearSpring, PairImpulse,
    compute::TransferCost,
    math::{CartesianSpace, Pair, PairMode},
};
use std::{
    env,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const DT: f64 = 1. / 32.;
const K: f64 = 1. / 1024.;
const LINK: f64 = 1. / 128.;
const PERIOD: f64 = 16.;
const RADIUS: f64 = 4.;
const BATCH: u64 = 16;
const RULE: FormationRule = FormationRule::MaximumCardinality;

fn kick(value: f64) -> PairImpulse<2> {
    PairImpulse::balanced([Impulse(value), Impulse(0.)])
}

struct Input {
    x: Vec<[f64; 2]>,
    v: Vec<[f64; 2]>,
    masses: Vec<f64>,
}
impl Input {
    fn new(n: u32) -> Result<Self> {
        Ok(Self {
            x: (0..n)
                .map(|i| {
                    let g = i / 4;
                    [
                        f64::from(3 * g % 16) + f64::from(i % 4) * f64::from(g % 32) / 2.,
                        f64::from(7 * g % 16),
                    ]
                })
                .collect(),
            v: (0..n).map(|i| [4. * f64::from(i % 4) - 6., 0.]).collect(),
            masses: vec![1.; usize::try_from(n)?],
        })
    }
}

fn slots(n: usize) -> Vec<Pair> {
    (0..n)
        .step_by(4)
        .flat_map(|i| {
            [(1, 2), (0, 1), (2, 3)]
                .map(move |(a, b)| PairMode::Unordered.pair(i + a, i + b).unwrap())
        })
        .collect()
}

struct Output {
    completed: u64,
    time: f64,
    x: Vec<f64>,
    v: Vec<f64>,
}

trait Engine {
    fn dispatch(&mut self) -> cost::Dispatch {
        cost::Dispatch::default()
    }
    fn provider(&self) -> &'static str;
    fn cpu_costs(&self) -> Option<[u128; 2]> {
        None
    }
    fn costs(&self) -> Option<[u128; 2]> {
        None
    }
    fn observe(&mut self) -> Result<(f64, Vec<u64>)>;
    fn batch(&mut self) -> Result<()>;
    fn finish(self: Box<Self>) -> Result<Output>;
    // Counts of formations, retirements, surviving link-steps, contested
    // quartet-steps, membership updates and nonzero impulse uploads.
    fn counts(&self) -> [usize; 6] {
        [0; 6]
    }
}

fn main() -> Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let [_, job, n, path, words @ .., down, up, wait, phase] = args.as_slice() else {
        return Err("expected job n output costs down up wait phase".into());
    };
    let n = n.parse::<u32>()?;
    let steps = sizes::steps(n)?;
    let inspect = words.first().is_some_and(|w| w == "inspect");
    let cost = Grant::parse(&words[usize::from(inspect)..])?;
    let profiled = matches!(cost, Grant::Profile(..));
    let traffic = TransferCost {
        download_ps: down.parse()?,
        upload_ps: up.parse()?,
        sync_ns: wait.parse()?,
    };
    // Holdout preflight counts events without fitting transfer prices.
    let diagnostic = matches!(phase.as_str(), "diagnostic" | "preflight");
    let mut samples = Vec::with_capacity(usize::try_from(1 + steps / BATCH)?);
    let start = Instant::now();
    let input = Input::new(n)?;
    let mut engine: Box<dyn Engine> = match job.as_str() {
        "direct" | "indexed" | "workers" | "workers2" | "workers3" | "workers4" => {
            Box::new(cpu::Host::new(input, job, diagnostic)?)
        }
        "hybrid" => Box::new(mixed::Native::new(input, diagnostic)?),
        "shared2" | "shared3" | "shared4" | "pool" | "cpu-auto" | "cpu" | "mixed" | "automatic" => {
            Box::new(staged::Prepared::new(input, job, cost, traffic)?)
        }
        _ => return Err("unknown job".into()),
    };
    let dispatch = inspect.then(|| engine.dispatch());
    let provider = engine.provider();
    let costs = engine.costs();
    let cpu_costs = engine.cpu_costs();
    samples.push(engine.observe()?);
    let ready = Instant::now();
    for _ in 0..steps / BATCH {
        engine.batch()?;
        samples.push(engine.observe()?);
    }
    let done = Instant::now();
    let counts = engine.counts();
    let output = engine.finish()?;
    let end = Instant::now();
    if output.completed != steps || output.time != f64::from(u32::try_from(steps)?) * DT {
        return Err("invalid step or time".into());
    }
    let mut file = BufWriter::new(File::create_new(path)?);
    file.write_all(&output.completed.to_le_bytes())?;
    file.write_all(&output.time.to_le_bytes())?;
    for (energy, ids) in samples {
        if !energy.is_finite() || ids.len() != usize::try_from(n)? * 3 / 4 + 1 {
            return Err("invalid observation".into());
        }
        file.write_all(&energy.to_le_bytes())?;
        for id in ids {
            file.write_all(&id.to_le_bytes())?
        }
    }
    for value in output.x.iter().chain(&output.v) {
        if !value.is_finite() {
            return Err("nonfinite output".into());
        }
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    let calibration = if phase == "diagnostic" && job == "hybrid" {
        mixed::calibrate(usize::try_from(n)?)?
    } else {
        [0; 3]
    };
    println!(
        "{provider} {} {} {} {} {counts:?} {calibration:?}",
        (ready - start).as_nanos(),
        (done - ready).as_nanos(),
        (end - done).as_nanos(),
        (end - start).as_nanos()
    );
    if let Some(dispatch) = dispatch {
        dispatch.report();
    }
    if profiled && let Some(pair) = costs {
        println!("{pair:?}");
    }
    if let Some(pair) = cpu_costs {
        println!("cpu {pair:?}");
    }
    Ok(())
}
