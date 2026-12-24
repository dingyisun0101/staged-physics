//! Direct indexed-v1 coordinates. No staged code is linked into this executable.
use crate::{
    Case, Engine, H, HEAT, JUMP, PERIOD, Result, SEED, State, cpu::Cpu, gpu::Gpu, mixed::Mixed,
    reference,
};

pub(super) fn prepare(mode: &str, case: Case, y: State) -> Result<Box<dyn Engine>> {
    eprintln!(
        "provider={mode} cut={}",
        if mode == "mixed" {
            case.cut(y.v.len())
        } else {
            0
        }
    );
    Ok(match mode {
        "oracle" => Box::new(Oracle { y, case, t: 0 }),
        "cpu1" | "cpu4" => Box::new(Cpu::new(y, case, mode == "cpu4")?),
        "cuda" => Box::new(Gpu::new(y, case, 0)?),
        "mixed" => Box::new(Mixed::new(y, case)?),
        _ => return Err("unknown native mode".into()),
    })
}
const GOLD: u64 = 0x9e3779b97f4a7c15;
fn split(x: u64) -> u64 {
    let z = x.wrapping_add(GOLD);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
fn mix(s: u64, x: u64) -> u64 {
    split(s ^ split(x.wrapping_add(GOLD)))
}
pub(super) fn prefix(t: u64, purpose: u64) -> u64 {
    mix(mix(split(SEED ^ 0x6a09e667f3bcc909), t), purpose)
}
fn event(base: u64, i: usize) -> u64 {
    mix(mix(base, u64::try_from(i).unwrap()), 0)
}
const DEN: f64 = 9007199254740992.;
pub(super) fn impulse(base: u64, i: usize, real: bool) -> f64 {
    let word = mix(event(base, i), 0);
    let x = if real {
        2. * ((word >> 11) as f64 / DEN) - 1.
    } else if word >> 63 == 0 {
        -1.
    } else {
        1.
    };
    x / 32.
}
pub(super) fn normal(base: u64, i: usize) -> f64 {
    let e = event(base, i);
    let u = ((mix(e, 0) >> 11) as f64 + 0.5) / DEN;
    let theta = std::f64::consts::TAU * ((mix(e, 1) >> 11) as f64 / DEN);
    (-2. * u.ln()).sqrt() * theta.cos()
}
pub(super) fn coefficients() -> (f64, f64) {
    ((-0.5 * H).exp(), 2_f64.sqrt() * (-(-H).exp_m1()).sqrt())
}

struct Oracle {
    y: State,
    case: Case,
    t: u64,
}
fn kick(y: &mut State) {
    let mut a: Vec<_> = y.q.iter().map(|x| -x).collect();
    for (i, pair) in y.q.windows(2).enumerate() {
        let f = pair[1] - pair[0];
        a[i] += f;
        a[i + 1] -= f;
    }
    for (v, f) in y.v.iter_mut().zip(a) {
        *v += 0.5 * H * f;
    }
}
fn drift(y: &mut State) {
    for (x, v) in y.q.iter_mut().zip(&y.v) {
        *x += 0.5 * H * v;
    }
}
impl Engine for Oracle {
    fn advance(&mut self) -> Result<()> {
        let (a, b) = coefficients();
        for _ in 0..PERIOD {
            let y = &mut self.y;
            if self.case.heat {
                if self.case.chain {
                    kick(y);
                    drift(y);
                }
                let base = prefix(11 + self.t, HEAT);
                for (i, v) in y.v.iter_mut().enumerate() {
                    *v = a * *v + b * normal(base, i);
                }
                if self.case.chain {
                    drift(y);
                    kick(y);
                }
            } else if self.case.chain {
                reference::step(y, 1., H);
            }
            if self.case.jump {
                let base = prefix(23 + self.t, JUMP);
                for (i, v) in y.v.iter_mut().enumerate() {
                    *v += impulse(base, i, self.case.real);
                }
            }
            self.t += 1;
        }
        Ok(())
    }
    fn energy(&mut self) -> Result<f64> {
        Ok(reference::energy(&self.y, 1.))
    }
    fn finish(self: Box<Self>) -> Result<(State, [u64; 2])> {
        Ok((self.y, self.case.clocks(self.t)))
    }
}
