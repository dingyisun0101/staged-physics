//! Native CPU comparator. Each output is computed directly from a five-site window.

use crate::{Engine, H, Result, State};
use rayon::prelude::*;

#[inline(always)]
fn site(q: [f64; 5], v: [f64; 5], c: f64) -> (f64, f64) {
    let force = |l: f64, x: f64, r: f64| -x + c * (l - x) + c * (r - x);
    let half = H * 0.5;
    let second = |i: usize| q[i] + half * v[i];
    let a = |i: usize| force(q[i - 1], q[i], q[i + 1]);
    let b = |i: usize| force(second(i - 1), second(i), second(i + 1));
    let v2 = |i: usize| v[i] + half * a(i);
    let v3 = |i: usize| v[i] + half * b(i);
    let third = |i: usize| q[i] + half * v2(i);
    let fourth = |i: usize| q[i] + H * v3(i);
    let d = force(third(1), third(2), third(3));
    let e = force(fourth(1), fourth(2), fourth(3));
    let dq = v[2] + 2.0 * v2(2) + 2.0 * v3(2) + (v[2] + H * d);
    let dv = a(2) + 2.0 * b(2) + 2.0 * d + e;
    (q[2] + (H / 6.0) * dq, v[2] + (H / 6.0) * dv)
}

/// Even reflection at half a grid spacing beyond either end makes the exterior force zero.
fn border(x: &[f64], i: usize) -> [f64; 5] {
    std::array::from_fn(|j| {
        let p = i + j;
        x[if p < 2 {
            1 - p
        } else if p >= x.len() + 2 {
            2 * x.len() + 1 - p
        } else {
            p - 2
        }]
    })
}

/// Split off the ends so the interior loop has contiguous loads and no boundary branches.
fn block(y: &State, c: f64, start: usize, q: &mut [f64], v: &mut [f64]) {
    let n = y.q.len();
    let lo = 2usize.saturating_sub(start).min(q.len());
    let hi = (n - 2).saturating_sub(start).min(q.len()).max(lo);
    for j in (0..lo).chain(hi..q.len()) {
        let i = start + j;
        (q[j], v[j]) = site(border(&y.q, i), border(&y.v, i), c);
    }
    if hi == lo {
        return;
    }
    let from = start + lo - 2;
    let length = hi - lo;
    let x = &y.q[from..from + length + 4];
    let u = &y.v[from..from + length + 4];
    let q = &mut q[lo..hi];
    let v = &mut v[lo..hi];
    for i in 0..length {
        (q[i], v[i]) = site(
            x[i..i + 5].try_into().unwrap(),
            u[i..i + 5].try_into().unwrap(),
            c,
        );
    }
}

const TILE: usize = 8192;

/// Resident inputs, scratch and energy partials. Only the parallel candidate creates workers.
pub(super) struct Cpu {
    pub(super) current: State,
    next: State,
    coupling: f64,
    period: usize,
    pool: Option<rayon::ThreadPool>,
    partials: Vec<f64>,
}

impl Cpu {
    pub(super) fn new(y: State, c: f64, period: usize, parallel: bool) -> Result<Self> {
        let n = y.q.len();
        assert!(n >= 3 && y.v.len() == n);
        let pool = if parallel {
            Some(rayon::ThreadPoolBuilder::new().num_threads(4).build()?)
        } else {
            None
        };
        Ok(Self {
            current: y,
            next: State::zeros(n),
            coupling: c,
            period,
            pool,
            partials: vec![0.0; n.div_ceil(256)],
        })
    }
}

/// Match the exact GPU addition tree even for a partially filled final block.
pub(super) fn reduce(mut values: [f64; 256]) -> f64 {
    for half in [128, 64, 32, 16, 8, 4, 2, 1] {
        for i in 0..half {
            values[i] += values[i + half];
        }
    }
    values[0]
}

impl Engine for Cpu {
    fn advance(&mut self) -> Result<()> {
        let (y, next) = (&mut self.current, &mut self.next);
        let c = self.coupling;
        if let Some(pool) = &self.pool {
            pool.install(|| {
                for _ in 0..self.period {
                    next.q
                        .par_chunks_mut(TILE)
                        .zip(next.v.par_chunks_mut(TILE))
                        .enumerate()
                        .for_each(|(i, (q, v))| block(y, c, i * TILE, q, v));
                    std::mem::swap(y, next);
                }
            });
        } else {
            for _ in 0..self.period {
                block(y, c, 0, &mut next.q, &mut next.v);
                std::mem::swap(y, next);
            }
        }
        Ok(())
    }

    fn energy(&mut self) -> Result<f64> {
        let y = &self.current;
        let c = self.coupling;
        let sum = |(b, out): (usize, &mut f64)| {
            let mut values = [0.0; 256];
            let start = b * 256;
            for (j, t) in values.iter_mut().enumerate().take(y.q.len() - start) {
                let i = start + j;
                let (q, v) = (y.q[i], y.v[i]);
                let dx = y.q.get(i + 1).copied().unwrap_or(q) - q;
                *t = 0.5 * ((v * v + q * q) + c * (dx * dx));
            }
            *out = reduce(values);
        };
        if let Some(pool) = &self.pool {
            pool.install(|| self.partials.par_iter_mut().enumerate().for_each(sum));
        } else {
            self.partials.iter_mut().enumerate().for_each(sum);
        }
        let mut n = self.partials.len();
        while n > 1 {
            for b in 0..n.div_ceil(256) {
                let chunk = &self.partials[b * 256..(b * 256 + 256).min(n)];
                let mut a = [0.0; 256];
                a[..chunk.len()].copy_from_slice(chunk);
                self.partials[b] = reduce(a);
            }
            n = n.div_ceil(256);
        }
        Ok(self.partials[0])
    }

    fn finish(self: Box<Self>) -> Result<State> {
        Ok(self.current)
    }
}

#[test]
fn host_matches_whole_array_rk4() -> Result<()> {
    crate::verify("cpu1")?;
    crate::verify("cpu4")
}
