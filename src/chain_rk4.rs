//! Binary64 open-chain tiles. Only the weighted RK4 combination belongs to math.
use crate::{
    Error, Result, RungeKutta4,
    compute::Tile,
    math::{PairState, Real, ResultIn, Scalar, ThisObject},
};

const SITES: usize = 4096;
const STEPS: usize = 8;
#[derive(Clone, Copy)]
struct ChainRk4(RungeKutta4);

pub(super) fn integrate(
    pair: PairState<'_>,
    method: RungeKutta4,
    dt: f64,
    parameter: &Scalar<Real>,
    acceleration: impl Fn([f64; 3], f64) -> f64 + Send + Sync + 'static,
) -> Result<()> {
    if !dt.is_finite() || dt <= 0. {
        return Err(Error::Kernel("expected a finite positive step"));
    }
    let tile = Tile {
        sites: SITES.try_into().unwrap(),
        steps: (STEPS as u8).try_into().unwrap(),
    };
    pair.result_in(ThisObject)
        .overwrite("RK4", parameter, tile, move |old, p, start, steps, out| {
            ChainRk4(method).block(old, start, steps, out, dt, |triple| acceleration(triple, p))
        })
        .finish()
}
impl ChainRk4 {
    /// Evaluate one site of x'' = f(x_left, x, x_right). The two outer sites
    /// supply the neighbors needed to reconstruct the intermediate stages.
    /// At a physical endpoint, duplicate the endpoint in every intermediate field.
    #[inline(always)]
    fn site(
        self,
        x: [f64; 5],
        v: [f64; 5],
        dt: f64,
        edge: [bool; 2],
        f: &impl Fn([f64; 3]) -> f64,
    ) -> (f64, f64) {
        let half = 0.5 * dt;
        let second = std::array::from_fn::<_, 5, _>(|i| x[i] + half * v[i]);
        let mut third = [0.0; 3];
        let mut fourth = [0.0; 3];
        let mut dv = [0.0; 4];
        let mut dx = [v[2]; 4];
        for j in 0..3 {
            // At a missing neighbor use the center's own three-point window.
            let i = if (j == 0 && edge[0]) || (j == 2 && edge[1]) {
                1
            } else {
                j
            };
            let k1 = f([x[i], x[i + 1], x[i + 2]]);
            let k2 = f([second[i], second[i + 1], second[i + 2]]);
            let v2 = v[i + 1] + half * k1;
            let v3 = v[i + 1] + half * k2;
            third[j] = x[i + 1] + half * v2;
            fourth[j] = x[i + 1] + dt * v3;
            if j == 1 {
                dv[0] = k1;
                dv[1] = k2;
                dx[1] = v2;
                dx[2] = v3;
            }
        }
        dv[2] = f(third);
        dv[3] = f(fourth);
        dx[3] = v[2] + dt * dv[2];
        (self.0.advance(x[2], dt, dx), self.0.advance(v[2], dt, dv))
    }

    /// A single RK4 step depends on sites at most two positions away.
    /// Keep private intermediate states on the worker stack, shrinking each
    /// side by two sites per step until the requested output tile remains.
    #[inline(never)]
    pub(crate) fn block(
        self,
        input: (&[f64], &[f64]),
        start: usize,
        steps: u8,
        out: (&mut [f64], &mut [f64]),
        dt: f64,
        f: impl Fn([f64; 3]) -> f64,
    ) -> crate::Result<()> {
        if steps == 1 {
            return self.apply(input, start, out, dt, &f);
        }
        const CAP: usize = SITES + 4 * STEPS;
        let mut buffers = [([0.0; CAP], [0.0; CAP]); 2];
        let [mut a, mut b] = buffers.each_mut();
        let n = input.0.len();
        let mut origin = 0;
        let mut length = n;
        for remaining in (1..usize::from(steps)).rev() {
            let radius = 2 * remaining;
            let left = start.saturating_sub(radius);
            let right = (start + out.0.len() + radius).min(n);
            let old = if remaining + 1 == usize::from(steps) {
                input
            } else {
                (&a.0[..length], &a.1[..length])
            };
            length = right - left;
            self.apply(
                old,
                left - origin,
                (&mut b.0[..length], &mut b.1[..length]),
                dt,
                &f,
            )?;
            std::mem::swap(&mut a, &mut b);
            origin = left;
        }
        self.apply(
            (&a.0[..length], &a.1[..length]),
            start - origin,
            out,
            dt,
            &f,
        )
    }

    /// Advance both fields from immutable input windows into separate output buffers.
    /// A constant extension at each end defines the missing neighbor at every stage.
    #[inline(never)]
    pub(crate) fn apply(
        self,
        (x, v): (&[f64], &[f64]),
        start: usize,
        (nx, nv): (&mut [f64], &mut [f64]),
        dt: f64,
        f: impl Fn([f64; 3]) -> f64,
    ) -> crate::Result<()> {
        let n = x.len();
        // Only the outermost tiles touch a boundary. All other windows are contiguous.
        let lo = 2usize.saturating_sub(start).min(nx.len());
        let hi = n
            .saturating_sub(2)
            .saturating_sub(start)
            .min(nx.len())
            .max(lo);
        let mut finite = true;
        for j in (0..lo).chain(hi..nx.len()) {
            let i = start + j;
            let window = |field: &[f64]| {
                std::array::from_fn(|j| field[(i + j).saturating_sub(2).min(n - 1)])
            };
            (nx[j], nv[j]) = self.site(window(x), window(v), dt, [i == 0, i == n - 1], &f);
            finite &= nx[j].is_finite() & nv[j].is_finite();
        }
        if hi > lo {
            let from = start + lo - 2;
            let length = hi - lo;
            let x = &x[from..from + length + 4];
            let v = &v[from..from + length + 4];
            let nx = &mut nx[lo..hi];
            let nv = &mut nv[lo..hi];
            let mut bad = 0u64;
            // Cache the two middle stages for a tile and its immediate neighbors.
            // Reconstruct only the two exterior triples per tile.
            const N: usize = 128;
            let half = dt * 0.5;
            let mut third = [0.0; N + 2];
            let mut fourth = [0.0; N + 2];
            let mut dq = [0.0; N + 2];
            let mut dv = [0.0; N + 2];
            let full = length / N * N;
            for base in (0..full).step_by(N) {
                let x = &x[base..base + N + 4];
                let v = &v[base..base + N + 4];
                let nx = &mut nx[base..base + N];
                let nv = &mut nv[base..base + N];
                for j in 0..N + 2 {
                    let a = f([x[j], x[j + 1], x[j + 2]]);
                    let b = f([
                        x[j] + half * v[j],
                        x[j + 1] + half * v[j + 1],
                        x[j + 2] + half * v[j + 2],
                    ]);
                    let v2 = v[j + 1] + half * a;
                    let v3 = v[j + 1] + half * b;
                    third[j] = x[j + 1] + half * v2;
                    fourth[j] = x[j + 1] + dt * v3;
                    dq[j] = v[j + 1] + 2.0 * v2 + 2.0 * v3;
                    dv[j] = a + 2.0 * b;
                }
                for j in 0..N {
                    let d = f([third[j], third[j + 1], third[j + 2]]);
                    let e = f([fourth[j], fourth[j + 1], fourth[j + 2]]);
                    let a = x[j + 2] + (dt / 6.0) * (dq[j + 1] + (v[j + 2] + dt * d));
                    let b = v[j + 2] + (dt / 6.0) * (dv[j + 1] + 2.0 * d + e);
                    nx[j] = a;
                    nv[j] = b;
                    bad |= u64::from(!a.is_finite()) | u64::from(!b.is_finite());
                }
            }
            for j in full..length {
                let (a, b) = self.site(
                    x[j..j + 5].try_into().unwrap(),
                    v[j..j + 5].try_into().unwrap(),
                    dt,
                    [false, false],
                    &f,
                );
                nx[j] = a;
                nv[j] = b;
                bad |= u64::from(!a.is_finite()) | u64::from(!b.is_finite());
            }
            finite &= bad == 0;
        }
        if !finite {
            return Err(crate::Error::Kernel("non-finite RK4 output"));
        }
        Ok(())
    }
}
