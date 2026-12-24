//! Split-domain native comparison. The CPU and GPU advance concurrently.
use crate::{
    Case, Engine, PERIOD, Result, State,
    cpu::{Cpu, reduce},
    gpu::Gpu,
};

/// Local storage overlaps only for the two domains of dependence.
pub(super) struct Mixed {
    cpu: Cpu,
    gpu: Gpu,
    cut: usize,
    width: usize,
    c: f64,
    sums: Vec<f64>,
}

impl Mixed {
    pub(super) fn new(mut y: State, case: Case) -> Result<Self> {
        let n = y.q.len();
        let cut = case.cut(n);
        let width = if case.chain { 2 * PERIOD } else { 0 };
        if cut < width || n - cut < width {
            return Err("mixed partition too short".into());
        }
        let right = State {
            q: y.q[cut - width..].to_vec(),
            v: y.v[cut - width..].to_vec(),
        };
        y.q.truncate(cut + width);
        y.v.truncate(cut + width);
        Ok(Self {
            cpu: Cpu::new(y, case, true)?,
            gpu: Gpu::new(right, case, cut - width)?,
            cut,
            width,
            c: 1.,
            sums: vec![0.0; n.div_ceil(256)],
        })
    }
}

impl Engine for Mixed {
    fn advance(&mut self) -> Result<()> {
        // The graph launch is asynchronous. Wait only when exchanging the halos.
        self.gpu.launch()?;
        self.cpu.advance()?;
        self.gpu.check()?;
        if self.width == 0 {
            return Ok(());
        }
        self.gpu
            .exchange(&mut self.cpu.current, self.cut, self.width)
    }

    fn energy(&mut self) -> Result<f64> {
        let (prefix, suffix) = self.sums.split_at_mut(self.cut / 256);
        self.gpu.partials(self.width, suffix)?;
        let y = &self.cpu.current;
        for (block, sum) in prefix.iter_mut().enumerate() {
            let mut terms = [0.0; 256];
            for (j, term) in terms.iter_mut().enumerate() {
                let i = block * 256 + j;
                let (x, v) = (y.q[i], y.v[i]);
                let dx = y.q[i + 1] - x;
                *term = 0.5 * ((v * v + x * x) + self.c * (dx * dx));
            }
            *sum = reduce(terms);
        }
        let mut n = self.sums.len();
        while n > 1 {
            for block in 0..n.div_ceil(256) {
                let chunk = &self.sums[block * 256..(block * 256 + 256).min(n)];
                let mut values = [0.0; 256];
                values[..chunk.len()].copy_from_slice(chunk);
                self.sums[block] = reduce(values);
            }
            n = n.div_ceil(256);
        }
        Ok(self.sums[0])
    }

    fn finish(self: Box<Self>) -> Result<(State, [u64; 2])> {
        let (mut prefix, clocks) = Box::new(self.cpu).finish()?;
        let (suffix, other) = Box::new(self.gpu).finish()?;
        assert_eq!(clocks, other);
        prefix.q.truncate(self.cut);
        prefix.v.truncate(self.cut);
        prefix.q.extend_from_slice(&suffix.q[self.width..]);
        prefix.v.extend_from_slice(&suffix.v[self.width..]);
        Ok((prefix, clocks))
    }
}
