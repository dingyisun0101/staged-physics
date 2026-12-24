//! Independent resident CUDA orchestration plus the native CPU selector.
use super::{
    BATCH, Engine, Input, LINK, Output, Result,
    boundary::Boundary,
    resident::{Resident, grid},
};
use cudarc::driver::{CudaContext, PushKernelArg};
use std::time::Instant;

pub(super) struct Native {
    gpu: Resident,
    points: Vec<[f64; 2]>,
    links: Boundary,
    partners: Vec<Option<usize>>,
    packed: Vec<i32>,
}

impl Native {
    pub fn new(input: Input, diagnostic: bool) -> Result<Self> {
        let n = input.x.len();
        let links = Boundary::new(n, diagnostic)?;
        let packed = vec![i32::try_from(n + 1)?; n + 1 + 2 * (3 * n / 4)];
        let gpu = Resident::new(input, Some((-LINK, &packed)))?;
        Ok(Self {
            gpu,
            points: vec![[0.; 2]; n],
            links,
            partners: vec![None; n],
            packed,
        })
    }

    fn step(&mut self) -> Result<()> {
        let g = &mut self.gpu;
        g.step()?;
        g.stream.memcpy_dtoh(&g.x, self.points.as_flattened_mut())?;
        g.check()?;
        let Some(change) = self.links.resolve(&self.points)? else {
            return Ok(());
        };
        // Each particle has at most one neighbor in the persistent set.
        self.partners.fill(None);
        for row in change.active {
            let [a, b] = row.pair().endpoints();
            if self.partners[a].replace(b).is_some() || self.partners[b].replace(a).is_some() {
                return Err("capacity exceeded".into());
            }
        }
        let n = self.points.len();
        let mut index = n + 1;
        for (i, &partner) in self.partners.iter().enumerate() {
            self.packed[i] = i32::try_from(index)?;
            if let Some(j) = partner {
                self.packed[index] = i32::try_from(j)?;
                index += 1;
            }
        }
        self.packed[n] = i32::try_from(index)?;
        g.stream
            .memcpy_htod(&self.packed, g.links.as_mut().ok_or("missing adjacency")?)?;
        let impulse = change.momentum.as_flattened();
        if impulse.iter().all(|&x| x == 0.) {
            g.stream.synchronize()?;
            return Ok(());
        }
        g.stream
            .memcpy_htod(impulse, &mut g.work.slice_mut(..2 * n))?;
        // SAFETY: n validated masses, 2n velocities and impulses, one sticky
        // status word. The private stream orders motion, updates and readback.
        #[allow(unsafe_code)]
        unsafe {
            g.stream
                .launch_builder(g.jump.as_ref().ok_or("missing jump kernel")?)
                .arg(&mut g.v)
                .arg(&g.m)
                .arg(&g.work)
                .arg(&g.n)
                .arg(&mut g.failed)
                .launch(grid(g.n))?;
        }
        g.check()
    }
}

impl Engine for Native {
    fn provider(&self) -> &'static str {
        "native-hybrid"
    }
    fn observe(&mut self) -> Result<(f64, Vec<u64>)> {
        Ok((self.gpu.energy()?, self.links.ids.clone()))
    }
    fn batch(&mut self) -> Result<()> {
        for _ in 0..BATCH {
            self.step()?;
        }
        Ok(())
    }
    fn counts(&self) -> [usize; 6] {
        self.links.counts
    }
    fn finish(self: Box<Self>) -> Result<Output> {
        self.gpu.finish()
    }
}

/// Only after an excluded native mixed diagnostic. Median wall nanoseconds
/// for a vector download, vector upload and idle synchronization respectively.
pub(super) fn calibrate(n: usize) -> Result<[u128; 3]> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.new_stream()?;
    let mut host = vec![0_f64; 2 * n];
    let mut device = stream.clone_htod(&host)?;
    stream.synchronize()?;
    let mut times = [[0; 41]; 3];
    for i in 0..41 {
        let start = Instant::now();
        stream.memcpy_dtoh(&device, &mut host)?;
        stream.synchronize()?;
        let downloaded = Instant::now();
        stream.memcpy_htod(&host, &mut device)?;
        stream.synchronize()?;
        let uploaded = Instant::now();
        stream.synchronize()?;
        times[2][i] = uploaded.elapsed().as_nanos();
        times[0][i] = (downloaded - start).as_nanos();
        times[1][i] = (uploaded - downloaded).as_nanos();
    }
    Ok(times.map(|mut row| {
        row.sort_unstable();
        row[20]
    }))
}
