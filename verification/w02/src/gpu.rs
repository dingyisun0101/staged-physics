//! CUDA comparator. Only this private module launches foreign kernels.
#![allow(unsafe_code)]

use crate::{Case, Engine, H, HEAT, JUMP, PERIOD, Result, SEED, State, native::*};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
        sys,
    },
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::sync::Arc;

/// Each block writes one partial sum. The CUDA tree uses exactly 256 threads.
fn config(n: i32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(n).unwrap().div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Drop any captured graph before its functions and resident buffers.
pub(super) struct Gpu {
    graph: Option<CudaGraph>,
    step: CudaFunction,
    kick: CudaFunction,
    case: Case,
    base: u64,
    tick: CudaSlice<u64>,
    elapsed: u64,
    failed: CudaSlice<u32>,
    strip: CudaSlice<f64>,
    overlap: Vec<f64>,
    energy: CudaFunction,
    total: CudaFunction,
    stream: Arc<CudaStream>,
    q: CudaSlice<f64>,
    v: CudaSlice<f64>,
    next_q: CudaSlice<f64>,
    next_v: CudaSlice<f64>,
    sums: CudaSlice<f64>,
    scratch: CudaSlice<f64>,
    n: i32,
    c: f64,
}

impl Gpu {
    pub(super) fn new(y: State, case: Case, base: usize) -> Result<Self> {
        let n = i32::try_from(y.q.len())?;
        assert!((3..=i32::MAX / 2).contains(&n) && y.q.len() == y.v.len());
        let period = if case.chain { PERIOD } else { 1 };
        let halo = if base > 0 && case.heat && case.chain {
            4 * PERIOD * PERIOD
        } else {
            0
        };
        let (a, b) = coefficients();
        let source = format!(
            "#define CHAIN {}\n#define HEAT {}\n#define JUMP {}\n#define REAL {}\n#define PERIOD {PERIOD}\n#define THERMAL {HEAT}ULL\n#define IMPULSE {JUMP}ULL\n#define DECAY {a:.17e}\n#define SCALE {b:.17e}\n{}",
            u8::from(case.chain),
            u8::from(case.heat),
            u8::from(case.jump),
            u8::from(case.real),
            include_str!("spring.cu")
        );
        let ctx = CudaContext::new(0)?;
        let (major, minor) = ctx.compute_capability()?;
        eprintln!("CUDA device 0: {} sm_{major}{minor}", ctx.name()?);
        // SAFETY: This process uses a single private stream for allocation, use and
        // copies. No device pointer escapes it. Synchronize before readback and drop.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                fmad: Some(false),
                prec_div: Some(true),
                ftz: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx)?;
        let blocks = y.q.len().div_ceil(256);
        let mut gpu = Self {
            graph: None,
            kick: module.load_function("kick")?,
            case,
            base: u64::try_from(base)?,
            elapsed: 0,
            tick: stream.alloc_zeros(y.v.len())?,
            failed: stream.alloc_zeros(1)?,
            strip: stream.alloc_zeros(halo.max(1))?,
            overlap: vec![0.; halo],
            step: module.load_function("step")?,
            energy: module.load_function("energy")?,
            total: module.load_function("total")?,
            q: stream.clone_htod(&y.q)?,
            v: stream.clone_htod(&y.v)?,
            next_q: stream.alloc_zeros(y.q.len())?,
            next_v: stream.alloc_zeros(y.v.len())?,
            sums: stream.alloc_zeros(blocks)?,
            scratch: stream.alloc_zeros(blocks)?,
            stream,
            n,
            c: 1.,
        };
        gpu.stream.synchronize()?;
        if period > 1 {
            gpu.stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            // Even length restores the entry buffer orientation for every replay.
            for _ in 0..period {
                gpu.dispatch()?;
            }
            let graph = gpu
                .stream
                .end_capture(sys::CUgraphInstantiate_flags_enum(0))?
                .ok_or("empty CUDA graph")?;
            graph.upload()?;
            gpu.stream.synchronize()?;
            gpu.graph = Some(graph);
        }
        Ok(gpu)
    }

    fn dispatch(&mut self) -> Result<()> {
        // SAFETY: step and kick have the signatures in spring.cu. All state
        // and tick arrays cover n elements, failed is a single u32. Only the
        // mixed BAOAB specialization reads the 4*PERIOD by PERIOD strip.
        unsafe {
            self.stream
                .launch_builder(&self.step)
                .arg(&self.q)
                .arg(&mut self.v)
                .arg(&mut self.next_q)
                .arg(&mut self.next_v)
                .arg(&self.n)
                .arg(&self.c)
                .arg(&H)
                .arg(&SEED)
                .arg(&self.base)
                .arg(&mut self.tick)
                .arg(&self.strip)
                .arg(&mut self.failed)
                .launch(config(self.n))?;
            if self.case.chain && self.case.heat {
                self.stream
                    .launch_builder(&self.kick)
                    .arg(&self.next_q)
                    .arg(&mut self.next_v)
                    .arg(&self.n)
                    .arg(&self.c)
                    .arg(&H)
                    .arg(&SEED)
                    .arg(&self.base)
                    .arg(&mut self.tick)
                    .arg(&mut self.failed)
                    .launch(config(self.n))?;
            }
        }
        if self.case.chain {
            std::mem::swap(&mut self.q, &mut self.next_q);
            std::mem::swap(&mut self.v, &mut self.next_v);
        }
        Ok(())
    }
    pub(super) fn launch(&mut self) -> Result<()> {
        // One provider must supply all shared draws to make redundant halo work identical.
        if !self.overlap.is_empty() {
            for (k, row) in self.overlap.chunks_mut(4 * PERIOD).enumerate() {
                let root = prefix(11 + self.elapsed + u64::try_from(k)?, HEAT);
                let base = usize::try_from(self.base)?;
                for (i, x) in row.iter_mut().enumerate() {
                    *x = normal(root, base + i);
                }
            }
            self.stream.memcpy_htod(&self.overlap, &mut self.strip)?;
        }
        if let Some(graph) = &self.graph {
            graph.launch()?;
        } else {
            self.dispatch()?;
        }
        self.elapsed += u64::try_from(PERIOD)?;
        Ok(())
    }
    pub(super) fn check(&self) -> Result<()> {
        let mut flag = [0];
        self.stream.memcpy_dtoh(&self.failed, &mut flag)?;
        self.stream.synchronize()?;
        if flag[0] != 0 {
            return Err("nonfinite CUDA result".into());
        }
        Ok(())
    }
}
impl Engine for Gpu {
    fn advance(&mut self) -> Result<()> {
        self.launch()?;
        self.check()
    }
    fn energy(&mut self) -> Result<f64> {
        // SAFETY: the two n-element inputs and the disjoint output of ceil(n/256)
        // doubles use the energy ABI. Partial-block lanes contribute zero.
        unsafe {
            self.stream
                .launch_builder(&self.energy)
                .arg(&self.q)
                .arg(&self.v)
                .arg(&mut self.sums)
                .arg(&self.n)
                .arg(&self.c)
                .launch(config(self.n))?;
        }
        let mut len = i32::try_from(self.sums.len())?;
        while len > 1 {
            // SAFETY: input and output have first-pass capacity, len only decreases.
            // The output count is the number of blocks from the same launch config.
            unsafe {
                self.stream
                    .launch_builder(&self.total)
                    .arg(&self.sums)
                    .arg(&mut self.scratch)
                    .arg(&len)
                    .launch(config(len))?;
            }
            std::mem::swap(&mut self.sums, &mut self.scratch);
            len = (len + 255) / 256;
        }
        let mut scalar = [0.0];
        self.stream
            .memcpy_dtoh(&self.sums.slice(..1), &mut scalar)?;
        self.stream.synchronize()?;
        Ok(scalar[0])
    }

    fn finish(self: Box<Self>) -> Result<(State, [u64; 2])> {
        let mut clock = [0];
        self.stream.memcpy_dtoh(&self.tick.slice(..1), &mut clock)?;
        let q = if self.case.chain {
            self.stream.clone_dtoh(&self.q)?
        } else {
            vec![]
        };
        let v = self.stream.clone_dtoh(&self.v)?;
        self.stream.synchronize()?;
        assert_eq!(clock[0], self.elapsed);
        Ok((State { q, v }, self.case.clocks(clock[0])))
    }
}

impl Gpu {
    /// Exchange only the region that can reach the opposite partition before observation.
    pub(super) fn exchange(&mut self, prefix: &mut State, cut: usize, width: usize) -> Result<()> {
        for (field, remote) in [(&mut prefix.q, &mut self.q), (&mut prefix.v, &mut self.v)] {
            self.stream
                .memcpy_htod(&field[cut - width..cut], &mut remote.slice_mut(..width))?;
            self.stream
                .memcpy_dtoh(&remote.slice(width..2 * width), &mut field[cut..])?;
        }
        self.stream.synchronize()?;
        Ok(())
    }

    /// Produce first-level partial sums for the owned suffix, skipping the halo.
    pub(super) fn partials(&mut self, width: usize, out: &mut [f64]) -> Result<()> {
        let n = self.n - i32::try_from(width)?;
        let blocks = usize::try_from(n)?.div_ceil(256);
        assert_eq!(blocks, out.len());
        // SAFETY: views span the remaining n doubles, and sums has capacity for
        // all blocks of the larger allocation. This uses the same energy ABI.
        unsafe {
            self.stream
                .launch_builder(&self.energy)
                .arg(&self.q.slice(width..))
                .arg(&self.v.slice(width..))
                .arg(&mut self.sums)
                .arg(&n)
                .arg(&self.c)
                .launch(config(n))?;
        }
        self.stream.memcpy_dtoh(&self.sums.slice(..blocks), out)?;
        self.stream.synchronize()?;
        Ok(())
    }
}
