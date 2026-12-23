//! CUDA comparator. Only this private module launches foreign kernels.
#![allow(unsafe_code)]

use crate::{Engine, H, Result, State};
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
    pub(super) fn new(y: State, c: f64, period: usize) -> Result<Self> {
        let n = i32::try_from(y.q.len())?;
        assert!((3..=i32::MAX / 2).contains(&n) && y.q.len() == y.v.len());
        assert!(period == 1 || (period > 0 && period.is_multiple_of(2)));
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
            include_str!("spring.cu"),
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
            c,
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
        // SAFETY: four distinct n-element double buffers, then int and two doubles
        // match step's ABI. Its bounds guard and reflection cover all halo reads.
        unsafe {
            self.stream
                .launch_builder(&self.step)
                .arg(&self.q)
                .arg(&self.v)
                .arg(&mut self.next_q)
                .arg(&mut self.next_v)
                .arg(&self.n)
                .arg(&self.c)
                .arg(&H)
                .launch(config(self.n))?;
        }
        std::mem::swap(&mut self.q, &mut self.next_q);
        std::mem::swap(&mut self.v, &mut self.next_v);
        Ok(())
    }
}

impl Engine for Gpu {
    fn advance(&mut self) -> Result<()> {
        if let Some(graph) = &self.graph {
            graph.launch()?;
        } else {
            self.dispatch()?;
        }
        Ok(())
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

    fn finish(self: Box<Self>) -> Result<State> {
        let q = self.stream.clone_dtoh(&self.q)?;
        let v = self.stream.clone_dtoh(&self.v)?;
        self.stream.synchronize()?;
        Ok(State { q, v })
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
