//! Resident paired provider adapted from verification/w01/src/gpu.rs at 26231f6.
//! The plan owns compiled code. Each run owns its stream, graph and checked storage.
#![allow(unsafe_code)]

use crate::{
    Error,
    compute::{DevicePair, PairFactory, PairField},
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
        sys,
    },
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::sync::Arc;

use std::cell::RefCell;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn provider(error: Box<dyn std::error::Error>) -> Error {
    Error::Provider(error.to_string())
}

/// Keep signed CUDA indices, halo offsets and the rounded grid in range.
pub(super) const MAX_LENGTH: usize = 1_073_741_823;
const PERIOD: u64 = 64;

/// Four full arrays, two partial-sum arrays and a sticky 32-bit error flag.
pub(super) fn storage(n: usize) -> crate::Result<usize> {
    n.checked_mul(32)
        .and_then(|b| n.div_ceil(256).checked_mul(16)?.checked_add(b))
        .and_then(|b| b.checked_add(4))
        .ok_or(Error::SizeOverflow)
}
/// Each block writes one partial sum. The CUDA tree uses exactly 256 threads.
fn config(n: i32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(n).unwrap().div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Compile once for the granted device. Only trusted, versioned kernels enter NVRTC.
pub(super) fn prepare(mass: f64, tether: f64, dt: f64) -> crate::Result<PairFactory<f64>> {
    compile(mass, tether, dt).map_err(provider)
}

fn compile(mass: f64, tether: f64, dt: f64) -> Result<PairFactory<f64>> {
    // SAFETY: probe the same installed driver and NVRTC libraries cudarc will load.
    if !unsafe { sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present() } {
        return Err("CUDA driver or NVRTC unavailable".into());
    }
    let ctx = CudaContext::new(0)?;
    let (major, minor) = ctx.compute_capability()?;

    // SAFETY: Each run uses one private stream for all its buffers. The only
    // shared objects are immutable functions. No pointers cross streams.
    unsafe {
        ctx.disable_event_tracking();
    }
    let source = format!(
        "#define MASS {mass:.17e}\n#define TETHER {tether:.17e}\n{}\n{}",
        include_str!("law.cu"),
        crate::math::RK4_CUDA
    );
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
    let step = module.load_function("step")?;
    let energy = module.load_function("energy")?;
    let total = module.load_function("total")?;
    Ok(Arc::new(move |q, v, c| {
        let create = || -> Result<Box<dyn DevicePair<f64>>> {
            let stream = ctx.new_stream()?;
            let n = i32::try_from(q.len())?;
            let blocks = q.len().div_ceil(256);
            let mut gpu = Gpu {
                graph: None,
                step: step.clone(),
                energy: energy.clone(),
                total: total.clone(),
                q: stream.clone_htod(q)?,
                v: stream.clone_htod(v)?,
                next_q: stream.alloc_zeros(q.len())?,
                next_v: stream.alloc_zeros(q.len())?,
                failed: stream.alloc_zeros(1)?,
                partials: RefCell::new((stream.alloc_zeros(blocks)?, stream.alloc_zeros(blocks)?)),
                n,
                c,
                dt,
                stream,
                odd: false,
            };
            gpu.stream.synchronize()?;
            {
                gpu.stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                // Even length restores the entry buffer orientation for every replay.
                for _ in 0..PERIOD {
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
            Ok(Box::new(gpu))
        };
        create().map_err(provider)
    }))
}

/// Drop the graph before its functions and buffers. All reads synchronize this stream.
struct Gpu {
    graph: Option<CudaGraph>,
    step: CudaFunction,
    energy: CudaFunction,
    total: CudaFunction,
    stream: Arc<CudaStream>,
    q: CudaSlice<f64>,
    v: CudaSlice<f64>,
    next_q: CudaSlice<f64>,
    next_v: CudaSlice<f64>,
    failed: CudaSlice<u32>,
    partials: RefCell<(CudaSlice<f64>, CudaSlice<f64>)>,
    n: i32,
    c: f64,
    dt: f64,
    odd: bool,
}

impl Gpu {
    fn dispatch(&mut self) -> Result<()> {
        // SAFETY: four distinct n-element double buffers, then int, two doubles and a single u32
        // match step's ABI. Each 256-thread block owns 254 output elements. Its
        // end lanes only supply stage neighbors. All input indices are clamped.
        unsafe {
            self.stream
                .launch_builder(&self.step)
                .arg(&self.q)
                .arg(&self.v)
                .arg(&mut self.next_q)
                .arg(&mut self.next_v)
                .arg(&self.n)
                .arg(&self.c)
                .arg(&self.dt)
                .arg(&mut self.failed)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(self.n)?.div_ceil(254), 1, 1),
                    ..config(self.n)
                })?;
        }
        self.odd = !self.odd;
        std::mem::swap(&mut self.q, &mut self.next_q);
        std::mem::swap(&mut self.v, &mut self.next_v);
        Ok(())
    }

    fn execute(&mut self, mut count: u64) -> Result<()> {
        // A captured graph always starts at the original orientation.
        if self.odd && count > 0 {
            self.dispatch()?;
            count -= 1;
        }
        while count >= PERIOD {
            self.graph.as_ref().ok_or("missing graph")?.launch()?;
            count -= PERIOD;
        }
        for _ in 0..count {
            self.dispatch()?;
        }
        let mut failed = [0u32];
        self.stream.memcpy_dtoh(&self.failed, &mut failed)?;
        self.stream.synchronize()?;
        if failed[0] != 0 {
            return Err("non-finite RK4 output".into());
        }
        Ok(())
    }

    fn energy(&self) -> Result<f64> {
        let mut partials = self.partials.borrow_mut();
        let (sums, scratch) = &mut *partials;
        // SAFETY: the two n-element inputs and the disjoint output of ceil(n/256)
        // doubles use the energy ABI. Partial-block lanes contribute zero.
        unsafe {
            self.stream
                .launch_builder(&self.energy)
                .arg(&self.q)
                .arg(&self.v)
                .arg(&mut *sums)
                .arg(&self.n)
                .arg(&self.c)
                .launch(config(self.n))?;
        }
        let mut len = i32::try_from(sums.len())?;
        while len > 1 {
            // SAFETY: input and output have first-pass capacity, len only decreases.
            // The output count is the number of blocks from the same launch config.
            unsafe {
                self.stream
                    .launch_builder(&self.total)
                    .arg(&*sums)
                    .arg(&mut *scratch)
                    .arg(&len)
                    .launch(config(len))?;
            }
            std::mem::swap(sums, scratch);
            len = (len + 255) / 256;
        }
        let mut scalar = [0.0];
        self.stream.memcpy_dtoh(&sums.slice(..1), &mut scalar)?;
        self.stream.synchronize()?;
        Ok(scalar[0])
    }
}

impl DevicePair<f64> for Gpu {
    fn advance(&mut self, count: u64) -> crate::Result<()> {
        self.execute(count).map_err(provider)
    }
    fn reduce(&self) -> crate::Result<f64> {
        let value = self.energy().map_err(provider)?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::Kernel("non-finite site sum"))
        }
    }
    fn read(&self, field: PairField) -> crate::Result<Vec<f64>> {
        let read = || -> Result<Vec<f64>> {
            let input = match field {
                PairField::First => &self.q,
                PairField::Second => &self.v,
            };
            let values = self.stream.clone_dtoh(input)?;
            self.stream.synchronize()?;
            Ok(values)
        };
        read().map_err(provider)
    }
}
