//! Standalone single-stream CUDA driver. Only kernel arithmetic is shared.
use super::{BATCH, DT, Engine, Input, K, Output, PERIOD, RADIUS, Result};
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use staged_physics::math::{
    DISTANCE_CUDA, GEOMETRY_CUDA, REDUCE_CUDA,
    law::{Law, SampleValue},
};
use std::sync::Arc;

pub(super) struct Resident {
    n: i32,
    completed: u64,
    x: CudaSlice<f64>,
    v: CudaSlice<f64>,
    m: CudaSlice<f64>,
    clock: CudaSlice<f64>,
    work: CudaSlice<f64>,
    failed: CudaSlice<u32>,
    motion: CudaFunction,
    kinetic: CudaFunction,
    stream: Arc<CudaStream>,
}

fn grid(n: i32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(n).unwrap().div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Resident {
    pub(super) fn new(input: Input) -> Result<Self> {
        let n = input.x.len();
        let side = PERIOD.literal();
        let coefficient = Law::<f64>::constant(-K)
            .finish()
            .expect("finite stiffness")
            .cuda_source();
        let source = format!(
            "{GEOMETRY_CUDA}\n{DISTANCE_CUDA}\n{REDUCE_CUDA}\n{coefficient}\n#define DIM 2\n#define BIND_PERIODS const double periods[DIM] = {{{side},{side}}};\n{}",
            include_str!("../../../src/particles.cu")
        );
        let ctx = CudaContext::new(0)?;
        let (major, minor) = ctx.compute_capability()?;
        // SAFETY: All device allocations are private to a single stream.
        #[allow(unsafe_code)]
        unsafe {
            ctx.disable_event_tracking();
        }
        let module = ctx.load_module(compile_ptx_with_opts(
            source,
            CompileOptions {
                fmad: Some(false),
                prec_div: Some(true),
                ftz: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )?)?;
        let stream = ctx.new_stream()?;
        let driver = Self {
            n: i32::try_from(n)?,
            completed: 0,
            motion: module.load_function("motion")?,
            kinetic: module.load_function("kinetic")?,
            x: stream.clone_htod(input.x.as_flattened())?,
            v: stream.clone_htod(input.v.as_flattened())?,
            m: stream.clone_htod(&input.masses)?,
            clock: stream.alloc_zeros(1)?,
            work: stream.alloc_zeros(10 * n)?,
            failed: stream.alloc_zeros(1)?,
            stream,
        };
        driver.stream.synchronize()?;
        Ok(driver)
    }
}

impl Engine for Resident {
    fn provider(&self) -> &'static str {
        "native-cuda"
    }
    fn batch(&mut self) -> Result<()> {
        for _ in 0..BATCH {
            for stage in 0_i32..4 {
                // SAFETY: n is 64 or 512. Each vector has 2n entries, work holds
                // five such vectors, m has n entries and both scalars have one.
                #[allow(unsafe_code)]
                unsafe {
                    self.stream
                        .launch_builder(&self.motion)
                        .arg(&mut self.x)
                        .arg(&mut self.v)
                        .arg(&self.m)
                        .arg(&mut self.clock)
                        .arg(&mut self.work)
                        .arg(&self.n)
                        .arg(&stage)
                        .arg(&DT)
                        .arg(&RADIUS)
                        .arg(&mut self.failed)
                        .launch(grid(self.n))?;
                }
            }
        }
        let mut status = [0_u32];
        self.stream.memcpy_dtoh(&self.failed, &mut status)?;
        self.stream.synchronize()?;
        if status[0] != 0 {
            return Err("invalid particle step".into());
        }
        self.completed += BATCH;
        Ok(())
    }
    fn energy(&mut self) -> Result<f64> {
        let (mut count, mut input, mut output) = (self.n, -1_i32, 0_i32);
        loop {
            // SAFETY: First pass reads n velocities and masses. Later passes
            // alternate disjoint n-entry regions in the 10n-entry work area.
            #[allow(unsafe_code)]
            unsafe {
                self.stream
                    .launch_builder(&self.kinetic)
                    .arg(&self.v)
                    .arg(&self.m)
                    .arg(&mut self.work)
                    .arg(&count)
                    .arg(&input)
                    .arg(&output)
                    .launch(grid(count))?;
            }
            count = (count + 255) / 256;
            if count == 1 {
                break;
            }
            input = output;
            output = self.n - output;
        }
        let offset = usize::try_from(output)?;
        let mut sum = [0.0_f64];
        self.stream
            .memcpy_dtoh(&self.work.slice(offset..offset + 1), &mut sum)?;
        self.stream.synchronize()?;
        if !sum[0].is_finite() {
            return Err("nonfinite energy".into());
        }
        Ok(sum[0])
    }
    fn finish(self: Box<Self>) -> Result<Output> {
        let x = self.stream.clone_dtoh(&self.x)?;
        let v = self.stream.clone_dtoh(&self.v)?;
        let clock = self.stream.clone_dtoh(&self.clock)?;
        self.stream.synchronize()?;
        Ok(Output {
            x,
            v,
            time: clock[0],
            completed: self.completed,
        })
    }
}
