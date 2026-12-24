//! Standalone single-stream CUDA driver. Only kernel arithmetic is shared.
use super::{DT, Input, K, Output, PERIOD, RADIUS, Result};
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
    pub(super) n: i32,
    pub(super) completed: u64,
    pub(super) links: Option<CudaSlice<i32>>,
    pub(super) x: CudaSlice<f64>,
    pub(super) v: CudaSlice<f64>,
    pub(super) m: CudaSlice<f64>,
    clock: CudaSlice<f64>,
    pub(super) work: CudaSlice<f64>,
    pub(super) failed: CudaSlice<u32>,
    motion: CudaFunction,
    kinetic: CudaFunction,
    pub(super) jump: Option<CudaFunction>,
    pub(super) stream: Arc<CudaStream>,
}

pub(super) fn grid(n: i32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(n).unwrap().div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Resident {
    pub(super) fn new(input: Input, network: Option<(f64, &[i32])>) -> Result<Self> {
        let n = input.x.len();
        let side = PERIOD.literal();
        let coefficient = Law::<f64>::constant(-K)
            .finish()
            .expect("finite stiffness")
            .cuda_source();
        let mut source = format!(
            "{GEOMETRY_CUDA}\n{DISTANCE_CUDA}\n{REDUCE_CUDA}\n{coefficient}\n#define DIM 2\n#define BIND_PERIODS const double periods[DIM] = {{{side},{side}}};\n{}",
            include_str!("../../../src/particles.cu")
        );
        if let Some((factor, rows)) = network {
            if rows.len() != n + 1 + 2 * (3 * n / 4) {
                return Err("invalid adjacency size".into());
            }
            source.insert_str(0, &format!("#define LINK_FACTOR {}\n", factor.literal()));
        }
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
            links: network
                .map(|(_, rows)| stream.clone_htod(rows))
                .transpose()?,
            motion: module.load_function("motion")?,
            kinetic: module.load_function("kinetic")?,
            jump: network.map(|_| module.load_function("jump")).transpose()?,
            x: stream.clone_htod(input.x.as_flattened())?,
            v: stream.clone_htod(input.v.as_flattened())?,
            m: stream.clone_htod(&input.masses)?,
            clock: stream.alloc_zeros(1)?,
            work: stream.alloc_zeros(10 * n)?,
            failed: stream.alloc_zeros(1)?,
            stream,
        };
        if driver.jump.is_some() != driver.links.is_some() {
            return Err("mismatched CUDA variant".into());
        }
        driver.stream.synchronize()?;
        Ok(driver)
    }
    pub(super) fn step(&mut self) -> Result<()> {
        for stage in 0_i32..4 {
            // SAFETY: n is 64 or 512. Each vector has 2n entries, work holds
            // five such vectors, m has n entries and both scalars have one.
            #[allow(unsafe_code)]
            unsafe {
                let mut launch = self.stream.launch_builder(&self.motion);
                launch
                    .arg(&mut self.x)
                    .arg(&mut self.v)
                    .arg(&self.m)
                    .arg(&mut self.clock)
                    .arg(&mut self.work)
                    .arg(&self.n)
                    .arg(&stage)
                    .arg(&DT)
                    .arg(&RADIUS)
                    .arg(&mut self.failed);
                // The linked variant has one extra argument. Rows store
                // n+1 validated offsets followed by partner indices.
                if let Some(links) = &self.links {
                    launch.arg(links);
                }
                launch.launch(grid(self.n))?;
            }
        }
        self.completed += 1;
        Ok(())
    }
    pub(super) fn check(&self) -> Result<()> {
        let mut status = [0_u32];
        self.stream.memcpy_dtoh(&self.failed, &mut status)?;
        self.stream.synchronize()?;
        if status[0] != 0 {
            return Err("invalid particle step".into());
        }
        Ok(())
    }
    pub(super) fn energy(&mut self) -> Result<f64> {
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
    pub(super) fn finish(self) -> Result<Output> {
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
