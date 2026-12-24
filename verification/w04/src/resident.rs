//! Standalone single-stream CUDA driver. Only kernel arithmetic is shared.
use super::{DT, Input, K, Output, PERIOD, RADIUS, Result};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
        sys,
    },
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use staged_physics::math::{
    DISTANCE_CUDA, GEOMETRY_CUDA, REDUCE_CUDA,
    law::{Law, SampleValue},
};
use std::sync::Arc;

/// Each graph belongs to one run. Drop the graphs before freeing any
/// captured address or unloading the module that supplies its functions.
pub(super) struct Resident {
    advance: CudaGraph,
    reduction: CudaGraph,
    pub(super) jump: Option<CudaGraph>,
    energy_offset: usize,
    completed: u64,
    pub(super) device: Device,
}

/// These addresses are fixed after construction. Only the host selector
/// needs access to the position download and the two upload destinations.
pub(super) struct Device {
    n: i32,
    pub(super) links: Option<CudaSlice<i32>>,
    pub(super) x: CudaSlice<f64>,
    v: CudaSlice<f64>,
    m: CudaSlice<f64>,
    clock: CudaSlice<f64>,
    pub(super) work: CudaSlice<f64>,
    failed: CudaSlice<u32>,
    motion: CudaFunction,
    kinetic: CudaFunction,
    jump: Option<CudaFunction>,
    pub(super) stream: Arc<CudaStream>,
}

/// Keep native setup independent of staged dispatch. End capture even
/// when recording fails. The caller synchronizes after all uploads.
fn record<T>(stream: &Arc<CudaStream>, body: impl FnOnce() -> Result<T>) -> Result<(CudaGraph, T)> {
    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let value = body();
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags_enum(0));
    let value = value?;
    let graph = graph?.ok_or("empty native graph")?;
    graph.upload()?;
    Ok((graph, value))
}

fn grid(n: i32) -> LaunchConfig {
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
        let mut device = Device {
            n: i32::try_from(n)?,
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
            stream: stream.clone(),
        };
        stream.synchronize()?;
        let (advance, ()) = record(&stream, || device.motion_passes())?;
        let (reduction, energy_offset) = record(&stream, || device.energy_passes())?;
        let jump = if device.links.is_some() {
            Some(record(&stream, || device.apply_impulse())?.0)
        } else {
            None
        };
        stream.synchronize()?;
        let driver = Self {
            advance,
            reduction,
            jump,
            energy_offset,
            completed: 0,
            device,
        };
        if driver.jump.is_some() != driver.device.links.is_some() {
            return Err("mismatched CUDA variant".into());
        }
        Ok(driver)
    }

    /// The last pass updates both fields in place and advances the clock.
    pub(super) fn step(&mut self) -> Result<()> {
        self.advance.launch()?;
        self.completed += 1;
        Ok(())
    }

    pub(super) fn check(&self) -> Result<()> {
        self.device.check()
    }

    pub(super) fn energy(&mut self) -> Result<f64> {
        self.reduction.launch()?;
        let offset = self.energy_offset;
        let mut sum = [0.0_f64];
        self.device
            .stream
            .memcpy_dtoh(&self.device.work.slice(offset..offset + 1), &mut sum)?;
        self.device.stream.synchronize()?;
        if !sum[0].is_finite() {
            return Err("nonfinite energy".into());
        }
        Ok(sum[0])
    }

    pub(super) fn finish(self) -> Result<Output> {
        let d = &self.device;
        let x = d.stream.clone_dtoh(&d.x)?;
        let v = d.stream.clone_dtoh(&d.v)?;
        let clock = d.stream.clone_dtoh(&d.clock)?;
        d.stream.synchronize()?;
        Ok(Output {
            x,
            v,
            time: clock[0],
            completed: self.completed,
        })
    }
}

impl Device {
    fn motion_passes(&mut self) -> Result<()> {
        for stage in 0_i32..4 {
            // SAFETY: n is a checked multiple of four in 48..=544. Each vector has 2n entries, work holds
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
        Ok(())
    }

    fn check(&self) -> Result<()> {
        let mut status = [0_u32];
        self.stream.memcpy_dtoh(&self.failed, &mut status)?;
        self.stream.synchronize()?;
        if status[0] != 0 {
            return Err("invalid particle step".into());
        }
        Ok(())
    }

    /// Only graph launches are captured. Each observation still downloads
    /// its own synchronized scalar from the last reduction pass.
    fn energy_passes(&mut self) -> Result<usize> {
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
        Ok(usize::try_from(output)?)
    }

    fn apply_impulse(&mut self) -> Result<()> {
        // SAFETY: The mixed driver copies 2n impulse entries into the first
        // scratch vector before replay. All inputs share this private stream.
        #[allow(unsafe_code)]
        unsafe {
            self.stream
                .launch_builder(self.jump.as_ref().ok_or("missing jump kernel")?)
                .arg(&mut self.v)
                .arg(&self.m)
                .arg(&self.work)
                .arg(&self.n)
                .arg(&mut self.failed)
                .launch(grid(self.n))?;
        }
        Ok(())
    }
}
