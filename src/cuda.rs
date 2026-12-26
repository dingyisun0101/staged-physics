//! Resident chain provider adapted from verification/w01/src/gpu.rs at 26231f6.
//! The plan owns compiled code. Each run owns its stream, graph and checked storage.
#![allow(unsafe_code)]

use crate::{
    BathStep, Error,
    compute::{DeviceBlock, DeviceSchedule},
    cuda_stage::{Chain, Local},
    math::random::CudaEvents,
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, LaunchConfig,
        PushKernelArg, sys,
    },
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::sync::Arc;

use std::cell::RefCell;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(super) fn provider(error: Box<dyn std::error::Error>) -> Error {
    Error::Provider(error.to_string())
}

/// Keep signed CUDA indices, halo offsets and the rounded grid in range.
pub(super) const MAX_LENGTH: usize = 1_073_741_823;
const PERIOD: u64 = 64;

/// Four full arrays, two partial-sum arrays and a sticky 32-bit error flag.
fn storage(n: usize) -> crate::Result<usize> {
    n.checked_mul(32)
        .and_then(|b| n.div_ceil(256).checked_mul(16)?.checked_add(b))
        .and_then(|b| b.checked_add(4))
        .ok_or(Error::SizeOverflow)
}
/// Each block writes one partial sum. The CUDA tree uses exactly 256 threads.
pub(super) fn config(n: i32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (u32::try_from(n).unwrap().div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

type Event = Option<(u64, u64)>;
type Create = Arc<dyn Fn(&[f64], &[f64], f64, Event, Event) -> crate::Result<Gpu> + Send + Sync>;

/// Offer a complete chain with an optional post-step momentum impulse.
pub(super) fn offer(
    schedule: &mut DeviceSchedule<'_>,
    chain: &Chain,
    jump: Option<&Local>,
) -> crate::Result<()> {
    let (x, v, c) = (chain.x.field(), chain.v.field(), chain.coupling.field());
    let n = x.shape()[0];
    if n > MAX_LENGTH {
        return Ok(());
    }
    let (mass, tether, dt) = chain.parameters;
    let thermal = chain.thermal.as_ref();
    let name = match (thermal.is_some(), jump.is_some()) {
        (true, true) => "cuda-baoab-impulse",
        (true, false) => "cuda-baoab",
        (false, true) => "cuda-rk4-impulse",
        (false, false) => "cuda-rk4",
    };
    let clocks = usize::from(thermal.is_some()) + usize::from(jump.is_some());
    let bytes = storage(n)?
        .checked_add(clocks * size_of::<u64>())
        .ok_or(Error::SizeOverflow)?;
    let mut fields = x.manifest().device::<Gpu>(name, n, bytes);
    let q = fields.state(x, [n], |g| g.read(&g.q))?;
    let u = fields.state(v, [n], |g| g.read(&g.v))?;
    let coupling = fields.input(c, [])?;
    fields.reduction(&chain.energy, (x, v, c), Gpu::reduce)?;
    let (bath, clock) = if let Some((events, rule)) = thermal {
        let clock = events.register(&mut fields, Gpu::clock)?;
        (
            Some(bath_source(events, *rule, include_str!("baoab.cu"))),
            Some(clock),
        )
    } else {
        (None, None)
    };
    let (post, impulse) = if let Some(j) = jump {
        let keys = j.events.register(&mut fields, Gpu::jump_clock)?;
        (Some(j.source.clone()), Some(keys))
    } else {
        (None, None)
    };
    schedule.offer(
        fields,
        move || compile(mass, tether, dt, bath.as_deref(), post.as_deref()).map_err(provider),
        move |create, data| {
            let event = match &clock {
                Some((seed, tick)) => Some((data.get(seed)?[0], data.get(tick)?[0])),
                None => None,
            };
            let post = match &impulse {
                Some((seed, tick)) => Some((data.get(seed)?[0], data.get(tick)?[0])),
                None => None,
            };
            create(
                data.get(&q)?,
                data.get(&u)?,
                data.get(&coupling)?[0],
                event,
                post,
            )
        },
    )
}

/// Both integrators use the same prepared coefficients and sampler.
pub(super) fn bath_source(events: &CudaEvents, bath: BathStep, kernel: &str) -> String {
    let (decay, scale) = bath.coefficients();
    format!(
        "{}\n{}\n__device__ __forceinline__ double bath(double u,double z) {{\n\
            const double mean = {decay:.17e} * u;\n\
            return {scale:.17e} == 0.0 ? mean : mean + {scale:.17e} * z;\n}}\n{kernel}",
        crate::math::random::INDEXED_CUDA,
        events.source()
    )
}

/// Compile trusted operation code with the same arithmetic on every chain path.
pub(super) fn load(source: String) -> Result<(Arc<CudaContext>, Arc<CudaModule>)> {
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
    Ok((ctx, module))
}

/// Compile once for the granted device. Only trusted, versioned kernels enter NVRTC.
fn compile(
    mass: f64,
    tether: f64,
    dt: f64,
    bath: Option<&str>,
    post: Option<&str>,
) -> Result<Create> {
    let mut source = format!(
        "#define MASS {mass:.17e}\n#define TETHER {tether:.17e}\n{}\n{}",
        include_str!("law.cu"),
        bath.unwrap_or(include_str!("rk4.cu"))
    );
    source.push('\n');
    source.push_str(crate::math::REDUCE_CUDA);
    source.push('\n');
    source.push_str(include_str!("sums.cu"));
    if let Some(law) = post {
        source.push('\n');
        if bath.is_none() {
            source.push_str(crate::math::random::INDEXED_CUDA);
        }
        source.push_str(law);
        source.push_str(include_str!("impulse.cu"));
    }
    let (ctx, module) = load(source)?;
    let impulse = if post.is_some() {
        Some((
            module.load_function("impulse")?,
            module.load_function("advance_jump")?,
        ))
    } else {
        None
    };
    let (step, kick) = if bath.is_some() {
        (
            module.load_function("baoa")?,
            Some(module.load_function("last_kick")?),
        )
    } else {
        (module.load_function("step")?, None)
    };
    let energy = module.load_function("energy")?;
    let total = module.load_function("total")?;
    Ok(Arc::new(move |q, v, c, event, post| {
        let create = || -> Result<Gpu> {
            let stream = ctx.new_stream()?;
            let n = i32::try_from(q.len())?;
            let blocks = q.len().div_ceil(256);
            let mut gpu = Gpu {
                graph: None,
                jump: match (&impulse, post) {
                    (Some((apply, increment)), Some((seed, tick))) => Some(Jump {
                        apply: apply.clone(),
                        increment: increment.clone(),
                        seed,
                        next: stream.clone_htod(&[tick])?,
                        remaining: u64::MAX - tick,
                    }),
                    (None, None) => None,
                    _ => return Err("incompatible impulse fields".into()),
                },
                bath: match (&kick, event) {
                    (Some(kick), Some((seed, tick))) => Some(Thermal {
                        kick: kick.clone(),
                        seed,
                        next: stream.clone_htod(&[tick])?,
                        remaining: u64::MAX - tick,
                    }),
                    (None, None) => None,
                    _ => return Err("incompatible event fields".into()),
                },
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
            Ok(gpu)
        };
        create().map_err(provider)
    }))
}

/// The graph captures the address of next. It reads a new coordinate
/// on every replay. Remaining capacity permits one overflow check per batch.
struct Thermal {
    kick: CudaFunction,
    seed: u64,
    next: CudaSlice<u64>,
    remaining: u64,
}

/// The impulse has its own sampler, coordinate and exhaustion bound.
struct Jump {
    apply: CudaFunction,
    increment: CudaFunction,
    seed: u64,
    next: CudaSlice<u64>,
    remaining: u64,
}

/// Drop the graph before its functions and buffers. All reads synchronize this stream.
struct Gpu {
    graph: Option<CudaGraph>,
    bath: Option<Thermal>,
    jump: Option<Jump>,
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
        if let Some(bath) = &mut self.bath {
            let half = 0.5 * self.dt;
            // SAFETY: baoa reads the two current arrays and a single u64
            // coordinate. Only last_kick writes the coordinate. Each kernel
            // checks i<n and owns its i-th output on this same stream.
            unsafe {
                self.stream
                    .launch_builder(&self.step)
                    .arg(&self.q)
                    .arg(&self.v)
                    .arg(&mut self.next_q)
                    .arg(&mut self.next_v)
                    .arg(&self.n)
                    .arg(&self.c)
                    .arg(&half)
                    .arg(&bath.seed)
                    .arg(&bath.next)
                    .arg(&mut self.failed)
                    .launch(config(self.n))?;
                self.stream
                    .launch_builder(&bath.kick)
                    .arg(&self.next_q)
                    .arg(&mut self.next_v)
                    .arg(&self.n)
                    .arg(&self.c)
                    .arg(&half)
                    .arg(&mut bath.next)
                    .arg(&mut self.failed)
                    .launch(config(self.n))?;
            }
        } else {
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
        }
        if let Some(jump) = &mut self.jump {
            // SAFETY: the first kernel owns one element of the n-element
            // velocity output per active lane. The subsequent one-thread
            // launch mutates the single u64 only after all reads complete.
            unsafe {
                self.stream
                    .launch_builder(&jump.apply)
                    .arg(&mut self.next_v)
                    .arg(&self.n)
                    .arg(&jump.seed)
                    .arg(&jump.next)
                    .arg(&mut self.failed)
                    .launch(config(self.n))?;
                self.stream
                    .launch_builder(&jump.increment)
                    .arg(&mut jump.next)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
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
            return Err("non-finite chain stage".into());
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

impl DeviceBlock for Gpu {
    fn advance(&mut self, count: u64) -> crate::Result<()> {
        if self.bath.as_ref().is_some_and(|b| count > b.remaining)
            || self.jump.as_ref().is_some_and(|j| count > j.remaining)
        {
            return Err(Error::StepOverflow);
        }
        self.execute(count).map_err(provider)?;
        if let Some(bath) = &mut self.bath {
            bath.remaining -= count;
        }
        if let Some(jump) = &mut self.jump {
            jump.remaining -= count;
        }
        Ok(())
    }
}
impl Gpu {
    fn clock(&self) -> crate::Result<u64> {
        let bath = self.bath.as_ref().ok_or(Error::IncompatibleProvider)?;
        self.read_clock(&bath.next, bath.remaining)
    }
    fn jump_clock(&self) -> crate::Result<u64> {
        let jump = self.jump.as_ref().ok_or(Error::IncompatibleProvider)?;
        self.read_clock(&jump.next, jump.remaining)
    }
    fn read_clock(&self, next: &CudaSlice<u64>, remaining: u64) -> crate::Result<u64> {
        let value = self
            .stream
            .clone_dtoh(next)
            .map_err(|e| Error::Provider(e.to_string()))?;
        self.stream
            .synchronize()
            .map_err(|e| Error::Provider(e.to_string()))?;
        if value[0] != u64::MAX - remaining {
            return Err(Error::Kernel("event coordinate mismatch"));
        }
        Ok(value[0])
    }
    fn reduce(&self) -> crate::Result<f64> {
        let value = self.energy().map_err(provider)?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::Kernel("non-finite site sum"))
        }
    }
    fn read(&self, input: &CudaSlice<f64>) -> crate::Result<Vec<f64>> {
        let read = || -> Result<Vec<f64>> {
            let values = self.stream.clone_dtoh(input)?;
            self.stream.synchronize()?;
            Ok(values)
        };
        read().map_err(provider)
    }
}
