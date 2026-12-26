//! One resident, direct-search radial RK4 transition. The prepared stage
//! binds immutable field identities and compiles the typed coefficient.
//! Each run captures the fixed kernel schedules on its own stream and buffers.

use crate::{
    Convention, Error, ParticleFields, RadialInteraction, Result, SimulationTime, TimeStep,
    compute::{DeviceBlock, DeviceSchedule, DeviceStage, Reader, ReductionKey},
    cuda,
    math::{
        DISTANCE_CUDA, GEOMETRY_CUDA, REDUCE_CUDA,
        law::{SampleValue, Term},
    },
};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DriverError, PushKernelArg, sys,
};
use std::{cell::RefCell, sync::Arc};

pub(super) struct Stage<const D: usize, N> {
    x: Reader<f64>,
    v: Reader<f64>,
    m: Reader<f64>,
    clock: Reader<f64>,
    energy: ReductionKey<f64>,
    law: RadialInteraction<D, N>,
    dt: f64,
}

impl<const D: usize, N: Term<f64, Value = f64>> Stage<D, N> {
    pub(super) fn new<M: Convention>(
        particles: &ParticleFields<'_, M, D>,
        time: &SimulationTime<M>,
        law: RadialInteraction<D, N>,
        step: TimeStep,
    ) -> Self {
        Self {
            x: particles.x.field().reader(),
            v: particles.v.field().reader(),
            m: particles.m.field().reader(),
            clock: time.field().reader(),
            energy: particles.m.kinetic.clone(),
            law,
            dt: step.0,
        }
    }
}

fn source<const D: usize, N: Term<f64, Value = f64>>(law: RadialInteraction<D, N>) -> String {
    let periods = match law.space.periods() {
        None => "const double* periods = nullptr;".to_owned(),
        Some(sides) => {
            let values = sides.map(|side| side.literal()).join(",");
            format!("const double periods[DIM] = {{{values}}};")
        }
    };
    let coefficient = law.coefficient.cuda_source();
    format!(
        "{GEOMETRY_CUDA}\n{DISTANCE_CUDA}\n{REDUCE_CUDA}\n{coefficient}\n#define DIM {D}\n#define BIND_PERIODS {periods}\n{}",
        include_str!("particles.cu")
    )
}

fn failure(e: DriverError) -> Error {
    Error::Provider(e.to_string())
}

impl<const D: usize, N: Term<f64, Value = f64>> DeviceStage for Stage<D, N> {
    fn compose(stages: &[&Self], schedule: &mut DeviceSchedule<'_>) -> Result<()> {
        let [stage] = stages else { return Ok(()) };
        let x = stage.x.field();
        let v = stage.v.field();
        let m = stage.m.field();
        let n = m.shape()[0];
        let cells = n.checked_mul(D).ok_or(Error::SizeOverflow)?;
        // The five-table slab uses signed indices. Bound the two private
        // vectors and the optional period literals to 32 components each.
        if n == 0 || D > 32 || cells > cuda::MAX_LENGTH / 5 {
            return Ok(());
        }
        let bytes = (7 * cells + n + 1)
            .checked_mul(size_of::<f64>())
            .and_then(|b| b.checked_add(size_of::<u32>()))
            .ok_or(Error::SizeOverflow)?;
        // Direct traversal considers all partner slots, including the
        // diagonal check. Project the whole step per slot on either path.
        let Some(items) = n.checked_mul(n) else {
            return Ok(());
        };
        let mut fields = x
            .manifest()
            .device::<Motion>("cuda-particle-rk4", items, bytes);
        let q = fields.state(x, [n, D], Motion::positions)?;
        let u = fields.state(v, [n, D], Motion::velocities)?;
        let masses = fields.input(m, [n])?;
        let t = fields.state(stage.clock.field(), [], Motion::clock)?;
        fields.reduction(&stage.energy, (v, m), Motion::energy)?;
        let (law, h) = (stage.law, stage.dt);
        schedule.offer(
            fields,
            move || Code::compile(law, None),
            move |code, data| {
                code.bind(
                    [
                        data.get(&q)?,
                        data.get(&u)?,
                        data.get(&masses)?,
                        data.get(&t)?,
                    ],
                    h,
                    law.radius,
                    None,
                )
            },
        )
    }
}

/// One compiled motion variant. A network kernel has one additional
/// argument and an associated boundary kernel. Bind them together.
#[derive(Clone)]
pub(super) struct Code {
    context: Arc<CudaContext>,
    advance: CudaFunction,
    kinetic: CudaFunction,
    jump: Option<CudaFunction>,
}

impl Code {
    pub(super) fn compile<const D: usize, N: Term<f64, Value = f64>>(
        law: RadialInteraction<D, N>,
        spring: Option<crate::LinearSpring>,
    ) -> Result<Self> {
        let mut src = source(law);
        if let Some(k) = spring {
            src.insert_str(0, &format!("#define LINK_FACTOR {}\n", (-k.0).literal()));
        }
        let (context, module) = cuda::load(src).map_err(cuda::provider)?;
        Ok(Self {
            context,
            advance: module.load_function("motion").map_err(failure)?,
            kinetic: module.load_function("kinetic").map_err(failure)?,
            jump: spring
                .map(|_| module.load_function("jump"))
                .transpose()
                .map_err(failure)?,
        })
    }

    /// Bind a fresh stream and capture against its fixed addresses after
    /// the initial uploads finish. Restore rebuilds every graph here too.
    pub(super) fn bind(
        &self,
        [x, v, m, t]: [&[f64]; 4],
        h: f64,
        radius: f64,
        links: Option<&[i32]>,
    ) -> Result<Motion> {
        if links.is_some() != self.jump.is_some() {
            return Err(Error::IncompatibleProvider);
        }
        let stream = self.context.new_stream().map_err(failure)?;
        let mut bound = Bound {
            n: i32::try_from(m.len()).map_err(|_| Error::SizeOverflow)?,
            h,
            radius,
            x: stream.clone_htod(x).map_err(failure)?,
            v: stream.clone_htod(v).map_err(failure)?,
            m: stream.clone_htod(m).map_err(failure)?,
            clock: stream.clone_htod(t).map_err(failure)?,
            work: RefCell::new(stream.alloc_zeros(5 * x.len()).map_err(failure)?),
            failed: stream.alloc_zeros(1).map_err(failure)?,
            code: self.clone(),
            links: links
                .map(|rows| stream.clone_htod(rows))
                .transpose()
                .map_err(failure)?,
            stream: stream.clone(),
        };
        stream.synchronize().map_err(failure)?;
        let (step, ()) = capture(&stream, || bound.record_step())?;
        let (kinetic, energy_index) = capture(&stream, || bound.record_kinetic())?;
        let jump = self
            .jump
            .as_ref()
            .map(|function| {
                capture(&stream, || bound.record_jump(function)).map(|(graph, ())| graph)
            })
            .transpose()?;
        stream.synchronize().map_err(failure)?;
        Ok(Motion {
            step,
            kinetic,
            jump,
            energy_index,
            bound,
        })
    }
}

/// Record only launches with stable arguments. Always terminate capture on
/// a returned error so that cleanup can use the stream again. Upload during
/// instantiation and synchronize once after all graphs have been uploaded.
fn capture<T>(
    stream: &Arc<CudaStream>,
    record: impl FnOnce() -> Result<T>,
) -> Result<(CudaGraph, T)> {
    stream
        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .map_err(failure)?;
    let result = record();
    let graph = stream.end_capture(sys::CUgraphInstantiate_flags_enum(0));
    let value = result?;
    let graph = graph.map_err(failure)?.ok_or(Error::IncompatibleProvider)?;
    graph.upload().map_err(failure)?;
    Ok((graph, value))
}

/// Graphs must drop before their functions and private device storage.
/// The mixed provider decides whether to launch the jump after each solve.
pub(super) struct Motion {
    step: CudaGraph,
    kinetic: CudaGraph,
    jump: Option<CudaGraph>,
    energy_index: usize,
    bound: Bound,
}

/// All pointers captured by the graphs remain valid for the whole run.
/// State, adjacency and momentum change in place, on this stream alone.
struct Bound {
    links: Option<CudaSlice<i32>>,
    code: Code,
    n: i32,
    h: f64,
    radius: f64,
    x: CudaSlice<f64>,
    v: CudaSlice<f64>,
    m: CudaSlice<f64>,
    clock: CudaSlice<f64>,
    work: RefCell<CudaSlice<f64>>,
    failed: CudaSlice<u32>,
    stream: Arc<CudaStream>,
}

impl Bound {
    /// Record one complete RK4 step. The final stage writes back to x and v,
    /// so every replay starts with the same buffer orientation.
    fn record_step(&mut self) -> Result<()> {
        for stage in 0_i32..4 {
            // SAFETY: The shape-checked motion buffers each have n*D
            // entries, m has n, clock and failed have one entry each.
            // One stream orders all four passes. Work has five n*D
            // regions, with separate input and output positions. The
            // checked network variant adds an n+1 offset table followed
            // by valid partner indices, assembled in cuda_network.
            #[allow(unsafe_code)]
            unsafe {
                let mut launch = self.stream.launch_builder(&self.code.advance);
                launch
                    .arg(&mut self.x)
                    .arg(&mut self.v)
                    .arg(&self.m)
                    .arg(&mut self.clock)
                    .arg(self.work.get_mut())
                    .arg(&self.n)
                    .arg(&stage)
                    .arg(&self.h)
                    .arg(&self.radius)
                    .arg(&mut self.failed);
                if let Some(links) = &self.links {
                    launch.arg(links);
                }
                launch.launch(cuda::config(self.n)).map_err(failure)?;
            }
        }
        Ok(())
    }

    /// Capture the optional velocity update using the same scratch address
    /// that receives the host impulse after a successful selection.
    fn record_jump(&mut self, jump: &CudaFunction) -> Result<()> {
        let work = self.work.get_mut();
        // SAFETY: Exactly n velocity and impulse vectors, n scalar masses,
        // a single sticky status word and one stream for all launches.
        #[allow(unsafe_code)]
        unsafe {
            self.stream
                .launch_builder(jump)
                .arg(&mut self.v)
                .arg(&self.m)
                .arg(&*work)
                .arg(&self.n)
                .arg(&mut self.failed)
                .launch(cuda::config(self.n))
                .map_err(failure)?;
        }
        Ok(())
    }

    /// The fixed particle count determines every pass and the final sum slot.
    fn record_kinetic(&mut self) -> Result<usize> {
        let work = self.work.get_mut();
        let (mut count, mut input, mut output) = (self.n, -1_i32, 0_i32);
        loop {
            // SAFETY: The first pass reads n velocities of D components
            // and n masses. Subsequent passes alternate two disjoint
            // n-entry regions, both inside work. Each block owns one sum.
            #[allow(unsafe_code)]
            unsafe {
                self.stream
                    .launch_builder(&self.code.kinetic)
                    .arg(&self.v)
                    .arg(&self.m)
                    .arg(&mut *work)
                    .arg(&count)
                    .arg(&input)
                    .arg(&output)
                    .launch(cuda::config(count))
                    .map_err(failure)?;
            }
            count = (count + 255) / 256;
            if count == 1 {
                break;
            }
            input = output;
            output = self.n - output;
        }
        usize::try_from(output).map_err(|_| Error::SizeOverflow)
    }

    /// Complete this stream and propagate any failure from the batch.
    fn check(&self) -> Result<()> {
        let mut status = [0_u32];
        self.stream
            .memcpy_dtoh(&self.failed, &mut status)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 {
            return Err(Error::Kernel("invalid resident particle step"));
        }
        Ok(())
    }

    /// Full field readbacks deliberately allocate an independent host copy.
    fn read(&self, data: &CudaSlice<f64>) -> Result<Vec<f64>> {
        let out = self.stream.clone_dtoh(data).map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        Ok(out)
    }
}

impl DeviceBlock for Motion {
    fn advance(&mut self, steps: u64) -> Result<()> {
        for _ in 0..steps {
            self.step.launch().map_err(failure)?;
        }
        self.bound.check()
    }
}

impl Motion {
    /// Finish one weighted step, transferring only positions and status.
    pub(super) fn endpoint(&mut self, points: &mut [f64]) -> Result<()> {
        self.step.launch().map_err(failure)?;
        self.bound
            .stream
            .memcpy_dtoh(&self.bound.x, points)
            .map_err(failure)?;
        self.bound.check()
    }

    /// Refresh the adjacency only on change. The first scratch vector is
    /// idle between steps and holds the candidate momentum for this launch.
    pub(super) fn publish(&mut self, links: &[i32], impulse: &[f64]) -> Result<()> {
        let jump = self.jump.as_ref().ok_or(Error::IncompatibleProvider)?;
        let bound = &mut self.bound;
        let target = bound.links.as_mut().ok_or(Error::IncompatibleProvider)?;
        if links.len() != target.len() || impulse.len() != bound.v.len() {
            return Err(Error::ShapeMismatch);
        }
        bound.stream.memcpy_htod(links, target).map_err(failure)?;
        if impulse.iter().all(|&j| j == 0.0) {
            return bound.stream.synchronize().map_err(failure);
        }
        let work = bound.work.get_mut();
        bound
            .stream
            .memcpy_htod(impulse, &mut work.slice_mut(..impulse.len()))
            .map_err(failure)?;
        jump.launch().map_err(failure)?;
        bound.check()
    }

    pub(super) fn positions(&self) -> Result<Vec<f64>> {
        self.bound.read(&self.bound.x)
    }
    pub(super) fn velocities(&self) -> Result<Vec<f64>> {
        self.bound.read(&self.bound.v)
    }
    pub(super) fn clock(&self) -> Result<Vec<f64>> {
        self.bound.read(&self.bound.clock)
    }

    /// The reduction reuses motion scratch only at completed boundaries.
    pub(super) fn energy(&self) -> Result<f64> {
        let work = self.bound.work.borrow_mut();
        self.kinetic.launch().map_err(failure)?;
        let index = self.energy_index;
        let mut sum = [0.0_f64];
        self.bound
            .stream
            .memcpy_dtoh(&work.slice(index..index + 1), &mut sum)
            .map_err(failure)?;
        self.bound.stream.synchronize().map_err(failure)?;
        if !sum[0].is_finite() {
            return Err(Error::Kernel("invalid particle kinetic energy"));
        }
        Ok(sum[0])
    }
}
