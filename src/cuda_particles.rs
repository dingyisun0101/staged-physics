//! One resident, direct-search radial RK4 transition. The prepared stage
//! binds immutable field identities and compiles the typed coefficient.
//! Only the device buffers and stream belong to an individual run.

use crate::{
    Convention, Error, ParticleFields, RadialInteraction, Result, SimulationTime, TimeStep,
    compute::{DeviceBindings, DeviceBlock, DeviceSchedule, DeviceStage, Reader, ReductionKey},
    cuda,
    math::{
        DISTANCE_CUDA, GEOMETRY_CUDA, REDUCE_CUDA,
        law::{SampleValue, Term},
    },
};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DriverError, PushKernelArg};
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
        let mut fields = DeviceBindings::<Motion>::new("cuda-particle-rk4", items, bytes);
        let q = fields.state(x, [n, D], |block| block.read(&block.x))?;
        let u = fields.state(v, [n, D], |block| block.read(&block.v))?;
        let masses = fields.input(m, [n])?;
        let t = fields.state(stage.clock.field(), [], |block| block.read(&block.clock))?;
        fields.reduction(&stage.energy, (v, m), Motion::energy)?;
        let n = i32::try_from(n).map_err(|_| Error::SizeOverflow)?;
        let (law, h) = (stage.law, stage.dt);
        schedule.offer(
            fields,
            move || {
                let (context, module) = cuda::load(source(law)).map_err(cuda::provider)?;
                Ok((
                    context,
                    module.load_function("motion").map_err(failure)?,
                    module.load_function("kinetic").map_err(failure)?,
                ))
            },
            move |(context, advance, kinetic), data| {
                let stream = context.new_stream().map_err(failure)?;
                let block = Motion {
                    n,
                    h,
                    radius: law.radius,
                    x: stream.clone_htod(data.get(&q)?).map_err(failure)?,
                    v: stream.clone_htod(data.get(&u)?).map_err(failure)?,
                    m: stream.clone_htod(data.get(&masses)?).map_err(failure)?,
                    clock: stream.clone_htod(data.get(&t)?).map_err(failure)?,
                    work: RefCell::new(stream.alloc_zeros(5 * cells).map_err(failure)?),
                    failed: stream.alloc_zeros(1).map_err(failure)?,
                    advance: advance.clone(),
                    kinetic: kinetic.clone(),
                    stream,
                };
                block.stream.synchronize().map_err(failure)?;
                Ok(block)
            },
        )
    }
}

struct Motion {
    n: i32,
    h: f64,
    radius: f64,
    x: CudaSlice<f64>,
    v: CudaSlice<f64>,
    m: CudaSlice<f64>,
    clock: CudaSlice<f64>,
    work: RefCell<CudaSlice<f64>>,
    failed: CudaSlice<u32>,
    advance: CudaFunction,
    kinetic: CudaFunction,
    stream: Arc<CudaStream>,
}

impl DeviceBlock for Motion {
    fn advance(&mut self, steps: u64) -> Result<()> {
        for _ in 0..steps {
            for stage in 0_i32..4 {
                // SAFETY: The shape-checked motion buffers each have n*D
                // entries, m has n, clock and failed have one entry each.
                // One stream orders all four passes. Work has five n*D
                // regions, with separate input and output positions.
                #[allow(unsafe_code)]
                unsafe {
                    self.stream
                        .launch_builder(&self.advance)
                        .arg(&mut self.x)
                        .arg(&mut self.v)
                        .arg(&self.m)
                        .arg(&mut self.clock)
                        .arg(self.work.get_mut())
                        .arg(&self.n)
                        .arg(&stage)
                        .arg(&self.h)
                        .arg(&self.radius)
                        .arg(&mut self.failed)
                        .launch(cuda::config(self.n))
                        .map_err(failure)?;
                }
            }
        }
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
}

impl Motion {
    fn read(&self, data: &CudaSlice<f64>) -> Result<Vec<f64>> {
        let out = self.stream.clone_dtoh(data).map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        Ok(out)
    }

    fn energy(&self) -> Result<f64> {
        let mut work = self.work.borrow_mut();
        let (mut count, mut input, mut output) = (self.n, -1_i32, 0_i32);
        loop {
            // SAFETY: The first pass reads n velocities of D components
            // and n masses. Subsequent passes alternate two disjoint
            // n-entry regions, both inside work. Each block owns one sum.
            #[allow(unsafe_code)]
            unsafe {
                self.stream
                    .launch_builder(&self.kinetic)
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
        let index = usize::try_from(output).map_err(|_| Error::SizeOverflow)?;
        let mut sum = [0.0_f64];
        self.stream
            .memcpy_dtoh(&work.slice(index..index + 1), &mut sum)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if !sum[0].is_finite() {
            return Err(Error::Kernel("invalid particle kinetic energy"));
        }
        Ok(sum[0])
    }
}
