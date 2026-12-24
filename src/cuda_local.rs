//! Local laws have no dependencies between sites. Each lane can
//! advance its entire local interval before writing velocity back.
#![allow(unsafe_code)]

use crate::{
    Error, Result,
    compute::{DeviceBindings, DeviceBlock, DeviceSchedule},
    cuda,
    cuda_stage::Local,
};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DriverError, PushKernelArg};
use std::sync::Arc;

fn failure(e: DriverError) -> Error {
    Error::Provider(e.to_string())
}

pub(super) fn offer(
    schedule: &mut DeviceSchedule<'_>,
    bath: Option<&Local>,
    jump: Option<&Local>,
) -> Result<()> {
    let (name, v) = match (bath, jump) {
        (Some(a), Some(_)) => ("cuda-bath-impulse", a.velocity.field()),
        (Some(a), None) => ("cuda-bath", a.velocity.field()),
        (None, Some(a)) => ("cuda-impulse", a.velocity.field()),
        (None, None) => return Ok(()),
    };
    let n = v.shape()[0];
    if n > cuda::MAX_LENGTH {
        return Ok(());
    }
    let bytes = n
        .checked_mul(size_of::<f64>())
        .and_then(|b| b.checked_add(size_of::<u32>()))
        .ok_or(Error::SizeOverflow)?;
    let mut fields = DeviceBindings::<Isolated>::new(name, n, bytes);
    let velocity = fields.state(v, [n], |g| {
        let result = g.stream.clone_dtoh(&g.velocity).map_err(failure)?;
        g.stream.synchronize().map_err(failure)?;
        Ok(result)
    })?;
    let mut source = String::new();
    let mut clocks = Vec::new();
    if let Some(b) = bath {
        source.push_str("#define HAS_BATH\n");
        source.push_str(&b.source);
        clocks.push(b.events.register(&mut fields, |g| Ok(g.clocks[0].next))?);
    } else {
        source.push_str(crate::math::random::INDEXED_CUDA);
    }
    if let Some(j) = jump {
        source.push_str("\n#define HAS_IMPULSE\n");
        source.push_str(&j.source);
        let index = clocks.len();
        clocks.push(
            j.events
                .register(&mut fields, move |g| Ok(g.clocks[index].next))?,
        );
    }
    source.push('\n');
    source.push_str(include_str!("local.cu"));
    let n = i32::try_from(n).map_err(|_| Error::SizeOverflow)?;
    schedule.offer(
        fields,
        move || {
            let (ctx, module) = cuda::load(source.clone()).map_err(cuda::provider)?;
            Ok((ctx, module.load_function("isolated").map_err(failure)?))
        },
        move |(ctx, function), data| {
            let stream = ctx.new_stream().map_err(failure)?;
            let device = Isolated {
                n,
                clocks: clocks
                    .iter()
                    .map(|(seed, next)| {
                        Ok(Clock {
                            seed: data.get(seed)?[0],
                            next: data.get(next)?[0],
                        })
                    })
                    .collect::<Result<_>>()?,
                velocity: stream.clone_htod(data.get(&velocity)?).map_err(failure)?,
                failed: stream.alloc_zeros(1).map_err(failure)?,
                function: function.clone(),
                stream,
            };
            device.stream.synchronize().map_err(failure)?;
            Ok(device)
        },
    )
}

struct Clock {
    seed: u64,
    next: u64,
}
struct Isolated {
    n: i32,
    clocks: Box<[Clock]>,
    stream: Arc<CudaStream>,
    function: CudaFunction,
    velocity: CudaSlice<f64>,
    failed: CudaSlice<u32>,
}
impl DeviceBlock for Isolated {
    fn advance(&mut self, steps: u64) -> Result<()> {
        for clock in &self.clocks {
            clock.next.checked_add(steps).ok_or(Error::StepOverflow)?;
        }
        let mut remaining = steps;
        while remaining > 0 {
            // Bound each launch even for long runs. No synchronization between chunks.
            let count = remaining.min(128);
            // SAFETY: n matches the velocity allocation. Each thread owns a
            // single slot and only the u32 error flag has multiple writers.
            // All launches and the final status transfer use the same stream.
            unsafe {
                // The two macros and the ordered clock list are built together.
                let mut launch = self.stream.launch_builder(&self.function);
                launch.arg(&mut self.velocity).arg(&self.n).arg(&count);
                for clock in &self.clocks {
                    launch.arg(&clock.seed).arg(&clock.next);
                }
                launch
                    .arg(&mut self.failed)
                    .launch(cuda::config(self.n))
                    .map_err(failure)?;
            }
            remaining -= count;
            for clock in &mut self.clocks {
                clock.next += count;
            }
        }
        let mut status = [0u32];
        self.stream
            .memcpy_dtoh(&self.failed, &mut status)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 {
            return Err(Error::Kernel("invalid local forcing or velocity"));
        }
        Ok(())
    }
}
