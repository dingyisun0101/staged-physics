//! An isolated bath has no dependencies between sites. Each lane can
//! advance its entire local interval before writing velocity back.
#![allow(unsafe_code)]

use crate::{
    BathStep, Error, Result,
    compute::{DeviceBindings, DeviceBlock, Field, Transition},
    cuda,
    math::random::CudaEvents,
};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DriverError, PushKernelArg};
use std::sync::Arc;

fn failure(e: DriverError) -> Error {
    Error::Provider(e.to_string())
}

pub(super) fn offer(
    transition: Transition,
    v: &Field<f64>,
    events: CudaEvents<'_>,
    bath: BathStep,
) -> Result<Transition> {
    let n = v.shape()[0];
    if n > cuda::MAX_LENGTH {
        return Ok(transition);
    }
    let bytes = n
        .checked_mul(size_of::<f64>())
        .and_then(|b| b.checked_add(size_of::<u32>()))
        .ok_or(Error::SizeOverflow)?;
    let mut fields = DeviceBindings::<Isolated>::new("cuda-bath", n, bytes);
    let velocity = fields.state(v, [n], |g| {
        let result = g.stream.clone_dtoh(&g.velocity).map_err(failure)?;
        g.stream.synchronize().map_err(failure)?;
        Ok(result)
    })?;
    let (seed, next) = events.register(&mut fields, |g| Ok(g.next))?;
    let source = cuda::bath_source(&events, bath, include_str!("bath.cu"));
    let n = i32::try_from(n).map_err(|_| Error::SizeOverflow)?;
    transition.with_device_block(
        fields,
        move || {
            let (ctx, module) = cuda::load(source.clone()).map_err(cuda::provider)?;
            Ok((ctx, module.load_function("isolated").map_err(failure)?))
        },
        move |(ctx, function), data| {
            let stream = ctx.new_stream().map_err(failure)?;
            let device = Isolated {
                n,
                seed: data.get(&seed)?[0],
                next: data.get(&next)?[0],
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

struct Isolated {
    n: i32,
    seed: u64,
    next: u64,
    stream: Arc<CudaStream>,
    function: CudaFunction,
    velocity: CudaSlice<f64>,
    failed: CudaSlice<u32>,
}
impl DeviceBlock for Isolated {
    fn advance(&mut self, steps: u64) -> Result<()> {
        let end = self.next.checked_add(steps).ok_or(Error::StepOverflow)?;
        let mut start = self.next;
        while start < end {
            // Bound each launch even for long runs. No synchronization between chunks.
            let stop = start + (end - start).min(128);
            // SAFETY: n matches the velocity allocation. Each thread owns a
            // single slot and only the u32 error flag has multiple writers.
            // All launches and the final status transfer use the same stream.
            unsafe {
                self.stream
                    .launch_builder(&self.function)
                    .arg(&mut self.velocity)
                    .arg(&self.n)
                    .arg(&self.seed)
                    .arg(&start)
                    .arg(&stop)
                    .arg(&mut self.failed)
                    .launch(cuda::config(self.n))
                    .map_err(failure)?;
            }
            start = stop;
        }
        let mut status = [0u32];
        self.stream
            .memcpy_dtoh(&self.failed, &mut status)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 {
            return Err(Error::Kernel("invalid bath velocity"));
        }
        self.next = end;
        Ok(())
    }
}
