//! Keep device storage, launch arguments and compiled arithmetic in one precision.
macro_rules! provider {
    ($module:ident,$real:ty,$component:literal) => {
        mod $module {
            type Real = $real;
            use super::super::{Error, Euler, Field, Program, Result};
            use crate::compute::DeviceBlock;
            use cudarc::{
                driver::{
                    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
                },
                nvrtc::{CompileOptions, compile_ptx_with_opts},
            };
            use std::sync::Arc;

            fn provider(e: impl std::fmt::Display) -> Error {
                Error::Provider(e.to_string())
            }

            /// Compile only after the planner selects CUDA. Keep the same arithmetic order
            /// as the Real host update, including the rounding between kick and drift.
            fn kernel(source: &str, name: &str) -> Result<CudaFunction> {
                let ctx = CudaContext::new(0).map_err(provider)?;
                let (major, minor) = ctx.compute_capability().map_err(provider)?;
                let ptx = compile_ptx_with_opts(
                    source,
                    CompileOptions {
                        fmad: Some(false),
                        prec_div: Some(true),
                        ftz: Some(false),
                        options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                        ..Default::default()
                    },
                )
                .map_err(provider)?;
                ctx.load_module(ptx)
                    .and_then(|module| module.load_function(name))
                    .map_err(provider)
            }

            struct Ring {
                stream: Arc<CudaStream>,
                step: CudaFunction,
                state: CudaSlice<Real>,
                scratch: CudaSlice<Real>,
                size: u32,
                columns: u32,
                h: Real,
                omega2: Real,
                forward: u32,
                failed: CudaSlice<u32>,
            }
            impl DeviceBlock for Ring {
                #[allow(unsafe_code)]
                fn advance(&mut self, steps: u64) -> Result<()> {
                    for _ in 0..steps {
                        let mut call = self.stream.launch_builder(&self.step);
                        call.arg(&self.state)
                            .arg(&mut self.scratch)
                            .arg(&self.size)
                            .arg(&self.columns)
                            .arg(&self.h)
                            .arg(&self.omega2)
                            .arg(&self.forward)
                            .arg(&mut self.failed);
                        // SAFETY: both disjoint allocations have two size-element planes.
                        // The grid and the checked unsigned parameters match the kernel ABI.
                        unsafe { call.launch(LaunchConfig::for_num_elems(self.size)) }
                            .map_err(provider)?;
                        std::mem::swap(&mut self.state, &mut self.scratch);
                    }
                    let flag = self.stream.clone_dtoh(&self.failed).map_err(provider)?;
                    self.stream.synchronize().map_err(provider)?;
                    if flag[0] != 0 {
                        return Err(Error::Kernel("nonfinite periodic state"));
                    }
                    Ok(())
                }
            }

            impl super::super::private::Provider for Real {
                fn offer(
                    program: Program,
                    field: &Field<Real>,
                    n: usize,
                    columns: usize,
                    h: Real,
                    omega2: Real,
                    method: Euler,
                ) -> Result<Program> {
                    if !crate::math::cuda::libraries(false) {
                        return Ok(program);
                    }
                    let count = n.checked_mul(columns).ok_or(Error::SizeOverflow)?;
                    if count > crate::cuda::MAX_LENGTH {
                        return Ok(program);
                    }
                    let size = count as u32;
                    if size > u32::MAX / 2 || columns == 0 || columns > count {
                        return Err(Error::SizeOverflow);
                    }
                    let mut bindings = field.manifest().device::<Ring>(
                        "cuda-periodic-euler",
                        count,
                        count
                            .checked_mul(4 * size_of::<Real>())
                            .and_then(|x| x.checked_add(4))
                            .ok_or(Error::SizeOverflow)?,
                    );
                    let state = bindings.state(field, [2, n, columns], |b| {
                        b.stream.clone_dtoh(&b.state).map_err(provider)
                    })?;
                    program.with_device_block(
                        bindings,
                        || {
                            kernel(
                                &include_str!("ring.cu").replace("double", $component),
                                "ring",
                            )
                        },
                        move |step, inputs| {
                            let stream = CudaContext::new(0).map_err(provider)?.default_stream();
                            let state = stream.clone_htod(inputs.get(&state)?).map_err(provider)?;
                            let scratch =
                                stream.alloc_zeros::<Real>(2 * count).map_err(provider)?;
                            Ok(Ring {
                                failed: stream.alloc_zeros(1).map_err(provider)?,
                                omega2,
                                forward: u32::from(method == Euler::Forward),
                                stream,
                                step: step.clone(),
                                state,
                                scratch,
                                size,
                                columns: columns as u32,
                                h,
                            })
                        },
                    )
                }
            }
        }
    };
}
provider!(single, f32, "float");
provider!(double, f64, "double");
