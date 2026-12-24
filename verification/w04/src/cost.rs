//! Accept either the original four coefficients or a table of complete step costs.
use super::Result;
use staged_physics::compute::{
    CostPoint, CostProfile, CpuCostPoint, CpuProfile, Device, ExecutionContext, Projection,
};

pub(super) enum Grant {
    Linear(Projection),
    Profile(Vec<CostPoint>, Option<Vec<CpuCostPoint>>),
}

impl Grant {
    pub(super) fn parse(words: &[String]) -> Result<Self> {
        match words {
            [tag, points @ ..] if tag == "profile" || tag == "joint" => {
                let mut hosts = (tag == "joint").then(|| Vec::with_capacity(points.len()));
                let mut costs = Vec::with_capacity(points.len());
                for point in points {
                    let mut fields = point.split(',');
                    let mut next = || fields.next().ok_or("incomplete cost point");
                    let items = next()?.parse()?;
                    let cpu_ps = next()?.parse()?;
                    if let Some(hosts) = hosts.as_mut() {
                        hosts.push(CpuCostPoint {
                            items,
                            serial_step_ps: cpu_ps,
                            parallel_step_ps: next()?.parse()?,
                        });
                    }
                    costs.push(CostPoint {
                        items,
                        cpu_step_ps: cpu_ps,
                        gpu_step_ps: next()?.parse()?,
                    });
                    if fields.next().is_some() {
                        return Err("extra cost column".into());
                    }
                }
                Ok(Self::Profile(costs, hosts))
            }
            [cpu, gpu, cf, gf] => Ok(Self::Linear(Projection {
                cpu_ps: cpu.parse()?,
                gpu_ps: gpu.parse()?,
                cpu_fixed_ns: cf.parse()?,
                gpu_fixed_ns: gf.parse()?,
            })),
            _ => Err("expected projection coefficients or a profile".into()),
        }
    }

    pub(super) fn context(
        self,
        mode: &str,
        class: Device,
        name: &'static str,
    ) -> Result<ExecutionContext> {
        let context = ExecutionContext::declare();
        if mode == "pool" {
            return Ok(context.cpu_workers(super::workers::COUNT.try_into()?)?);
        }
        Ok(match self {
            Self::Linear(cost) => context.grant_gpu(cost),
            Self::Profile(points, hosts) => {
                let context = if let Some(hosts) = hosts {
                    let workload = match class {
                        Device::Gpu => staged_physics::RADIAL_RK4_WORKLOAD,
                        Device::Mixed => staged_physics::NETWORK_RK4_WORKLOAD,
                        Device::Cpu => return Err("expected resident offer".into()),
                    };
                    context.grant_cpu_profile(CpuProfile::new(
                        workload,
                        super::workers::COUNT.try_into()?,
                        hosts,
                    )?)?
                } else {
                    context
                };
                context.grant_gpu_profile(CostProfile::new(class, name, points)?)
            }
        })
    }
}
