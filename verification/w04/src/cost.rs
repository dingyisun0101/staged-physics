//! Accept either the original four coefficients or a table of complete step costs.
use super::Result;
use staged_physics::compute::{CostPoint, CostProfile, Device, ExecutionContext, Projection};

pub(super) enum Grant {
    Linear(Projection),
    Profile(Vec<CostPoint>),
}

impl Grant {
    pub(super) fn parse(words: &[String]) -> Result<Self> {
        match words {
            [tag, points @ ..] if tag == "profile" => {
                let mut costs = Vec::with_capacity(points.len());
                for point in points {
                    let mut fields = point.split(',');
                    let (Some(items), Some(cpu), Some(gpu), None) =
                        (fields.next(), fields.next(), fields.next(), fields.next())
                    else {
                        return Err("expected items,cpu_step_ps,gpu_step_ps".into());
                    };
                    costs.push(CostPoint {
                        items: items.parse()?,
                        cpu_step_ps: cpu.parse()?,
                        gpu_step_ps: gpu.parse()?,
                    });
                }
                Ok(Self::Profile(costs))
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

    pub(super) fn context(self, class: Device, name: &'static str) -> Result<ExecutionContext> {
        let context = ExecutionContext::declare();
        Ok(match self {
            Self::Linear(cost) => context.grant_gpu(cost),
            Self::Profile(points) => {
                context.grant_gpu_profile(CostProfile::new(class, name, points)?)
            }
        })
    }
}
