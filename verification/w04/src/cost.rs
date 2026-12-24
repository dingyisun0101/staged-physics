//! Accept either the original four coefficients or a table of complete step costs.
use super::Result;
use staged_physics::compute::{
    CostPoint, CostProfile, CpuCostPoint, CpuProfile, Device, ExecutionContext, Projection,
};

pub(super) enum Grant {
    Linear(Projection),
    Profile(Option<Vec<CostPoint>>, Vec<(usize, Vec<CpuCostPoint>)>),
}

impl Grant {
    pub(super) fn parse(words: &[String]) -> Result<Self> {
        match words {
            [tag, points @ ..]
                if matches!(
                    tag.as_str(),
                    "profile" | "joint" | "ceiling" | "host2" | "host3" | "host4"
                ) =>
            {
                let counts: &[usize] = match tag.as_str() {
                    "host2" => &[2],
                    "host3" => &[2, 3],
                    "ceiling" | "host4" => &[2, 3, 4],
                    "joint" => &[super::workers::COUNT],
                    _ => &[],
                };
                let mut hosts: Vec<_> = counts
                    .iter()
                    .map(|&n| (n, Vec::with_capacity(points.len())))
                    .collect();
                // A host-only grant has no device price or device offer.
                let mut costs =
                    (!tag.starts_with("host")).then(|| Vec::with_capacity(points.len()));
                for point in points {
                    let mut fields = point.split(',');
                    let mut next = || fields.next().ok_or("incomplete cost point");
                    let items = next()?.parse()?;
                    let cpu_ps = next()?.parse()?;
                    for (_, column) in &mut hosts {
                        column.push(CpuCostPoint {
                            items,
                            serial_step_ps: cpu_ps,
                            parallel_step_ps: next()?.parse()?,
                        });
                    }
                    if let Some(costs) = &mut costs {
                        costs.push(CostPoint {
                            items,
                            cpu_step_ps: cpu_ps,
                            gpu_step_ps: next()?.parse()?,
                        });
                    }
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

    /// The last column of the ordered host table is the largest granted width.
    pub(super) fn capacity(&self) -> usize {
        match self {
            Self::Linear(_) => 0,
            Self::Profile(_, hosts) => hosts.last().map_or(0, |(width, _)| *width),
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
        let capacity = self.capacity();
        Ok(match self {
            Self::Linear(cost) => context.grant_gpu(cost),
            Self::Profile(points, hosts) => {
                let context = if hosts.is_empty() {
                    context
                } else {
                    let workload = match class {
                        Device::Gpu => staged_physics::RADIAL_RK4_WORKLOAD,
                        Device::Mixed => staged_physics::NETWORK_RK4_WORKLOAD,
                        Device::Cpu => return Err("expected resident offer".into()),
                    };
                    let profiles = hosts
                        .into_iter()
                        .map(|(width, points)| -> Result<_> {
                            Ok(CpuProfile::new(workload, width.try_into()?, points)?)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    context.grant_cpu_profiles(capacity.try_into()?, profiles)?
                };
                match points {
                    Some(points) => {
                        context.grant_gpu_profile(CostProfile::new(class, name, points)?)
                    }
                    None => context,
                }
            }
        })
    }
}

/// Record the shared grant separately from the plan's selected concurrency.
/// Zero denotes no executor for a resident block or no pool for a serial reference.
#[derive(Default)]
pub(super) struct Dispatch {
    capacity: usize,
    selected: usize,
    ranked: Vec<[u128; 2]>,
}

impl Dispatch {
    pub(super) fn native(pool: Option<&super::workers::Workers>) -> Self {
        let capacity = pool.map_or(0, |p| p.pool.current_num_threads());
        Self {
            capacity,
            selected: capacity.max(1),
            ranked: Vec::new(),
        }
    }

    pub(super) fn checked(
        plan: &staged_physics::compute::Plan,
        mode: &str,
        granted: usize,
    ) -> Result<Self> {
        let selected = plan.cpu_workers().unwrap_or(0);
        let ranked = plan
            .cpu_estimates()
            .iter()
            .map(|c| Ok([u128::try_from(c.workers)?, c.step_ps]))
            .collect::<Result<Vec<_>>>()?;
        let capacity = if ranked.is_empty() {
            if mode == "pool" {
                super::workers::COUNT
            } else {
                0
            }
        } else {
            let max = plan.cpu_estimates().iter().map(|c| c.workers).max();
            if max != Some(granted) {
                return Err("unexpected pool capacity".into());
            }
            granted
        };
        let expected = match mode {
            "shared2" => 2,
            "shared3" => 3,
            "shared4" | "pool" => super::workers::COUNT,
            _ => match plan.provider() {
                "host" => 1,
                "rayon" => {
                    plan.cpu_estimates()
                        .first()
                        .ok_or("missing CPU estimate")?
                        .workers
                }
                _ => 0,
            },
        };
        if selected != expected || (selected > 1 && plan.provider() != "rayon") {
            return Err("unexpected host concurrency".into());
        }
        Ok(Self {
            capacity,
            selected,
            ranked,
        })
    }

    pub(super) fn report(&self) {
        println!(
            "dispatch {} {} {:?}",
            self.capacity, self.selected, self.ranked
        );
    }
}

#[cfg(test)]
mod tests {
    use super::Grant;

    fn parse(args: &str) -> super::Result<Grant> {
        Grant::parse(
            &args
                .split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn host_columns_are_exact_and_have_no_device_offer() {
        for (tag, width, row) in [
            ("host2", 2, "1,9,7"),
            ("host3", 3, "1,9,7,3"),
            ("host4", 4, "1,9,7,3,5"),
        ] {
            let grant = parse(&format!("{tag} {row}")).unwrap();
            assert_eq!(grant.capacity(), width);
            let Grant::Profile(None, hosts) = grant else {
                panic!("expected host-only costs")
            };
            assert_eq!(hosts.len(), width - 1);
            assert_eq!(hosts[0].1[0].serial_step_ps, 9);
            assert_eq!(hosts[0].1[0].parallel_step_ps, 7);
            assert!(parse(&format!("{tag} {row},1")).is_err());
        }
        assert!(parse("host3 1,9,7").is_err());
        assert!(matches!(
            parse("ceiling 1,9,7,3,5,8").unwrap(),
            Grant::Profile(Some(_), _)
        ));
    }
}
