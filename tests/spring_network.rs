//! Reuse the independent rational coupled-particle reference, with
//! lifetime slots in model rank order AC, AB, BC.
#![cfg(feature = "particles")]
use staged_physics::{
    Axis, Connection, Dimensionless, FormationRule, Impulse, LinearSpring, Masses, Model,
    PairImpulse, ParticleFields, Positions, RungeKutta4, SimulationTime, SpringNetwork, Velocities,
    compute::{
        CheckpointSchema, Cpu, Error, ExecutionContext, Field, Gpu, Inputs, Measurement, Mixed,
        Plan, Program, Projection, Required, Result, TransferCost,
    },
    math::{CartesianSpace, PairMode},
};

struct Case {
    x: Positions<Dimensionless>,
    v: Velocities<Dimensionless>,
    m: Masses<Dimensionless>,
    t: SimulationTime<Dimensionless>,
    links: Field<u64>,
    energy: Measurement<f64>,
    program: Program,
}

impl Case {
    fn new(rule: FormationRule) -> Result<Self> {
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let n = Axis::with_length(3)?;
        let d = Axis::with_length(1)?;
        let mut x = Positions::declare(&model, &n, &d)?;
        let mut v = Velocities::declare(&model, &n, &d)?;
        let m = Masses::declare(&model, &n)?;
        let mut t = SimulationTime::declare(&model)?;
        let mut fields = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
        let energy = fields.kinetic_energy();
        let spring = LinearSpring::new(3.).unwrap();
        let contact = spring.within(CartesianSpace::open().unwrap(), 1.).unwrap();
        let slots = [(0, 2), (0, 1), (1, 2)]
            .into_iter()
            .map(|(a, b)| PairMode::Unordered.pair(a, b).unwrap())
            .collect();
        let net = SpringNetwork::new(contact, spring, [1., 1.5], rule, slots, vec![1, 2, 1])?
            .with_impulses(
                PairImpulse::balanced([Impulse(-0.5)]),
                PairImpulse::balanced([Impulse(0.5)]),
            )?;
        let mut links = crate::resolved::manifest()
            .field(staged_physics::compute::Counter, [net.state_len()])?;
        let step = fields
            .connected_dynamics(&mut t, &mut links, net)
            .integrate(RungeKutta4, 0.5)?;
        let program = crate::resolved::manifest()
            .program()
            .transition(step)
            .retain(&energy);
        Ok(Self {
            x,
            v,
            m,
            t,
            links,
            energy,
            program,
        })
    }

    fn inputs(&self, ids: [u64; 4]) -> Result<Inputs> {
        let mut input = Inputs::new();
        self.x.bind(&mut input, [-2., 0., 2.])?;
        self.v.bind(&mut input, [3., 0., -3.])?;
        self.m.bind(&mut input, [1.; 3])?;
        self.t.bind(&mut input, 0.)?;
        input.bind(&self.links, ids)?;
        Ok(input)
    }
    fn schema(&self, plan: &Plan) -> Result<CheckpointSchema> {
        let mut schema = plan.checkpoint_schema("coupled-ac-ab-bc-max-cardinality", 1)?;
        schema.field("x", self.x.field())?;
        schema.field("v", self.v.field())?;
        schema.field("m", self.m.field())?;
        schema.field("time", self.t.field())?;
        schema.field("lifetimes", &self.links)?;
        Ok(schema)
    }

    fn shared_host(&self) -> Result<Plan> {
        let cpu = context().select_device(Required(Cpu));
        let private = self.program.prepare(&cpu)?.storage_bytes();
        let shared = private - size_of::<[Connection<1>; 3]>();
        let plan = self.program.prepare(&cpu.memory_limit(shared))?;
        assert_eq!(plan.storage_bytes(), shared);
        Ok(plan)
    }

    fn reference(&self, plan: &Plan) -> Result<()> {
        let input = self.inputs([0; 4])?;
        let schema = self.schema(plan)?;
        let mut run = plan.instantiate(&input)?;
        let mut batch = plan.instantiate(&input)?;
        batch.execute_steps(3)?;
        for (time, q, u, ids) in [
            (0.5, 0.5, -31. / 8., [0, 1, 2, 2]),
            (1., -159. / 128., -285. / 128., [0, 1, 2, 2]),
            (1.5, -29157. / 16384., 11249. / 16384., [0, 0, 0, 2]),
        ] {
            run.execute()?;
            assert_eq!(run.observe(self.x.field())?, [-q, 0., q]);
            assert_eq!(run.observe(self.v.field())?, [-u, 0., u]);
            assert_eq!(run.observe(&self.links)?, ids);
            assert_eq!(run.observe(&self.energy)?, u * u);
            assert_eq!(run.observe(self.t.field())?, [time]);
            if time == 1. {
                run = schema
                    .import(&schema.export(&run.checkpoint()?)?)?
                    .into_run()?;
            }
        }
        assert_eq!(
            schema.export(&run.checkpoint()?)?,
            schema.export(&batch.checkpoint()?)?
        );

        // Prime the two-row index with BC before AB. Restore the reference
        // boundary with AB before BC and retire both on the next step. The
        // host keeps its scratch, while mixed execution rebuilds adjacency.
        let mut reversed = plan.instantiate(self.inputs([0, 2, 1, 2])?)?;
        reversed.execute()?;
        let mut forward = plan.instantiate(&input)?;
        forward.execute_steps(2)?;
        reversed.restore(&forward.checkpoint()?)?;
        reversed.execute()?;
        assert_eq!(reversed.observe(&self.links)?, [0, 0, 0, 2]);
        assert_eq!(
            schema.export(&reversed.checkpoint()?)?,
            schema.export(&batch.checkpoint()?)?
        );
        Ok(())
    }

    fn exhaustion(&self, plan: &Plan, mixed: bool) -> Result<()> {
        let mut run = plan.instantiate(self.inputs([0, 0, 0, u64::MAX - 1])?)?;
        let initial = run.checkpoint()?;
        for _ in 0..2 {
            assert!(
                matches!(run.execute(),Err(Error::Execution{cause,completed_steps:0,..}) if *cause==Error::Kernel("ID exhaustion"))
            );
            assert_eq!(run.is_valid(), !mixed);
            if mixed {
                assert!(matches!(run.observe(&self.links), Err(Error::InvalidRun)));
                assert!(matches!(run.checkpoint(), Err(Error::InvalidRun)));
            } else {
                assert_eq!(run.observe(self.x.field())?, [-2., 0., 2.]);
            }
            run.restore(&initial)?;
            assert_eq!(run.observe(&self.links)?, [0, 0, 0, u64::MAX - 1]);
        }
        Ok(())
    }
}

// Synthetic estimates exercise routing only.
fn context() -> ExecutionContext {
    ExecutionContext::declare()
        .grant_gpu(Projection {
            cpu_ps: 10000,
            gpu_ps: 100,
            cpu_fixed_ns: 0,
            gpu_fixed_ns: 10,
        })
        .with_transfer_cost(TransferCost {
            download_ps: 20,
            upload_ps: 10,
            sync_ns: 2,
        })
}

#[test]
fn exact_selection_and_transactional_host_motion() -> Result<()> {
    let c = Case::new(FormationRule::MaximumCardinality)?;
    let host = c.program.prepare(&context().select_device(Required(Cpu)))?;
    c.reference(&host)?;
    c.exhaustion(&host, false)?;
    let shared = c.shared_host()?;
    c.reference(&shared)?;
    c.exhaustion(&shared, false)?;

    // Scratch placement is absent from the portable state. Cross the
    // boundary with two live springs and retire them on the receiving plan.
    for (from, to) in [(&host, &shared), (&shared, &host)] {
        let mut run = from.instantiate(c.inputs([0; 4])?)?;
        run.execute_steps(2)?;
        let src = c.schema(from)?;
        let dst = c.schema(to)?;
        let mut resumed = dst.import(&src.export(&run.checkpoint()?)?)?.into_run()?;
        resumed.execute()?;
        run.execute()?;
        assert_eq!(
            dst.export(&resumed.checkpoint()?)?,
            src.export(&run.checkpoint()?)?
        );
    }
    for ids in [[0, 1, 1, 1], [2, 0, 0, 1], [1, 2, 0, 2]] {
        let mut run = shared.instantiate(c.inputs(ids)?)?;
        assert!(run.execute().is_err());
        assert_eq!(run.observe(&c.links)?, ids);
    }
    assert!(matches!(
        c.program.prepare(&context().select_device(Required(Gpu))),
        Err(Error::DeviceUnavailable { device: Gpu, .. })
    ));
    assert!(matches!(
        c.program
            .prepare(&ExecutionContext::declare().select_device(Required(Mixed))),
        Err(Error::DeviceUnavailable { device: Mixed, .. })
    ));
    let priority = Case::new(FormationRule::Priority)?;
    let mut run = priority
        .program
        .prepare(&ExecutionContext::declare())?
        .instantiate(priority.inputs([0; 4])?)?;
    run.execute()?;
    assert_eq!(run.observe(&priority.links)?, [1, 0, 0, 1]);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn mixed_selection_replay_and_recovery() -> Result<()> {
    use staged_physics::compute::{HostExchange, MigrationSampling, Run};
    let c = Case::new(FormationRule::MaximumCardinality)?;
    let plan = c.program.prepare(&context())?;
    assert_eq!(plan.provider(), "cuda-rk4-host-connections");
    assert!(plan.instructions().iter().all(|op| op.device() == Mixed));
    assert_eq!(
        plan.host_exchange(),
        Some(HostExchange {
            download_bytes: 32,
            upload_bytes: 64,
            synchronizations: 2
        })
    );
    assert_eq!(plan.projected_costs(), Some([90000, 16180]));
    let bytes = plan.storage_bytes();
    let ctx = context().select_device(Required(Mixed));
    assert!(
        matches!(c.program.prepare(&ctx.clone().memory_limit(bytes-1)),Err(Error::MemoryLimit{required,..}) if required==bytes)
    );
    assert_eq!(
        c.program.prepare(&ctx.memory_limit(bytes))?.storage_bytes(),
        bytes
    );
    let slow = context().with_transfer_cost(TransferCost {
        download_ps: 20,
        upload_ps: 10,
        sync_ns: 100,
    });
    assert_eq!(c.program.prepare(&slow)?.provider(), "host");
    c.reference(&plan)?;
    c.exhaustion(&plan, true)?;
    let host = c.shared_host()?;
    let hs = c.schema(&host)?;
    let ms = c.schema(&plan)?;
    let mut cpu = host.instantiate(c.inputs([0; 4])?)?;
    let mut mixed = plan.instantiate(c.inputs([0; 4])?)?;
    let same = |a: &Run, b: &Run| -> Result<()> {
        for field in [c.x.field(), c.v.field(), c.t.field(), c.m.field()] {
            let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(a.observe(field)?), bits(b.observe(field)?));
        }
        assert_eq!(a.observe(&c.links)?, b.observe(&c.links)?);
        assert_eq!(
            a.observe(&c.energy)?.to_bits(),
            b.observe(&c.energy)?.to_bits()
        );
        Ok(())
    };
    for _ in 0..3 {
        cpu.execute()?;
        mixed.execute()?;
        same(&cpu, &mixed)?;
    }
    for (source, from, to) in [(&host, &hs, &ms), (&plan, &ms, &hs)] {
        let numerical = "distance-v1/rk4-half/k3/form1/release1.5/jump-half/max-ac-ab-bc/1-2-1";
        let a = from.bitwise_migration(numerical, MigrationSampling::Deterministic)?;
        let b = to.bitwise_migration(numerical, MigrationSampling::Deterministic)?;
        let mut reference = source.instantiate(c.inputs([0; 4])?)?;
        let zero = a.export(&reference.checkpoint()?)?;
        reference.execute_steps(2)?;
        let two = a.export(&reference.checkpoint()?)?;
        reference.execute()?;
        let three = a.export(&reference.checkpoint()?)?;
        assert!(b.import(&two).is_err());
        let migrated = b.qualify_from(a.provider(), &zero, &[(2, &two), (1, &three)])?;
        let mut run = migrated.import(&two)?.into_run()?;
        run.execute()?;
        same(&cpu, &run)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn periodic_multiblock_with_parallel_lifetimes() -> Result<()> {
    compare_multiblock(
        context().select_device(Required(Mixed)),
        "cuda-rk4-host-connections",
        None,
    )
}

#[cfg(feature = "parallel")]
#[test]
fn profiled_network_replays_uneven_rows_and_rolls_back() -> Result<()> {
    use staged_physics::{
        NETWORK_RK4_WORKLOAD,
        compute::{CpuCostPoint, CpuProfile},
    };
    // The same profiles favor two workers for 3 sites and four for 257.
    let profile = |workers: usize, small, large| {
        CpuProfile::new(
            NETWORK_RK4_WORKLOAD,
            workers.try_into().unwrap(),
            [
                CpuCostPoint {
                    items: 9,
                    serial_step_ps: 10,
                    parallel_step_ps: small,
                },
                CpuCostPoint {
                    items: 257 * 257,
                    serial_step_ps: 100,
                    parallel_step_ps: large,
                },
            ],
        )
    };
    for (ceiling, small, large) in [(1, 1, 1), (3, 2, 2), (4, 2, 4)] {
        let ctx = ExecutionContext::declare().grant_cpu_profiles(
            ceiling.try_into().unwrap(),
            [profile(2, 5, 60)?, profile(4, 8, 40)?, profile(8, 1, 1)?],
        )?;
        compare_multiblock(
            ctx.clone(),
            if large == 1 { "host" } else { "rayon" },
            Some(large),
        )?;
        let c = Case::new(FormationRule::MaximumCardinality)?;
        let plan = c.program.prepare(&ctx)?;
        assert_eq!(plan.cpu_workers(), Some(small));
        c.reference(&plan)?;
        c.exhaustion(&plan, false)?;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "parallel"))]
fn compare_multiblock(ctx: ExecutionContext, expected: &str, workers: Option<usize>) -> Result<()> {
    use staged_physics::{RadialInteraction, math::law::Law};
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let n = Axis::with_length(257)?;
    let d = Axis::with_length(2)?;
    let mut x = Positions::declare(&model, &n, &d)?;
    let mut v = Velocities::declare(&model, &n, &d)?;
    let m = Masses::declare(&model, &n)?;
    let mut t = SimulationTime::declare(&model)?;
    let mut fields = ParticleFields::<_, 2>::new(&mut x, &mut v, &m)?;
    let energy = fields.kinetic_energy();
    let space = CartesianSpace::periodic([16.; 2]).unwrap();
    let coefficient = Law::<f64>::input()
        .scalar_subtraction(1.25)
        .finish()
        .unwrap();
    let contact = RadialInteraction::new(space, 1., coefficient).unwrap();
    let slots = [(0, 1), (0, 2), (0, 1), (0, 256)]
        .into_iter()
        .map(|(a, b)| PairMode::Unordered.pair(a, b).unwrap())
        .collect();
    let net = SpringNetwork::new(
        contact,
        LinearSpring::new(0.125).unwrap(),
        [1., 2.],
        FormationRule::MaximumCardinality,
        slots,
        vec![4; 257],
    )?;
    let mut ids =
        crate::resolved::manifest().field(staged_physics::compute::Counter, [net.state_len()])?;
    let step = fields
        .connected_dynamics(&mut t, &mut ids, net)
        .integrate(RungeKutta4, 1. / 128.)?;
    let program = crate::resolved::manifest()
        .program()
        .transition(step)
        .retain(&energy);
    let host = program.prepare(&context().select_device(Required(Cpu)))?;
    let selected = program.prepare(&ctx)?;
    assert_eq!(selected.provider(), expected);
    assert_eq!(selected.cpu_workers(), workers);
    let mut data = Inputs::new();
    let mut positions = (0..257)
        .flat_map(|i| [f64::from(i % 16), f64::from(i / 16)])
        .collect::<Vec<_>>();
    positions[..6].copy_from_slice(&[15.75, 0., 0.25, 0., 8., 1.]);
    let speeds = (0..257)
        .flat_map(|i| [f64::from(i % 7) / 16., -0.125])
        .collect::<Vec<_>>();
    x.bind(&mut data, positions)?;
    v.bind(&mut data, speeds)?;
    m.bind(
        &mut data,
        (0..257)
            .map(|i| 1. + f64::from(i % 3) / 2.)
            .collect::<Vec<_>>(),
    )?;
    t.bind(&mut data, 0.)?;
    data.bind(&ids, [9, 2, 5, 0, 9])?;
    let mut a = host.instantiate(&data)?;
    let mut b = selected.instantiate(&data)?;
    for count in [1, 2, 1] {
        a.execute_steps(count)?;
        b.execute_steps(count)?;
        for field in [x.field(), v.field(), t.field()] {
            let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
            assert_eq!(bits(a.observe(field)?), bits(b.observe(field)?));
        }
        assert_eq!(a.observe(&energy)?.to_bits(), b.observe(&energy)?.to_bits());
        assert_eq!(a.observe(&ids)?, [9, 0, 5, 10, 10]);
        assert_eq!(a.observe(&ids)?, b.observe(&ids)?);
    }
    Ok(())
}

#[cfg(all(feature = "parallel", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn automatic_respects_the_ceiling_when_mixed_is_eligible() -> Result<()> {
    use staged_physics::{
        NETWORK_RK4_WORKLOAD,
        compute::{CpuCostPoint, CpuProfile},
    };
    let c = Case::new(FormationRule::MaximumCardinality)?;
    // The mixed estimate including exchange is 16,180 ps for this fixture.
    let profile = |workers: usize, parallel_step_ps| {
        CpuProfile::new(
            NETWORK_RK4_WORKLOAD,
            workers.try_into().unwrap(),
            [9, 16].map(|items| CpuCostPoint {
                items,
                serial_step_ps: 30_000,
                parallel_step_ps,
            }),
        )
    };
    for (ceiling, workers, cost) in [(3, None, 20_000), (4, Some(4), 15_000)] {
        let ctx = context().grant_cpu_profiles(
            ceiling.try_into().unwrap(),
            [profile(2, 20_000)?, profile(4, 15_000)?],
        )?;
        let plan = c.program.prepare(&ctx)?;
        assert_eq!(plan.cpu_workers(), workers);
        assert_eq!(
            plan.provider(),
            if workers.is_some() {
                "rayon"
            } else {
                "cuda-rk4-host-connections"
            }
        );
        assert_eq!(plan.projected_costs(), Some([cost, 16_180]));
        c.reference(&plan)?;
        c.exhaustion(&plan, workers.is_none())?;
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
