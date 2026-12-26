//! Native and deferred laws agree at inclusive cutoffs and during motion.
use staged_physics::{
    Force, LinearSpring, Mass, ParticleForces, Particles, RadialInteraction,
    math::{CartesianSpace, law::Law},
};

#[test]
fn coefficient_uses_distance_and_pair_direction() {
    let r = Law::<f64>::input();
    let space = CartesianSpace::open().unwrap();
    let factor = r.scalar_subtraction(6.0).finish().unwrap();
    let points = [[0., 0.], [3., 4.]];
    let state = Particles::new(&points, &[[0.; 2]; 2], &[Mass(1.); 2]).unwrap();
    let mut work = ParticleForces::new(2).unwrap();
    for (radius, expected) in [
        (5.0, [[Force(3.), Force(4.)], [Force(-3.), Force(-4.)]]),
        (5.0_f64.next_down(), [[Force(0.); 2]; 2]),
    ] {
        let law = RadialInteraction::new(space, radius, factor).unwrap();
        assert_eq!(
            work.evaluate(state, 0., |sum| law.apply(sum)).unwrap(),
            expected
        );
    }
    assert!(RadialInteraction::new(space, -1., factor).is_err());
    assert!(
        LinearSpring::new(1.)
            .unwrap()
            .within(space, f64::NAN)
            .is_err()
    );
}

#[test]
fn periodic_index_rebuilds_from_each_trial_in_logical_order() {
    let cell = CartesianSpace::periodic([16., 16.]).unwrap();
    let law = RadialInteraction::new(cell, 4., Law::<f64>::input().finish().unwrap()).unwrap();
    let mut index = staged_physics::math::PairWorkspace::new(4).unwrap();
    let mut work = ParticleForces::new(4).unwrap();
    for moving in [15., 8., 17., 4., 0.] {
        let x = [[0., 0.], [moving, 0.], [3., 1.], [14., 1.]];
        let state = Particles::new(&x, &[[0.; 2]; 4], &[Mass(1.); 4]).unwrap();
        let eval = |f: &[Force; 2]| f.map(|v| v.0.to_bits());
        let direct: Vec<_> = work
            .evaluate(state, 0., |sum| law.apply(sum))
            .unwrap()
            .iter()
            .map(eval)
            .collect();
        let indexed = work
            .evaluate(state, 0., |sum| law.apply_indexed(sum, &mut index))
            .unwrap();
        assert!(indexed.iter().map(eval).eq(direct));
    }
}

#[cfg(feature = "particles")]
mod staged {
    use super::*;
    use staged_physics::{
        Axis, Dimensionless, Masses, Model, ParticleFields, Positions, RungeKutta4, SimulationTime,
        Velocities,
        compute::{Error, ExecutionContext, Gpu, Inputs, Required, Result},
    };

    #[test]
    fn enter_range_inside_the_step() -> Result<()> {
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let n = Axis::with_length(2)?;
        let d = Axis::with_length(1)?;
        let mut x = Positions::declare(&model, &n, &d)?;
        let mut v = Velocities::declare(&model, &n, &d)?;
        let m = Masses::declare(&model, &n)?;
        let mut time = SimulationTime::declare(&model)?;
        let mut particles = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
        let law = LinearSpring::new(3.)
            .unwrap()
            .within(CartesianSpace::open().unwrap(), 1.)
            .unwrap();
        let kinetic = particles.kinetic_energy();
        let step = particles
            .radial_dynamics(&mut time, law)
            .integrate(RungeKutta4, 1.)?;
        let program = crate::resolved::manifest()
            .program()
            .transition(step)
            .retain(&kinetic);
        assert!(matches!(
            program.prepare(&ExecutionContext::declare().select_device(Required(Gpu))),
            Err(Error::DeviceUnavailable { .. })
        ));
        let mut inputs = Inputs::new();
        x.bind(&mut inputs, [1., -1.])?;
        v.bind(&mut inputs, [-1., 1.])?;
        m.bind(&mut inputs, [2., 2.])?;
        time.bind(&mut inputs, 0.)?;
        let mut run = program
            .prepare(&ExecutionContext::declare())?
            .instantiate(inputs)?;
        run.execute()?;
        assert_eq!(run.observe(x.field())?, [-0.5, 0.5]);
        assert_eq!(run.observe(v.field())?, [-2., 2.]);
        assert_eq!(run.observe(&kinetic)?, 8.);
        assert_eq!(run.observe(time.field())?, [1.]);
        Ok(())
    }

    #[test]
    fn periodic_index_is_charged_only_when_it_can_prune() -> Result<()> {
        use staged_physics::math::PairWorkspace;

        let host_bytes = |count, radius, space| -> Result<usize> {
            let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
            let n = Axis::with_length(count)?;
            let d = Axis::with_length(1)?;
            let mut x = Positions::declare(&model, &n, &d)?;
            let mut v = Velocities::declare(&model, &n, &d)?;
            let m = Masses::declare(&model, &n)?;
            let mut time = SimulationTime::declare(&model)?;
            let mut fields = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
            let law = LinearSpring::new(0.5)
                .unwrap()
                .within(space, radius)
                .unwrap();
            let step = fields
                .radial_dynamics(&mut time, law)
                .integrate(RungeKutta4, 0.25)?;
            let program = crate::resolved::manifest().program().transition(step);
            let context = ExecutionContext::declare();
            let bytes = program.prepare(&context)?.storage_bytes();
            assert!(matches!(
                program.prepare(&context.clone().memory_limit(bytes - 1)),
                Err(Error::MemoryLimit { required, .. }) if required == bytes
            ));
            let mut inputs = Inputs::new();
            x.bind(&mut inputs, vec![0.; count])?;
            v.bind(&mut inputs, vec![0.; count])?;
            m.bind(&mut inputs, vec![1.; count])?;
            time.bind(&mut inputs, 0.)?;
            let mut run = program
                .prepare(&context.memory_limit(bytes))?
                .instantiate(inputs)?;
            run.execute_steps(2)?;
            assert_eq!(run.observe(time.field())?, [0.5]);
            Ok(bytes)
        };
        let cell = CartesianSpace::periodic([8.]).unwrap();
        let open = CartesianSpace::open().unwrap();
        let direct = host_bytes(3, 4., cell)?;
        assert_eq!(host_bytes(3, 1., open)?, direct);
        assert_eq!(host_bytes(2, 1., cell)?, host_bytes(2, 4., cell)?);
        assert_eq!(
            host_bytes(3, 4.0_f64.next_down(), cell)?,
            direct + PairWorkspace::storage_bytes(3).unwrap()
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    mod device {
        use super::*;
        use staged_physics::compute::{Automatic, Cpu, MigrationSampling, Plan, Projection, Run};
        use staged_physics::math::DISTANCE_VERSION;

        fn grant() -> ExecutionContext {
            // Explicit synthetic projection to check routing only.
            ExecutionContext::declare().grant_gpu(Projection {
                cpu_ps: 2000,
                gpu_ps: 200,
                cpu_fixed_ns: 0,
                gpu_fixed_ns: 10,
            })
        }

        fn compare(space: CartesianSpace<2>, count: usize) -> Result<()> {
            let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
            let n = Axis::with_length(count)?;
            let d = Axis::with_length(2)?;
            let mut x = Positions::declare(&model, &n, &d)?;
            let mut v = Velocities::declare(&model, &n, &d)?;
            let m = Masses::declare(&model, &n)?;
            let mut time = SimulationTime::declare(&model)?;
            let mut particles = ParticleFields::<_, 2>::new(&mut x, &mut v, &m)?;
            let r = Law::<f64>::input();
            let factor = r
                .scalar_multiplication(0.03125)
                .scalar_subtraction(0.25)
                .finish()
                .unwrap();
            let law = RadialInteraction::new(space, f64::from_bits(0x4014_6565_5f12_2ff6), factor)
                .unwrap();
            let energy = particles.kinetic_energy();
            let start = energy.at_initialization();
            let step = particles
                .radial_dynamics(&mut time, law)
                .integrate(RungeKutta4, 0.03125)?;
            let program = crate::resolved::manifest()
                .program()
                .transition(step)
                .retain(&energy)
                .retain(&start);
            let ctx = grant().select_device(Required(Gpu));
            // Inputs and retained energy, then the device fields, work and flag.
            let bytes = 8 * (5 * count + 2) + 8 * (15 * count + 1) + 4;
            assert!(
                matches!(program.prepare(&ctx.clone().memory_limit(bytes-1)),Err(Error::MemoryLimit{required,..}) if required==bytes)
            );
            let gpu = program.prepare(&ctx.memory_limit(bytes))?;
            assert_eq!(gpu.provider(), "cuda-particle-rk4");
            assert_eq!(gpu.storage_bytes(), bytes);
            let cpu = program.prepare(&grant().select_device(Required(Cpu)))?;
            let selected = program.prepare(&grant().select_device(Automatic))?;
            let slots = u128::try_from(count).unwrap().pow(2);
            assert_eq!(
                selected.projected_costs(),
                Some([2000 * slots, 200 * slots + 10_000])
            );
            assert_eq!(
                selected.provider(),
                if count == 2 {
                    cpu.provider()
                } else {
                    gpu.provider()
                }
            );
            let mut positions = Vec::new();
            let mut velocities = Vec::new();
            let mut masses = Vec::new();
            for i in 0..count {
                let k = u32::try_from(i).unwrap();
                positions.extend([f64::from(k % 17), f64::from((5 * k) % 29)]);
                velocities.extend([0.0625 * f64::from(k % 5), -0.125 * f64::from(k % 7)]);
                masses.push(1. + 0.5 * f64::from(k % 3));
            }
            // Keep the same fixed masses but use a distinct velocity
            // history for qualification of each migration direction.
            let mut fixture = Inputs::new();
            x.bind(&mut fixture, positions.clone())?;
            v.bind(
                &mut fixture,
                velocities.iter().map(|speed| -*speed).collect::<Vec<_>>(),
            )?;
            m.bind(&mut fixture, masses.clone())?;
            time.bind(&mut fixture, 0.)?;
            let mut inputs = Inputs::new();
            x.bind(&mut inputs, positions)?;
            v.bind(&mut inputs, velocities)?;
            m.bind(&mut inputs, masses)?;
            time.bind(&mut inputs, 0.5)?;
            let mut host = cpu.instantiate(&inputs)?;
            let mut device = gpu.instantiate(&inputs)?;
            let mut batch = gpu.instantiate(&inputs)?;
            let mut automatic = selected.instantiate(&inputs)?;
            let model_name = format!("radial-rk4-{space:?}-{DISTANCE_VERSION}");
            let schema_for = |plan: &Plan| -> Result<_> {
                let mut schema = plan.checkpoint_schema(&model_name, 1)?;
                schema.field("x", x.field())?;
                schema.field("v", v.field())?;
                schema.field("mass", m.field())?;
                schema.field("clock", time.field())?;
                schema.initial("initial kinetic", &start)?;
                Ok(schema)
            };
            let schema = schema_for(&gpu)?;
            let host_schema = schema_for(&cpu)?;
            let same = |a: &Run, b: &Run| -> Result<()> {
                for field in [x.field(), v.field(), m.field(), time.field()] {
                    let bits =
                        |data: Vec<f64>| data.into_iter().map(f64::to_bits).collect::<Vec<_>>();
                    assert_eq!(bits(a.observe(field)?), bits(b.observe(field)?));
                }
                for value in [&energy, &start] {
                    assert_eq!(a.observe(value)?.to_bits(), b.observe(value)?.to_bits());
                }
                Ok(())
            };
            same(&host, &device)?;
            for i in 1..=4 {
                host.execute()?;
                device.execute()?;
                same(&host, &device)?;
                if i == 2 {
                    let save = schema.export(&device.checkpoint()?)?;
                    device = schema.import(&save)?.into_run()?;
                    same(&host, &device)?;
                }
            }
            batch.execute_steps(4)?;
            automatic.execute_steps(4)?;
            same(&automatic, &host)?;
            same(&batch, &host)?;
            let numerical = format!(
                "dimensionless/{DISTANCE_VERSION}/radius-bits-401465655f122ff6/g=r-div-32-minus-quarter/rk4-dt-1-32/f64/no-contraction"
            );
            for (from, source, target) in
                [(&cpu, &host_schema, &schema), (&gpu, &schema, &host_schema)]
            {
                let source =
                    source.bitwise_migration(&numerical, MigrationSampling::Deterministic)?;
                let target =
                    target.bitwise_migration(&numerical, MigrationSampling::Deterministic)?;
                let mut trial = from.instantiate(&fixture)?;
                let zero = source.export(&trial.checkpoint()?)?;
                trial.execute()?;
                let one = source.export(&trial.checkpoint()?)?;
                trial.execute_steps(3)?;
                let four = source.export(&trial.checkpoint()?)?;
                let mut run = from.instantiate(&inputs)?;
                run.execute_steps(2)?;
                let saved = source.export(&run.checkpoint()?)?;
                assert!(matches!(
                    target.import(&saved),
                    Err(Error::IncompatibleCheckpoint)
                ));
                let route =
                    target.qualify_from(source.provider(), &zero, &[(1, &one), (3, &four)])?;
                let mut resumed = route.import(&saved)?.into_run()?;
                assert_eq!(resumed.completed_steps(), 2);
                same(&run, &resumed)?;
                resumed.execute_steps(2)?;
                same(&host, &resumed)?;
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires CUDA and NVRTC"]
        fn radial_replay() -> Result<()> {
            compare(CartesianSpace::open().unwrap(), 2)?;
            compare(CartesianSpace::periodic([14., 12.]).unwrap(), 257)
        }

        #[test]
        #[ignore = "requires CUDA and NVRTC"]
        fn a_nonfinite_coefficient_invalidates_the_device_batch() -> Result<()> {
            let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
            let n = Axis::with_length(2)?;
            let d = Axis::with_length(3)?;
            let mut x = Positions::declare(&model, &n, &d)?;
            let mut v = Velocities::declare(&model, &n, &d)?;
            let m = Masses::declare(&model, &n)?;
            let mut time = SimulationTime::declare(&model)?;
            let mut fields = ParticleFields::<_, 3>::new(&mut x, &mut v, &m)?;
            let factor = Law::<f64>::input()
                .scalar_multiplication(f64::MAX)
                .finish()
                .unwrap();
            let law = RadialInteraction::new(CartesianSpace::open().unwrap(), 2.0, factor).unwrap();
            let step = fields
                .radial_dynamics(&mut time, law)
                .integrate(RungeKutta4, 0.5)?;
            let program = crate::resolved::manifest().program().transition(step);
            let mut inputs = Inputs::new();
            x.bind(&mut inputs, [0., 0., 0., 0., 0., 2.])?;
            v.bind(&mut inputs, [0.; 6])?;
            m.bind(&mut inputs, [1., 1.])?;
            time.bind(&mut inputs, 0.)?;
            for provider in [Cpu, Gpu] {
                let mut run = program
                    .prepare(&grant().select_device(Required(provider)))?
                    .instantiate(&inputs)?;
                assert!(matches!(
                    run.execute_steps(2),
                    Err(Error::Execution {
                        completed_steps: 0,
                        ..
                    })
                ));
                assert_eq!(run.is_valid(), provider == Cpu);
            }
            Ok(())
        }

        #[test]
        #[ignore = "requires CUDA and NVRTC"]
        fn invalid_step_needs_restore_and_a_host_callback_cannot_be_skipped() -> Result<()> {
            let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
            let n = Axis::with_length(2)?;
            let d = Axis::with_length(1)?;
            let mut x = Positions::declare(&model, &n, &d)?;
            let mut v = Velocities::declare(&model, &n, &d)?;
            let m = Masses::declare(&model, &n)?;
            let mut time = SimulationTime::declare(&model)?;
            let mut fields = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
            let law = LinearSpring::new(3.)
                .unwrap()
                .within(CartesianSpace::open().unwrap(), 1.)
                .unwrap();
            let motion = fields
                .radial_dynamics(&mut time, law)
                .integrate(RungeKutta4, 1.)?;
            let program = crate::resolved::manifest().program().transition(motion);
            let ctx = grant().select_device(Required(Gpu));
            let plan = program.prepare(&ctx)?;
            let custom = fields
                .dynamics(&mut time, |_| Ok(()))
                .integrate(RungeKutta4, 1.)?;
            assert!(matches!(
                program.transition(custom).prepare(&ctx),
                Err(Error::DeviceUnavailable { .. })
            ));
            let mut inputs = Inputs::new();
            x.bind(&mut inputs, [1., -1.])?;
            v.bind(&mut inputs, [-1., 1.])?;
            m.bind(&mut inputs, [2., 2.])?;
            time.bind(&mut inputs, 0.)?;
            let mut valid = plan.instantiate(inputs)?;
            valid.execute()?;
            assert_eq!(valid.observe(x.field())?, [-0.5, 0.5]);
            assert_eq!(valid.observe(v.field())?, [-2., 2.]);
            let saved = valid.checkpoint()?;
            let mut invalid_mass = Inputs::new();
            x.bind(&mut invalid_mass, [1., -1.])?;
            v.bind(&mut invalid_mass, [-1., 1.])?;
            invalid_mass.bind(m.field(), [0., 1.])?;
            time.bind(&mut invalid_mass, 0.)?;
            let mut invalid = plan.instantiate(invalid_mass)?;
            assert!(matches!(
                invalid.execute(),
                Err(Error::Execution {
                    completed_steps: 0,
                    ..
                })
            ));
            assert!(!invalid.is_valid());
            let mut bad = Inputs::new();
            x.bind(&mut bad, [1., -1.])?;
            v.bind(&mut bad, [-1., 1.])?;
            m.bind(&mut bad, [2., 2.])?;
            time.bind(&mut bad, 1e30)?;
            let mut failed = plan.instantiate(bad)?;
            assert!(matches!(
                failed.execute(),
                Err(Error::Execution {
                    completed_steps: 0,
                    ..
                })
            ));
            assert_eq!(failed.observe(x.field()), Err(Error::InvalidRun));
            failed.restore(&saved)?;
            failed.execute()?;
            valid.execute()?;
            assert_eq!(failed.observe(x.field())?, valid.observe(x.field())?);
            Ok(())
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn cpu_profile_preserves_each_step_and_restart() -> staged_physics::Result<()> {
    use staged_physics::{
        Axis, Dimensionless, Masses, Model, ParticleFields, Positions, RADIAL_RK4_WORKLOAD,
        RungeKutta4, SimulationTime, Velocities,
        compute::{CpuCostPoint, CpuProfile, ExecutionContext, Inputs},
    };
    let spaces = [
        CartesianSpace::open().unwrap(),
        CartesianSpace::periodic([8.0, 8.0]).unwrap(),
    ];
    let lengths = [12_u32, 15, 16, 17, 20, 28, 37, 65];
    for (count, space) in lengths.into_iter().flat_map(|n| spaces.map(|s| (n, s))) {
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let len = usize::try_from(count).unwrap();
        let n = Axis::with_length(len)?;
        let d = Axis::with_length(2)?;
        let mut x = Positions::declare(&model, &n, &d)?;
        let mut v = Velocities::declare(&model, &n, &d)?;
        let m = Masses::declare(&model, &n)?;
        let mut time = SimulationTime::declare(&model)?;
        let mut fields = ParticleFields::<_, 2>::new(&mut x, &mut v, &m)?;
        let kinetic = fields.kinetic_energy();
        let law = RadialInteraction::new(
            space,
            2.0,
            Law::<f64>::input()
                .scalar_subtraction(2.5)
                .finish()
                .unwrap(),
        )
        .unwrap();
        let motion = fields
            .radial_dynamics(&mut time, law)
            .integrate(RungeKutta4, 1. / 64.)?;
        let p = crate::resolved::manifest()
            .program()
            .transition(motion)
            .retain(&kinetic);
        let mut input = Inputs::new();
        x.bind(
            &mut input,
            (0..count)
                .flat_map(|i| [f64::from(i % 9), f64::from(i % 5)])
                .collect::<Vec<_>>(),
        )?;
        v.bind(
            &mut input,
            (0..count)
                .flat_map(|i| [f64::from(i % 7) / 8., -0.0])
                .collect::<Vec<_>>(),
        )?;
        m.bind(
            &mut input,
            (0..count)
                .map(|i| 1. + f64::from(i % 3))
                .collect::<Vec<_>>(),
        )?;
        time.bind(&mut input, 0.)?;
        // Keep the original 37-site interpolation check. Other shapes exercise
        // the same three-worker selection at an exact cost point.
        let (lo, hi, costs) = if count == 37 {
            (1024, 2048, [134, 93])
        } else {
            (len * len, 8192, [100, 80])
        };
        let profile = |workers: usize, small, large| {
            CpuProfile::new(
                RADIAL_RK4_WORKLOAD,
                workers.try_into().unwrap(),
                [
                    CpuCostPoint {
                        items: lo,
                        serial_step_ps: 100,
                        parallel_step_ps: small,
                    },
                    CpuCostPoint {
                        items: hi,
                        serial_step_ps: 200,
                        parallel_step_ps: large,
                    },
                ],
            )
        };
        let ctx = ExecutionContext::declare().grant_cpu_profiles(
            4.try_into().unwrap(),
            [
                profile(4, 120, 100)?,
                profile(3, 80, 120)?,
                profile(2, 90, 160)?,
            ],
        )?;
        let serial = p.prepare(&ExecutionContext::declare())?;
        let plan = p.prepare(&ctx)?;
        assert_eq!(plan.cpu_estimates().len(), 4);
        assert_eq!(plan.projected_cpu_costs(), Some(costs));
        assert_eq!(plan.cpu_workers(), Some(3));
        assert_eq!(plan.storage_bytes(), serial.storage_bytes());
        let mut a = serial.instantiate(&input)?;
        let mut b = plan.instantiate(&input)?;
        let start = b.checkpoint()?;
        for count in [1, 3, 9] {
            a.execute_steps(count)?;
            b.execute_steps(count)?;
            for field in [x.field(), v.field(), time.field()] {
                let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
                assert_eq!(bits(a.observe(field)?), bits(b.observe(field)?));
            }
            assert_eq!(
                a.observe(&kinetic)?.to_bits(),
                b.observe(&kinetic)?.to_bits()
            );
        }
        b.restore(&start)?;
        b.execute_steps(13)?;
        assert_eq!(
            a.observe(&kinetic)?.to_bits(),
            b.observe(&kinetic)?.to_bits()
        );
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
