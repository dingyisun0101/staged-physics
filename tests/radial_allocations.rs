//! Count Rust allocations on the caller during host, resident and mixed work.
//! CUDA driver allocations and other threads are outside this counter.
//! This separate test binary never instruments the timing executable.
#![cfg(feature = "particles")]

use staged_physics::{
    Axis, Dimensionless, LinearSpring, Masses, Model, ParticleFields, Positions, RungeKutta4,
    SimulationTime, Velocities,
    compute::{Cpu, ExecutionContext, Inputs, Required, Result},
    math::CartesianSpace,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

thread_local! {
    // No initialization allocation, destructor, formatting or unwinding in the hook.
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Count;

#[global_allocator]
static ALLOCATOR: Count = Count;

// SAFETY: All requests pass through unchanged to the same system allocator.
// The counter never touches a user pointer or invokes an allocating operation.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.set(CALLS.get().saturating_add(1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        CALLS.set(CALLS.get().saturating_add(1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        CALLS.set(CALLS.get().saturating_add(1));
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn recurring_host_motion_and_energy_reuse_storage() -> Result<()> {
    for radius in [2., 8.] {
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let sites = Axis::with_length(37)?;
        let components = Axis::with_length(2)?;
        let mut x = Positions::declare(&model, &sites, &components)?;
        let mut v = Velocities::declare(&model, &sites, &components)?;
        let m = Masses::declare(&model, &sites)?;
        let mut time = SimulationTime::declare(&model)?;
        let mut fields = ParticleFields::<_, 2>::new(&mut x, &mut v, &m)?;
        let kinetic = fields.kinetic_energy();
        let space = CartesianSpace::periodic([16.; 2]).unwrap();
        let law = LinearSpring::new(0.125)
            .unwrap()
            .within(space, radius)
            .unwrap();
        let motion = fields
            .radial_dynamics(&mut time, law)
            .integrate(RungeKutta4, 0.03125)?;
        let program = crate::resolved::manifest()
            .program()
            .transition(motion)
            .retain(&kinetic);
        let plan = program.prepare(&ExecutionContext::declare().select_device(Required(Cpu)))?;
        assert_eq!(plan.provider(), "host");
        let mut inputs = Inputs::new();
        let positions = (0..37)
            .flat_map(|i| [f64::from(i), f64::from(i % 3)])
            .collect::<Vec<_>>();
        x.bind(&mut inputs, positions)?;
        let speeds = (0..37)
            .flat_map(|i| [f64::from(i % 5) / 4., -0.5])
            .collect::<Vec<_>>();
        v.bind(&mut inputs, speeds)?;
        m.bind(&mut inputs, [1.; 37])?;
        time.bind(&mut inputs, 0.)?;
        let mut run = plan.instantiate(inputs)?;
        run.execute_steps(16)?;
        let initial = run.observe(&kinetic)?;

        let before = CALLS.get();
        let mut energy = initial;
        for _ in 0..4 {
            run.execute_steps(16)?;
            energy = run.observe(&kinetic)?;
            assert!(energy.is_finite());
        }
        let after = CALLS.get();
        assert_eq!(
            after, before,
            "allocation during radius {radius} motion or observation"
        );
        assert_ne!(energy, initial);
        assert_eq!(run.completed_steps(), 80);

        // Positive control. Returning the complete field needs an owned copy.
        let before = CALLS.get();
        let output = run.observe(x.field())?;
        assert!(CALLS.get() > before);
        assert_eq!(output.len(), 74);
    }
    Ok(())
}

#[test]
fn changing_membership_fits_the_prepared_host_workspace() -> Result<()> {
    use staged_physics::{Connection, FormationRule, SpringNetwork, math::PairMode};

    // Four free particles meet every eight steps. The first proposed link
    // blocks both outer links under priority, but not under exact selection.
    for rule in [FormationRule::Priority, FormationRule::MaximumCardinality] {
        let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
        let sites = Axis::with_length(4)?;
        let components = Axis::with_length(1)?;
        let mut x = Positions::declare(&model, &sites, &components)?;
        let mut v = Velocities::declare(&model, &sites, &components)?;
        let m = Masses::declare(&model, &sites)?;
        let mut time = SimulationTime::declare(&model)?;
        let mut fields = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
        let kinetic = fields.kinetic_energy();
        let spring = LinearSpring::new(0.).unwrap();
        let space = CartesianSpace::periodic([8.]).unwrap();
        let slots = [(1, 2), (0, 1), (2, 3)].map(|(a, b)| PairMode::Unordered.pair(a, b).unwrap());
        let net = SpringNetwork::new(
            spring.within(space, 1.).unwrap(),
            spring,
            [0., 1.],
            rule,
            slots.to_vec(),
            vec![1; 4],
        )?;
        let mut ids = crate::resolved::manifest()
            .field(staged_physics::compute::Counter, [net.state_len()])?;
        let step = fields
            .connected_dynamics(&mut time, &mut ids, net)
            .integrate(RungeKutta4, 1.)?;
        let program = crate::resolved::manifest()
            .program()
            .transition(step)
            .retain(&kinetic);
        let host = ExecutionContext::declare().select_device(Required(Cpu));
        let private = program.prepare(&host)?.storage_bytes();
        let shared = private - size_of::<[Connection<1>; 3]>();
        assert!(matches!(
            program.prepare(&host.clone().memory_limit(shared - 1)),
            Err(staged_physics::Error::MemoryLimit { required, .. }) if required == shared
        ));
        println!("{rule:?} host bytes: private {private}, shared {shared}");
        let mut input = Inputs::new();
        x.bind(&mut input, [-2., -1., 0., 1.])?;
        v.bind(&mut input, [2., 1., 0., -1.])?;
        m.bind(&mut input, [1.; 4])?;
        time.bind(&mut input, 0.)?;
        input.bind(&ids, [0; 4])?;
        for bytes in [private, shared] {
            let plan = program.prepare(&host.clone().memory_limit(bytes))?;
            assert_eq!(plan.storage_bytes(), bytes);
            let mut run = plan.instantiate(&input)?;

            // Include the first formation, survival at the release radius,
            // retirement and three further returns to contact. Keep caller-owned
            // field copies outside each counted interval as a positive control.
            for step in 1_u64..=32 {
                let before = CALLS.get();
                run.execute()?;
                assert_eq!(run.observe(&kinetic)?, 3.);
                assert_eq!(CALLS.get(), before, "step {step}, {rule:?}");
                let actual = run.observe(&ids)?;
                assert!(CALLS.get() > before);
                let cycle = step.div_ceil(8);
                let live = matches!(step % 8, 1 | 2);
                let expected = match (rule, live) {
                    (FormationRule::Priority, true) => [cycle, 0, 0, cycle],
                    (FormationRule::Priority, false) => [0, 0, 0, cycle],
                    (FormationRule::MaximumCardinality, true) => {
                        [0, 2 * cycle - 1, 2 * cycle, 2 * cycle]
                    }
                    (FormationRule::MaximumCardinality, false) => [0, 0, 0, 2 * cycle],
                };
                assert_eq!(actual, expected);
            }
        }
    }
    Ok(())
}

/// With 257 unit masses, kinetic energy needs two reduction passes. Only
/// the first two particles move. A zero force isolates the optional jumps.
#[cfg(feature = "cuda")]
fn device_allocations(mixed: bool) -> Result<()> {
    use staged_physics::{
        FormationRule, Impulse, PairImpulse, SpringNetwork,
        compute::{Gpu, Mixed, Projection, TransferCost},
        math::PairMode,
    };
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let sites = Axis::with_length(257)?;
    let components = Axis::with_length(1)?;
    let mut x = Positions::declare(&model, &sites, &components)?;
    let mut v = Velocities::declare(&model, &sites, &components)?;
    let m = Masses::declare(&model, &sites)?;
    let mut time = SimulationTime::declare(&model)?;
    let mut fields = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
    let energy = fields.kinetic_energy();
    let spring = LinearSpring::new(0.).unwrap();
    let law = spring.within(CartesianSpace::open().unwrap(), 0.).unwrap();
    let mut ids = crate::resolved::manifest().field(staged_physics::compute::Counter, [2])?;
    let step = if mixed {
        let net = SpringNetwork::new(
            law,
            spring,
            [0., 0.5],
            FormationRule::Priority,
            vec![PairMode::Unordered.pair(0, 1).unwrap()],
            vec![1; 257],
        )?
        .with_impulses(
            PairImpulse::balanced([Impulse(-0.5)]),
            PairImpulse::balanced([Impulse(0.5)]),
        )?;
        fields
            .connected_dynamics(&mut time, &mut ids, net)
            .integrate(RungeKutta4, 1.)?
    } else {
        fields
            .radial_dynamics(&mut time, law)
            .integrate(RungeKutta4, 1.)?
    };
    // Synthetic prices. Each test requires its specific placement.
    let ctx = ExecutionContext::declare()
        .grant_gpu(Projection {
            cpu_ps: 10,
            gpu_ps: 1,
            cpu_fixed_ns: 0,
            gpu_fixed_ns: 0,
        })
        .with_transfer_cost(TransferCost {
            download_ps: 1,
            upload_ps: 1,
            sync_ns: 1,
        })
        .select_device(Required(if mixed { Mixed } else { Gpu }));
    let plan = crate::resolved::manifest()
        .program()
        .transition(step)
        .retain(&energy)
        .prepare(&ctx)?;
    let mut input = Inputs::new();
    let mut positions = [10.; 257];
    let mut speeds = [0.; 257];
    positions[..2].copy_from_slice(&[-1., 1.]);
    speeds[..2].copy_from_slice(&[1., -1.]);
    x.bind(&mut input, positions)?;
    v.bind(&mut input, speeds)?;
    m.bind(&mut input, [1.; 257])?;
    time.bind(&mut input, 0.)?;
    if mixed {
        input.bind(&ids, [0; 2])?;
    }
    // The dynamic driver loader resolves symbols once per process. Include
    // this first dispatch and read separately, before any checkpoint transfer.
    let mut first = plan.instantiate(&input)?;
    let before = CALLS.get();
    first.execute()?;
    let advanced = CALLS.get();
    let initial_energy = first.observe(&energy)?;
    let observed = CALLS.get();
    assert_eq!(initial_energy, if mixed { 2.25 } else { 1. });
    println!(
        "{} first use, advance {} and energy {} Rust allocation calls",
        plan.provider(),
        advanced - before,
        observed - advanced
    );

    // Start a second run with distinct storage. Count its very first use,
    // every later batch and first use after rebuilding from a checkpoint.
    let mut run = plan.instantiate(input)?;
    let initial = run.checkpoint()?;
    for pass in 0..2 {
        if pass == 1 {
            run.restore(&initial)?;
        }
        // Contact, separation, then unchanged membership in a batched call.
        for (i, steps) in [1, 1, 2].into_iter().enumerate() {
            let before = CALLS.get();
            run.execute_steps(steps)?;
            let advanced = CALLS.get();
            let actual = run.observe(&energy)?;
            let observed = CALLS.get();
            assert_eq!(actual, if mixed && i == 0 { 2.25 } else { 1. });
            assert_eq!(
                (advanced - before, observed - advanced),
                (0, 0),
                "Rust allocations (advance, energy), pass {pass}, batch {i}"
            );
            if mixed {
                assert_eq!(run.observe(&ids)?, [u64::from(i == 0), 1]);
            }
        }
        let before = CALLS.get();
        let points = run.observe(x.field())?;
        assert!(CALLS.get() > before);
        let end = if mixed { 3.5 } else { 3. };
        assert_eq!(&points[..2], &[end, -end]);
    }
    // Graph replay and restoration of the other run cannot touch this one.
    assert_eq!(first.observe(&energy)?, initial_energy);
    assert_eq!(&first.observe(x.field())?[..2], &[0., 0.]);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn resident_motion_and_energy_reuse_storage() -> Result<()> {
    device_allocations(false)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn mixed_motion_impulses_and_energy_reuse_storage() -> Result<()> {
    device_allocations(true)
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
