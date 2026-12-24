//! Count Rust allocations on the calling thread across the entire host step.
//! This separate test binary never instruments the timing executable.
#![cfg(feature = "particles")]

use staged_physics::{
    Axis, Dimensionless, LinearSpring, Masses, Model, ParticleFields, Positions, RungeKutta4,
    SimulationTime, Velocities,
    compute::{Cpu, ExecutionContext, Inputs, Program, Required, Result},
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
        let model = Model::declare(Dimensionless);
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
        let program = Program::declare().transition(motion).retain(&kinetic);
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
    use staged_physics::{
        Connection, FormationRule, SpringNetwork, compute::Field, math::PairMode,
    };

    // Four free particles meet every eight steps. The first proposed link
    // blocks both outer links under priority, but not under exact selection.
    for rule in [FormationRule::Priority, FormationRule::MaximumCardinality] {
        let model = Model::declare(Dimensionless);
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
        let mut ids = Field::<u64>::new([net.state_len()])?;
        let step = fields
            .connected_dynamics(&mut time, &mut ids, net)
            .integrate(RungeKutta4, 1.)?;
        let program = Program::declare().transition(step).retain(&kinetic);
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
