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
