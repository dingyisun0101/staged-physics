//! Declaration, validation and replay of deferred quantities.
#![cfg(feature = "particles")]

use staged_physics::{
    Axis, Dimensional, Dimensionless, Force, ForceSum, Mass, Masses, Model, ParticleError,
    ParticleFields, Positions, RungeKutta4, SimulationTime, TimeStep, Velocities,
    compute::{Error, ExecutionContext, Gpu, Inputs, Required, Result, Workspace},
};

#[test]
fn equal_shapes_do_not_establish_correspondence() -> Result<()> {
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let n = Axis::with_length(2)?;
    let d = Axis::with_length(2)?;
    let fresh = Axis::with_length(2)?;
    assert!(Positions::declare(&model, &n, &n).is_err());
    let mut x = Positions::declare(&model, &n, &d)?;
    let mut v = Velocities::declare(&model, &n.clone(), &d.clone())?;
    let m = Masses::declare(&model, &n.clone())?;
    let different = Masses::declare(&model, &fresh)?;
    assert!(v.kinetic_energy(&different).is_err());
    assert!(ParticleFields::<_, 2>::new(&mut x, &mut v, &different).is_err());
    for (a, b) in [(&d, &n), (&n, &fresh), (&fresh, &d)] {
        let mut other = Velocities::declare(&model, a, b)?;
        assert!(ParticleFields::<_, 2>::new(&mut x, &mut other, &m).is_err());
    }
    assert!(matches!(
        ParticleFields::<_, 1>::new(&mut x, &mut v, &m),
        Err(Error::ShapeMismatch)
    ));
    let independent = v.kinetic_energy(&m)?;
    let grouped = ParticleFields::<_, 2>::new(&mut x, &mut v, &m)?.kinetic_energy();
    let plan = crate::resolved::manifest()
        .program()
        .retain(&independent)
        .retain(&grouped)
        .prepare(&ExecutionContext::declare())?;
    // Neither energy measurement needs positions or time.
    assert_eq!(plan.input_count(), 2);
    assert!(plan.slot(x.field()).is_none());
    assert_eq!(v.tensor().axes(), [n, d]);
    assert!(v.field().reader().same_field(&v.tensor().field().reader()));
    let mut inputs = Inputs::new();
    v.bind(&mut inputs, [3., 4., 0., 2.])?;
    m.bind(&mut inputs, [2., 3.])?;
    let run = plan.instantiate(inputs)?;
    assert_eq!(run.observe(&independent)?, 31.);
    assert_eq!(run.observe(&grouped)?, 31.);
    Ok(())
}

fn drag(sum: &mut ForceSum<'_, 1>) -> std::result::Result<(), ParticleError> {
    let p = sum.particles();
    assert_eq!(p.masses().get(0).unwrap().0, 2.0);
    assert!(p.masses().get(1).is_none());
    sum.add(0, [Force(2.0 * (sum.time() - p.velocities()[0][0]))])
}

#[test]
fn physical_time_force_and_motion_share_every_accepted_boundary() -> Result<()> {
    let model = Model::resolve(crate::resolved::manifest(), Dimensional).unwrap();
    let n = Axis::with_length(1)?;
    let d = Axis::with_length(1)?;
    let mut x = Positions::declare(&model, &n, &d)?;
    let mut v = Velocities::declare(&model, &n, &d)?;
    let m = Masses::declare(&model, &n)?;
    let mut t = SimulationTime::declare(&model)?;
    let mut fields = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
    let force = fields.forces(&t, drag)?;
    let initial = force.at_initialization();
    let motion = fields
        .dynamics(&mut t, drag)
        .integrate(RungeKutta4, TimeStep(1.0))?;
    let program = crate::resolved::manifest()
        .program()
        .transition(motion)
        .retain(&force)
        .retain(&initial);
    assert!(matches!(
        program.prepare(&ExecutionContext::declare().select_device(Required(Gpu))),
        Err(Error::DeviceUnavailable { .. })
    ));
    let plan = program.prepare(&ExecutionContext::declare())?;
    assert_eq!(plan.input_count(), 4);
    assert_eq!(plan.storage_bytes(), 32 + 24 + 48 + 8);
    let mut inputs = Inputs::new();
    x.bind(&mut inputs, [1.0])?;
    v.bind(&mut inputs, [0.0])?;
    m.bind(&mut inputs, [Mass(2.0)])?;
    t.bind(&mut inputs, 0.0)?;
    let mut a = plan.instantiate(&inputs)?;
    let mut b = plan.instantiate(inputs)?;
    let mut schema = plan.checkpoint_schema("clocked-drag", 1)?;
    schema.field("x", x.field())?;
    schema.field("v", v.field())?;
    schema.field("m", m.field())?;
    schema.field("t", t.field())?;
    schema.initial("start", &initial)?;
    assert_eq!(a.observe(&force)?, [0.0]);
    a.execute()?;
    assert_eq!(a.observe(x.field())?, [1.125]);
    assert_eq!(a.observe(v.field())?, [0.375]);
    assert_eq!(a.observe(t.field())?, [1.0]);
    assert_eq!(a.observe(&force)?, [1.25]);
    let mut resumed = schema
        .import(&schema.export(&a.checkpoint()?)?)?
        .into_run()?;
    a.execute()?;
    b.execute_steps(2)?;
    resumed.execute()?;
    // The second stage sequence of accelerations is 5/8, 13/16, 23/32, 29/32.
    for run in [&a, &b, &resumed] {
        assert_eq!(run.observe(x.field())?, [119.0 / 64.0]);
        assert_eq!(run.observe(v.field())?, [73.0 / 64.0]);
        assert_eq!(run.observe(t.field())?, [2.0]);
        assert_eq!(run.observe(&force)?, [55.0 / 32.0]);
        assert_eq!(run.observe(&initial)?, [0.0]);
        assert_eq!(
            schema.export(&run.checkpoint()?)?,
            schema.export(&a.checkpoint()?)?
        );
    }
    Ok(())
}

#[test]
fn invalid_bindings_and_unrepresentable_steps_are_rejected() -> Result<()> {
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let n = Axis::with_length(2)?;
    let d = Axis::with_length(1)?;
    let mut x = Positions::declare(&model, &n, &d)?;
    let mut v = Velocities::declare(&model, &n, &d)?;
    let m = Masses::declare(&model, &n)?;
    let mut t = SimulationTime::declare(&model)?;
    let mut input = Inputs::new();
    assert!(x.bind(&mut input, [f64::NAN, 0.]).is_err());
    assert!(v.bind(&mut input, [0.]).is_err());
    assert!(t.bind(&mut input, f64::INFINITY).is_err());
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(m.bind(&mut input, [1.0, bad]).is_err());
    }
    assert!(matches!(
        m.bind(&mut input, [1.0]),
        Err(Error::LengthMismatch)
    ));
    assert!(matches!(
        m.bind(&mut input, [1.0; 3]),
        Err(Error::LengthMismatch)
    ));
    let mut fields = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
    for dt in [0.0, -1.0, f64::INFINITY, f64::NAN, f64::from_bits(2)] {
        assert!(
            fields
                .dynamics(&mut t, |_| Ok(()))
                .integrate(RungeKutta4, dt)
                .is_err()
        );
    }
    let step = fields
        .dynamics(&mut t, |_| unreachable!())
        .integrate(RungeKutta4, 1.0)?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    for (mass, time) in [(0.0, 0.0), (1.0, 2.0_f64.powi(53))] {
        let mut input = Inputs::new();
        x.bind(&mut input, [1., 2.])?;
        v.bind(&mut input, [0.; 2])?;
        // Deliberately use the lower layer to bypass the typed mass binder.
        input.bind(m.field(), [mass; 2])?;
        t.bind(&mut input, time)?;
        let mut run = plan.instantiate(input)?;
        assert!(matches!(
            run.execute(),
            Err(Error::Execution {
                completed_steps: 0,
                ..
            })
        ));
        assert_eq!(run.observe(t.field())?, [time]);
        assert_eq!(run.observe(x.field())?, [1., 2.]);
    }
    Ok(())
}

#[test]
fn rejected_boundary_preserves_all_fields_and_the_clock() -> Result<()> {
    let model = Model::resolve(crate::resolved::manifest(), Dimensionless).unwrap();
    let n = Axis::with_length(1)?;
    let d = Axis::with_length(2)?;
    let mut x = Positions::declare(&model, &n, &d)?;
    let mut v = Velocities::declare(&model, &n, &d)?;
    let m = Masses::declare(&model, &n)?;
    let mut time = SimulationTime::declare(&model)?;
    let mut events = crate::resolved::manifest().field(staged_physics::compute::Counter, [])?;
    let mut fields = ParticleFields::<_, 2>::new(&mut x, &mut v, &m)?;
    let motion = fields
        .dynamics(&mut time, |_| Ok(()))
        .integrate(RungeKutta4, 1.)?;
    let boundary = fields.boundary_with(
        &mut events,
        time.field(),
        Workspace::new(0, || Ok(())),
        |particles, old, t, (after, next), ()| {
            assert_eq!(particles.positions()[0], [t[0], -t[0]]);
            next[0] = old[0] + 1;
            after.copy_from_slice(particles.velocities());
            if next[0] == 2 {
                after[0][0] = f64::NAN;
            }
            Ok(())
        },
    )?;
    let plan = crate::resolved::manifest()
        .program()
        .transition(motion)
        .transition(boundary)
        .prepare(&ExecutionContext::declare())?;
    let mut input = Inputs::new();
    x.bind(&mut input, [0., 0.])?;
    v.bind(&mut input, [1., -1.])?;
    m.bind(&mut input, [1.])?;
    time.bind(&mut input, 0.)?;
    input.bind_shaped(&events, [], [0])?;
    let mut run = plan.instantiate(input)?;
    for _ in 0..2 {
        assert!(matches!(
            run.execute_steps(3),
            Err(Error::Execution {
                completed_steps: 1,
                operation: "particle boundary",
                ..
            })
        ));
        assert_eq!(run.observe(x.field())?, [1., -1.]);
        assert_eq!(run.observe(v.field())?, [1., -1.]);
        assert_eq!(run.observe(&events)?, [1]);
        assert_eq!(run.observe(time.field())?, [1.]);
    }
    Ok(())
}

#[cfg(feature = "state")]
#[path = "support/manifest.rs"]
mod resolved;
