//! Two initially distant particles enter spring range during a prescribed step.
//! A checkpoint preserves the time, masses and original field identities.

use staged_physics::{
    Axis, Dimensionless, LinearSpring, Masses, Model, ParticleFields, Positions, RungeKutta4,
    SimulationTime, Velocities,
    compute::{ExecutionContext, Inputs, Program},
    math::{CartesianSpace, PairMode},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::declare(Dimensionless);
    let sites = Axis::with_length(2)?;
    let components = Axis::with_length(1)?;
    let mut x = Positions::declare(&model, &sites, &components)?;
    let mut v = Velocities::declare(&model, &sites, &components)?;
    let m = Masses::declare(&model, &sites)?;
    let mut time = SimulationTime::declare(&model)?;

    let space = CartesianSpace::open()?;
    let spring = LinearSpring::new(3.0)?;
    let mut particles = ParticleFields::<_, 1>::new(&mut x, &mut v, &m)?;
    let kinetic = particles.kinetic_energy();
    let motion = particles
        .dynamics(&mut time, move |sum| {
            sum.neighbors(&space, 1.0, PairMode::Unordered, |hit| {
                Ok(spring.pair_force(hit.displacement))
            })
        })
        .integrate(RungeKutta4, 1.0)?;
    let plan = Program::declare()
        .transition(motion)
        .retain(&kinetic)
        .prepare(&ExecutionContext::declare())?;

    let mut inputs = Inputs::new();
    x.bind(&mut inputs, [1.0, -1.0])?;
    v.bind(&mut inputs, [-1.0, 1.0])?;
    m.bind(&mut inputs, [2.0, 2.0])?;
    time.bind(&mut inputs, 0.0)?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    assert_eq!(run.observe(x.field())?, [-0.5, 0.5]);
    assert_eq!(run.observe(v.field())?, [-2.0, 2.0]);
    assert_eq!(run.observe(&kinetic)?, 8.0);
    let mut resumed = run.checkpoint()?.into_run()?;
    resumed.execute()?;
    run.execute()?;
    assert_eq!(resumed.observe(time.field())?, [2.0]);
    assert_eq!(resumed.observe(x.field())?, run.observe(x.field())?);
    assert_eq!(resumed.observe(v.field())?, run.observe(v.field())?);
    Ok(())
}
