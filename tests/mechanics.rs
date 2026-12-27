//! Validate signs, spatial roles and deterministic stochastic coordinates.
#![cfg(feature = "state")]
use staged_physics::{
    Axis, ForcePerLength, FrictionRate, LangevinBath, Mass, Motion, OutwardForce, PairValue,
    PeriodicCell, SpringMass, Stiffness, ThermalEnergy, TimeStep,
    compute::{ExecutionContext, Executor, Precision, specialize},
    math::random::{IndexedRng, Purpose},
};
type Test = Result<(), Box<dyn std::error::Error + Send + Sync>>;
#[test]
fn phase_and_pair_conventions() -> Test {
    let particles = Axis::named("particles", 2)?;
    let plane = Axis::named("plane", 2)?;
    for width in [Precision::Single, Precision::Double] {
        let ctx = ExecutionContext::declare().with_precision(width);
        specialize!(ctx.manifest(), |_fields, Real| {
            let force = ForcePerLength(1.5 as Real).at(2.)?;
            assert_eq!(force.0, 3.);
            assert_eq!(
                SpringMass::new(Mass(2. as Real), Stiffness(3.))?.acceleration(2.),
                -3.
            );
            let mut cell = PeriodicCell::<2, Real>::new(&particles, &plane.vector(|_| 8.))?;
            let position =
                particles.matrix(&plane, |i, j| if i == 1 && j == 0 { 2. } else { 0. })?;
            let mut f = position.clone();
            let totals = cell.evaluate(&position, 3., &mut f, |_| PairValue {
                potential: 4.,
                force,
            })?;
            assert_eq!(totals.virial, 6.);
            assert_eq!(f, [-3., 0., 3., 0.]);
            assert!(
                cell.evaluate(&position, 3., &mut f.transpose(), |_| PairValue {
                    potential: 0.,
                    force: OutwardForce(0.)
                })
                .is_err()
            );
            let mut motion = Motion {
                position: plane.vector(|_| 0. as Real),
                velocity: plane.vector(|_| 1.),
            };
            motion.drift(TimeStep(0.5))?;
            assert_eq!(motion.position, [0.5, 0.5]);
            assert!(motion.kick(particles.vector(|_| 1.), TimeStep(1.)).is_err());
        });
    }
    Ok(())
}
#[test]
fn stochastic_axes_and_replay() -> Test {
    let p = Axis::with_length(32)?;
    let rng = IndexedRng::splitmix64_v1(45);
    let bath = LangevinBath::new(FrictionRate(0.5f64), ThermalEnergy(1.))?
        .velocity_step(Mass(1.), TimeStep(0.1))?;
    let v = p.vector(|_| 0.);
    let draws = rng.draws(Purpose::fixed("thermal", 2), 15);
    let output = bath.velocities(&v, draws)?;
    let mut expected = [0.; 32];
    bath.apply_indexed(v.components(), &mut expected, rng.at(15, 2), 0, 0)?;
    assert_eq!(output, expected);
    assert!(
        bath.propose(&v, &mut Axis::with_length(32)?.vector(|_| 0.), draws)
            .is_err()
    );
    Ok(())
}
