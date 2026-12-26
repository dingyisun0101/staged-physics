//! Model-wide precision and native real laws.
#![cfg(feature = "chain")]
use staged_physics::{
    Dimensionless, FrictionRate, LangevinBath, Mass, Model, ThermalEnergy, TimeStep, compute::*,
    math, radial_sum,
};
#[test]
fn unsupported_roles_reject_instead_of_widening() -> Result<()> {
    Precision::Single.prepare(|m| assert!(Model::resolve(m, Dimensionless).is_err()));
    Ok(())
}
#[test]
fn native_laws_share_selected_width() -> std::result::Result<(), Box<dyn std::error::Error>> {
    for p in [Precision::Single, Precision::Double] {
        let m = p.prepare(|m| m);
        specialize!(m, |fields, Real| {
            let bath = LangevinBath::new(FrictionRate(0. as Real), ThermalEnergy(1.))?
                .velocity_step(Mass(1.), TimeStep(0.1))?;
            assert_eq!(bath.apply(2., 3.)?, 2.);
            let mut force = [[0. as Real]; 2];
            let space = math::CoordinateSpace::periodic([4.])?;
            let stats = radial_sum(
                &space,
                &[[0.5], [3.5]],
                1.,
                &mut math::PairBuffer::new(2)?,
                &mut force,
                |r| Ok((r * r, 2. * r)),
            )?;
            assert_eq!(
                (stats.virial, stats.potential, force),
                (2., 1., [[2.], [-2.]])
            );
            assert_eq!(fields.precision(), p);
        });
    }
    Ok(())
}
